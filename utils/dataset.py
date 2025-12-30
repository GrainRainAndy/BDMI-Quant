import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import re

class LOBDataset(Dataset):
    def __init__(self, data_dir, split='train', window_size=100, train_ratio=0.8):
        """
        Args:
            data_dir (str): 数据目录路径
            split (str): 'train' 或 'val'
            window_size (str): 滑动窗口大小 (默认100)
            train_ratio (float): 训练集占比
        """
        self.data_dir = data_dir
        self.split = split
        self.window_size = window_size
        
        # 1. 获取所有文件并按日期排序
        self.file_paths = self._get_sorted_files()
        
        # 2. 划分训练/验证集 (按天划分)
        total_days = self._get_total_days()
        split_day = int(total_days * train_ratio)
        
        if split == 'train':
            self.active_files = [f for f in self.file_paths if self._get_date_from_path(f) < split_day]
        else:
            self.active_files = [f for f in self.file_paths if self._get_date_from_path(f) >= split_day]
            
        print(f"[{split.upper()}] Loaded {len(self.active_files)} files.")
        
        # 3. 加载数据到内存 (预处理)
        self.samples = [] # 存储 (file_idx, start_row_idx)
        self.data_arrays = [] # 存储每个文件的 numpy array
        self.labels = [] # 存储每个文件的 labels
        self.future_returns = [] # 存储每个文件的 future returns
        
        self._load_and_process_files()
        
    def _get_sorted_files(self):
        files = glob.glob(os.path.join(self.data_dir, 'snapshot_sym*_date*_*.csv'))
        # 排序逻辑: 先按 sym, 再按 date, 再按 am/pm
        def sort_key(fp):
            base = os.path.basename(fp)
            sym = int(re.search(r'sym(\d+)', base).group(1))
            date = int(re.search(r'date(\d+)', base).group(1))
            ampm = 0 if 'am' in base else 1
            return (sym, date, ampm)
        
        return sorted(files, key=sort_key)

    def _get_date_from_path(self, fp):
        base = os.path.basename(fp)
        return int(re.search(r'date(\d+)', base).group(1))

    def _get_total_days(self):
        dates = set()
        for fp in self.file_paths:
            dates.add(self._get_date_from_path(fp))
        return len(dates)

    def _load_and_process_files(self):
        """
        加载文件，进行特征工程，并构建索引
        """
        # 定义需要保留的列
        # 基础特征
        feature_cols = ['n_close', 'n_midprice', 'amount_delta']
        # 五档量价
        for i in range(1, 6):
            feature_cols.extend([f'n_bid{i}', f'n_bsize{i}', f'n_ask{i}', f'n_asize{i}'])
            
        label_cols = ['label_5', 'label_10', 'label_20', 'label_40', 'label_60']
        
        for file_idx, fp in enumerate(self.active_files):
            df = pd.read_csv(fp)
            
            # --- 特征工程 ---
            # 1. Log Amount
            df['amount_delta'] = np.log1p(df['amount_delta'])
            
            # 2. Spread (Ask1 - Bid1)
            df['spread'] = df['n_ask1'] - df['n_bid1']
            
            # 3. Imbalance (BidQty - AskQty) / (BidQty + AskQty)
            df['imbalance'] = (df['n_bsize1'] - df['n_asize1']) / (df['n_bsize1'] + df['n_asize1'] + 1e-8)
            
            # 确保没有 NaN
            df = df.fillna(0)
            
            # 提取特征矩阵和标签矩阵
            # 动态获取所有特征列 (包括新生成的)
            current_feats = feature_cols + ['spread', 'imbalance']
            
            # --- 计算未来收益率 (用于 PnL 计算) ---
            # PnL = mid_price[t+n] - mid_price[t]
            # 我们需要预先计算好，以便在 __getitem__ 中返回
            horizons = [5, 10, 20, 40, 60]
            future_returns = []
            for h in horizons:
                # shift(-h) 把未来的数据向上平移，对齐到当前行
                ret = df['n_midprice'].shift(-h) - df['n_midprice']
                future_returns.append(ret)
            
            # 将 list of series 转换为 (N, 5) 的矩阵
            future_returns_arr = pd.concat(future_returns, axis=1).fillna(0).values.astype(np.float32)
            
            data_arr = df[current_feats].values.astype(np.float32)
            label_arr = df[label_cols].values.astype(np.int64)
            
            self.data_arrays.append(data_arr)
            self.labels.append(label_arr)
            self.future_returns.append(future_returns_arr)
            
            # 构建样本索引
            # 一个文件有 N 行，窗口大小 W
            # 有效的起始点: 0 到 N - W
            # 对应的预测点是窗口的最后一个点 t，预测 t+n
            # 这里的 label 是 t 时刻的 label (即预测 t+n)
            # 所以输入是 [t-99, ..., t]，对应的 label 是 row[t]
            
            num_rows = len(df)
            # 我们还需要确保未来有数据 (即 label 有效)
            # 虽然 CSV 里可能有 label，但为了安全，我们只取那些 shift 后非 NaN 的行
            # 不过这里简单起见，假设最后 60 行可能无效，但我们只用 valid labels
            # 实际上，如果 label 是 0/1/2，通常意味着有效。如果是 NaN 则是无效。
            # 这里的 CSV 似乎没有 NaN label (看 sample 是 0.0)，但最后几行肯定是无法预测 60 tick 后的
            # 我们可以简单地截断最后 60 行，或者信任 label
            # 为了最大化利用数据，我们只截断最后 max_horizon 行
            max_horizon = 60
            
            if num_rows >= self.window_size + max_horizon:
                # 结束点必须给未来留出 max_horizon 的空间
                # start_row 最大值: num_rows - window_size - max_horizon
                for start_row in range(num_rows - self.window_size - max_horizon + 1):
                    self.samples.append((file_idx, start_row))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_idx, start_row = self.samples[idx]
        
        data = self.data_arrays[file_idx]
        labels = self.labels[file_idx]
        f_rets = self.future_returns[file_idx]
        
        # Input: [start_row : start_row + window_size]
        end_row = start_row + self.window_size
        
        x = data[start_row : end_row] # Shape: (100, Features)
        
        # Label & Returns: 对应窗口最后一个时间点 (t)
        # end_row 指向的是窗口后的第一个元素，所以窗口最后一个元素是 end_row - 1
        curr_idx = end_row - 1
        
        y = labels[curr_idx] # Shape: (5,)
        rets = f_rets[curr_idx] # Shape: (5,)
        
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(rets)

if __name__ == '__main__':
    # 简单测试
    dataset = LOBDataset(data_dir='../data', split='train')
    print(f"Dataset size: {len(dataset)}")
    x, y = dataset[0]
    print(f"Sample X shape: {x.shape}")
    print(f"Sample Y shape: {y.shape}")
    print(f"Sample Y values: {y}")
