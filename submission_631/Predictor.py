import os
import sys
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from typing import List

# 将当前目录添加到 sys.path，确保能找到 model.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from model import DeepLOB
except ImportError:
    # 尝试从当前目录直接导入 (如果上面的 sys.path 没生效)
    from .model import DeepLOB

class Predictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. 加载 DeepLOB 模型
        # model.py 中的 DeepLOB.forward 已经被修改为返回 feature_vector
        self.deeplob = DeepLOB(input_dim=25, num_classes=3, use_attention=True, dropout=0.1)
        deeplob_path = os.path.join(os.path.dirname(__file__), 'model.pth')
        self.deeplob.load_state_dict(torch.load(deeplob_path, map_location=self.device))
        self.deeplob.to(self.device)
        self.deeplob.eval()
        
        # 2. 加载 XGBoost 模型
        self.xgb_models = []
        self.seeds = [42, 43, 44]
        for seed in self.seeds:
            model_path = os.path.join(os.path.dirname(__file__), f'xgb_seed{seed}.json')
            bst = xgb.Booster()
            bst.load_model(model_path)
            self.xgb_models.append(bst)
            
        self.threshold = 0.001703

    def preprocess_deeplob(self, df: pd.DataFrame) -> torch.Tensor:
        """
        DeepLOB 预处理:
        1. Log Amount (成交量对数化)
        2. Spread (价差)
        3. Imbalance (不平衡度)
        4. 选择 25 列特征
        5. FillNA (填充缺失值)
        """
        df = df.copy()
        
        # 特征工程，提取 DeepLOB 所需特征
        df['amount_delta'] = np.log1p(df['amount_delta'])
        df['spread'] = df['n_ask1'] - df['n_bid1']
        df['imbalance'] = (df['n_bsize1'] - df['n_asize1']) / (df['n_bsize1'] + df['n_asize1'] + 1e-8)
        df = df.fillna(0)
        
        feature_cols = ['n_close', 'n_midprice', 'amount_delta']
        for i in range(1, 6):
            feature_cols.extend([f'n_bid{i}', f'n_bsize{i}', f'n_ask{i}', f'n_asize{i}'])
        feature_cols.extend(['spread', 'imbalance'])
        
        # (100, 25)
        data = df[feature_cols].values
        return torch.tensor(data, dtype=torch.float32)

    def preprocess_xgb(self, df: pd.DataFrame) -> np.ndarray:
        """
        XGBoost 预处理 (表格特征).
        必须与 XGBDataset 逻辑完全一致.
        返回最后一个时间戳的 1D 特征数组.
        """
        df = df.copy()
        
        # --- 1. 微观结构特征  ---
        # WMP (加权中间价)
        df['wmp'] = (df['n_bid1'] * df['n_asize1'] + df['n_ask1'] * df['n_bsize1']) / (df['n_asize1'] + df['n_bsize1'] + 1e-8)
        df['wmp_div'] = df['wmp'] - df['n_midprice']
        
        # 不平衡
        bid_sizes = df[[f'n_bsize{i}' for i in range(1, 6)]].sum(axis=1)
        ask_sizes = df[[f'n_asize{i}' for i in range(1, 6)]].sum(axis=1)
        df['depth_imbalance'] = (bid_sizes - ask_sizes) / (bid_sizes + ask_sizes + 1e-8)
        
        # 斜率
        df['ask_slope'] = (df['n_ask5'] - df['n_ask1']) / 5.0
        df['bid_slope'] = (df['n_bid1'] - df['n_bid5']) / 5.0
        
        # --- 2. OFI (订单流不平衡) ---
        b_price_diff = df['n_bid1'].diff()
        b_size_diff = df['n_bsize1'].diff()
        b_ofi = pd.Series(np.zeros(len(df)), index=df.index)
        b_ofi[b_price_diff > 0] = df['n_bsize1'][b_price_diff > 0]
        b_ofi[b_price_diff < 0] = -df['n_bsize1'].shift(1)[b_price_diff < 0]
        b_ofi[b_price_diff == 0] = b_size_diff[b_price_diff == 0]
        
        a_price_diff = df['n_ask1'].diff()
        a_size_diff = df['n_asize1'].diff()
        a_flow = pd.Series(np.zeros(len(df)), index=df.index)
        a_flow[a_price_diff < 0] = df['n_asize1'][a_price_diff < 0]
        a_flow[a_price_diff > 0] = -df['n_asize1'].shift(1)[a_price_diff > 0]
        a_flow[a_price_diff == 0] = a_size_diff[a_price_diff == 0]
        
        df['ofi'] = b_ofi - a_flow
        
        # --- 3. 技术指标  ---
        windows = [10, 20, 40, 60]
        delta = df['n_midprice'].diff()
        gain = (delta.where(delta > 0, 0)).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)
        
        for w in windows:
            avg_gain = gain.rolling(window=w).mean()
            avg_loss = loss.rolling(window=w).mean()
            rs = avg_gain / (avg_loss + 1e-8)
            df[f'rsi_{w}'] = 100 - (100 / (1 + rs))
            
            ma = df['n_midprice'].rolling(window=w).mean()
            std = df['n_midprice'].rolling(window=w).std()
            df[f'boll_{w}'] = (df['n_midprice'] - ma) / (2 * std + 1e-8)
            
            df[f'ofi_sum_{w}'] = df['ofi'].rolling(window=w).sum()
            df[f'std_{w}'] = std
            df[f'roc_{w}'] = df['n_midprice'].diff(w)
            
            if w >= 20:
                df[f'skew_{w}'] = df['n_midprice'].rolling(window=w).skew()
                df[f'kurt_{w}'] = df['n_midprice'].rolling(window=w).kurt()
                
        # --- 3.1 滞后特征  ---
        df['acc_10'] = df['roc_10'].diff()
        
        # lags = [1, 2, 3, 5]
        # features_to_lag = ['ofi', 'wmp_div', 'depth_imbalance', 'roc_10', 'rsi_10']
        # for feat in features_to_lag:
        #     for lag in lags:
        #         df[f'{feat}_lag{lag}'] = df[feat].shift(lag)
        # Wait, I need to make sure I generate the columns in the DataFrame before selecting them!
        lags = [1, 2, 3, 5]
        features_to_lag = ['ofi', 'wmp_div', 'depth_imbalance', 'roc_10', 'rsi_10']
        for feat in features_to_lag:
            for lag in lags:
                df[f'{feat}_lag{lag}'] = df[feat].shift(lag)
                
        # --- 4. 基础特征  ---
        df['amount_delta'] = np.log1p(df['amount_delta'])
        df['spread'] = df['n_ask1'] - df['n_bid1']
        df['imbalance'] = (df['n_bsize1'] - df['n_asize1']) / (df['n_bsize1'] + df['n_asize1'] + 1e-8)
        
        # 选择最后一行的特征
        # 构建特征名称，必须与 XGBDataset 完全一致
        feature_names = ['n_close', 'n_midprice', 'amount_delta', 'spread', 'imbalance', 
                        'wmp', 'wmp_div', 'depth_imbalance', 'ask_slope', 'bid_slope', 'ofi', 'acc_10'] + \
                       [f'n_bid{i}' for i in range(1,6)] + [f'n_ask{i}' for i in range(1,6)] + \
                       [f'n_bsize{i}' for i in range(1,6)] + [f'n_asize{i}' for i in range(1,6)] + \
                       [f'rsi_{w}' for w in windows] + \
                       [f'boll_{w}' for w in windows] + \
                       [f'ofi_sum_{w}' for w in windows] + \
                       [f'std_{w}' for w in windows] + \
                       [f'roc_{w}' for w in windows]
                       
        # 添加偏度/峰度
        for w in windows:
            if w >= 20:
                feature_names.append(f'skew_{w}')
        for w in windows:
            if w >= 20:
                feature_names.append(f'kurt_{w}')
                
        # 添加滞后列
        for feat in features_to_lag:
            for lag in lags:
                feature_names.append(f'{feat}_lag{lag}')
                
        # 取最后一行
        last_row = df.iloc[-1]
        last_row = last_row.fillna(0)
        
        # 选择列
        # Deep features 将在 predict() 中添加
        return last_row[feature_names].values.astype(np.float32)

    def predict(self, x_list: List[pd.DataFrame]) -> List[List[int]]:
        batch_deep_inputs = []
        batch_xgb_inputs = []
        
        # 1. 预处理每个样本
        for df in x_list:
            # DeepLOB 输入
            deep_in = self.preprocess_deeplob(df) # (100, 25)
            batch_deep_inputs.append(deep_in)
            
            # XGB 输入 (表格特征)
            xgb_in = self.preprocess_xgb(df) # (F,)
            batch_xgb_inputs.append(xgb_in)
            
        # 2. 运行 DeepLOB
        deep_tensor = torch.stack(batch_deep_inputs).to(self.device) # (B, 100, 25)
        with torch.no_grad():
            deep_features = self.deeplob(deep_tensor) # (B, 64)
        deep_features = deep_features.cpu().numpy()
        
        # 3. 拼接特征
        xgb_features = np.array(batch_xgb_inputs) # (B, F)
        # 确保形状匹配
        # deep_features: (B, 64)
        # xgb_features: (B, F)
        # 最终输入: [xgb_features, deep_features]
        final_input = np.hstack([xgb_features, deep_features])
        
        # 4. 运行 XGBoost 集成
        # 重新构建 feature_names (与 preprocess_xgb 中的逻辑一致)
        windows = [10, 20, 40, 60]
        lags = [1, 2, 3, 5]
        features_to_lag = ['ofi', 'wmp_div', 'depth_imbalance', 'roc_10', 'rsi_10']
        
        feature_names = ['n_close', 'n_midprice', 'amount_delta', 'spread', 'imbalance', 
                        'wmp', 'wmp_div', 'depth_imbalance', 'ask_slope', 'bid_slope', 'ofi', 'acc_10'] + \
                       [f'n_bid{i}' for i in range(1,6)] + [f'n_ask{i}' for i in range(1,6)] + \
                       [f'n_bsize{i}' for i in range(1,6)] + [f'n_asize{i}' for i in range(1,6)] + \
                       [f'rsi_{w}' for w in windows] + \
                       [f'boll_{w}' for w in windows] + \
                       [f'ofi_sum_{w}' for w in windows] + \
                       [f'std_{w}' for w in windows] + \
                       [f'roc_{w}' for w in windows]
                       
        for w in windows:
            if w >= 20:
                feature_names.append(f'skew_{w}')
        for w in windows:
            if w >= 20:
                feature_names.append(f'kurt_{w}')
                
        for feat in features_to_lag:
            for lag in lags:
                feature_names.append(f'{feat}_lag{lag}')
                
        # 添加 Deep Features 名称
        feature_names.extend([f'deep_{d}' for d in range(64)])
        
        dtest = xgb.DMatrix(final_input, feature_names=feature_names)
        
        preds = np.zeros(len(x_list))
        for model in self.xgb_models:
            preds += model.predict(dtest)
        preds /= len(self.xgb_models)
        
        # 5. 转换为标签 (0, 1, 2)
        # 阈值逻辑: > thr -> 2, < -thr -> 0, 否则 1
        labels = np.ones(len(preds), dtype=int)
        labels[preds > self.threshold] = 2
        labels[preds < -self.threshold] = 0
        
        # 6. 格式化输出
        # 必须返回 List[List[int]]
        
        results = []
        for l in labels:
            # 仅输出 label_20 的预测结果
            # 对应 config.json 中的 ["label_20"]
            row = [int(l)] 
            results.append(row)
            
        return results
