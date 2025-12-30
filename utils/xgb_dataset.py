import os
import glob
import re
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import xgboost as xgb
from tqdm import tqdm

class XGBDataset:
    def __init__(self, data_dir, split='train', train_ratio=0.8, deep_features_dir=None):
        self.data_dir = data_dir
        self.deep_features_dir = deep_features_dir
        self.split = split
        
        # 1. 获取文件列表
        self.file_paths = self._get_sorted_files()
        
        # 2. 划分数据集
        total_days = self._get_total_days()
        split_day = int(total_days * train_ratio)
        
        if split == 'train':
            self.active_files = [f for f in self.file_paths if self._get_date_from_path(f) < split_day]
        else:
            self.active_files = [f for f in self.file_paths if self._get_date_from_path(f) >= split_day]
            
        print(f"[{split.upper()}] Loaded {len(self.active_files)} files.")
        
    def _get_sorted_files(self):
        files = glob.glob(os.path.join(self.data_dir, 'snapshot_sym*_date*_*.csv'))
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

    def load_data(self):
        """
        加载并构建 XGBoost 所需的 Tabular 特征 (Enhanced)
        返回: X (N, F), y (N, 5), returns (N, 5)
        """
        all_features = []
        all_labels = []
        all_returns = []
        
        print(f"Processing {self.split} files for XGBoost (Deep Features: {self.deep_features_dir is not None}).....")
        
        # 为了节省内存，我们可能不能一次性加载所有数据
        # 这里演示一次性加载，如果内存爆了，需要改为迭代器模式
        
        for fp in tqdm(self.active_files):
            df = pd.read_csv(fp)
            
            # --- 1. Microstructure Features ---
            # WMP (Volume-Weighted Mid Price)
            # Note: n_bsize1, n_asize1 are volumes
            df['wmp'] = (df['n_bid1'] * df['n_asize1'] + df['n_ask1'] * df['n_bsize1']) / (df['n_asize1'] + df['n_bsize1'] + 1e-8)
            df['wmp_div'] = df['wmp'] - df['n_midprice']
            
            # Depth Imbalance (5 levels)
            bid_sizes = df[[f'n_bsize{i}' for i in range(1, 6)]].sum(axis=1)
            ask_sizes = df[[f'n_asize{i}' for i in range(1, 6)]].sum(axis=1)
            df['depth_imbalance'] = (bid_sizes - ask_sizes) / (bid_sizes + ask_sizes + 1e-8)
            
            # LOB Slope
            df['ask_slope'] = (df['n_ask5'] - df['n_ask1']) / 5.0
            df['bid_slope'] = (df['n_bid1'] - df['n_bid5']) / 5.0
            
            # --- 2. Order Flow Imbalance (OFI) Approximation ---
            # Bid OFI
            b_price_diff = df['n_bid1'].diff()
            b_size_diff = df['n_bsize1'].diff()
            b_ofi = pd.Series(np.zeros(len(df)), index=df.index)
            
            # B_t > B_{t-1}: Add BSize_t
            b_ofi[b_price_diff > 0] = df['n_bsize1'][b_price_diff > 0]
            # B_t < B_{t-1}: Subtract BSize_{t-1}
            b_ofi[b_price_diff < 0] = -df['n_bsize1'].shift(1)[b_price_diff < 0]
            # B_t = B_{t-1}: Add Delta Size
            b_ofi[b_price_diff == 0] = b_size_diff[b_price_diff == 0]
            
            # Ask OFI (Note: Ask OFI contributes negatively to buying pressure)
            a_price_diff = df['n_ask1'].diff()
            a_size_diff = df['n_asize1'].diff()
            
            # Let's compute "Ask Flow" (Positive means more supply/selling pressure)
            # If A_t < A_{t-1}: Price dropped, aggressive selling or new limit asks. Flow += ASize_t
            a_flow = pd.Series(np.zeros(len(df)), index=df.index)
            a_flow[a_price_diff < 0] = df['n_asize1'][a_price_diff < 0]
            a_flow[a_price_diff > 0] = -df['n_asize1'].shift(1)[a_price_diff > 0]
            a_flow[a_price_diff == 0] = a_size_diff[a_price_diff == 0]
            
            df['ofi'] = b_ofi - a_flow
            
            # --- 3. Technical Indicators & Rolling Stats ---
            windows = [10, 20, 40, 60]
            
            # RSI
            delta = df['n_midprice'].diff()
            gain = (delta.where(delta > 0, 0)).fillna(0)
            loss = (-delta.where(delta < 0, 0)).fillna(0)
            
            for w in windows:
                avg_gain = gain.rolling(window=w).mean()
                avg_loss = loss.rolling(window=w).mean()
                rs = avg_gain / (avg_loss + 1e-8)
                df[f'rsi_{w}'] = 100 - (100 / (1 + rs))
                
                # Bollinger Position
                ma = df['n_midprice'].rolling(window=w).mean()
                std = df['n_midprice'].rolling(window=w).std()
                df[f'boll_{w}'] = (df['n_midprice'] - ma) / (2 * std + 1e-8)
                
                # Rolling OFI
                df[f'ofi_sum_{w}'] = df['ofi'].rolling(window=w).sum()
                
                # Volatility
                df[f'std_{w}'] = std
                
                # ROC
                df[f'roc_{w}'] = df['n_midprice'].diff(w)
                
                # Skewness & Kurtosis (Higher Order Moments)
                if w >= 20: # Only for larger windows to save time
                    df[f'skew_{w}'] = df['n_midprice'].rolling(window=w).skew()
                    df[f'kurt_{w}'] = df['n_midprice'].rolling(window=w).kurt()

            # --- 3.1 Lagged Features & Acceleration ---
            # Acceleration
            df['acc_10'] = df['roc_10'].diff()
            
            # Lags
            lags = [1, 2, 3, 5]
            features_to_lag = ['ofi', 'wmp_div', 'depth_imbalance', 'roc_10', 'rsi_10']
            lag_cols = []
            
            for feat in features_to_lag:
                for lag in lags:
                    col_name = f'{feat}_lag{lag}'
                    df[col_name] = df[feat].shift(lag)
                    lag_cols.append(col_name)

            # --- 4. Base Features ---
            df['amount_delta'] = np.log1p(df['amount_delta'])
            df['spread'] = df['n_ask1'] - df['n_bid1']
            df['imbalance'] = (df['n_bsize1'] - df['n_asize1']) / (df['n_bsize1'] + df['n_asize1'] + 1e-8)

            # --- Labels & Returns ---
            label_cols = ['label_5', 'label_10', 'label_20', 'label_40', 'label_60']
            horizons = [5, 10, 20, 40, 60]
            
            future_rets = []
            for h in horizons:
                ret = df['n_midprice'].shift(-h) - df['n_midprice']
                future_rets.append(ret)
                
            for i, h in enumerate(horizons):
                df[f'ret_{h}'] = future_rets[i]

            # --- Merge Deep Features ---
            if self.deep_features_dir:
                npy_path = os.path.join(self.deep_features_dir, os.path.basename(fp).replace('.csv', '.npy'))
                if os.path.exists(npy_path):
                    deep_feats = np.load(npy_path) # (N-99, 64)
                    
                    # Deep features start from index 99
                    # We need to slice df to match
                    if len(df) > 99:
                        # Check length alignment
                        expected_len = len(df) - 99
                        if len(deep_feats) == expected_len:
                            # Slice df to keep only rows [99:]
                            df = df.iloc[99:].copy()
                            
                            # Add deep features
                            for d in range(deep_feats.shape[1]):
                                df[f'deep_{d}'] = deep_feats[:, d]
                        else:
                            print(f"Warning: Length mismatch for {fp}. DF: {len(df)}, NPY: {len(deep_feats)}. Skipping.")
                            continue
                    else:
                        continue
                else:
                    print(f"Warning: Deep features not found for {fp}. Skipping.")
                    continue
            
            # Drop NaN
            df_clean = df.dropna()
            if len(df_clean) == 0: continue
            
            # Feature Columns
            self.feature_names = ['n_close', 'n_midprice', 'amount_delta', 'spread', 'imbalance', 
                            'wmp', 'wmp_div', 'depth_imbalance', 'ask_slope', 'bid_slope', 'ofi', 'acc_10'] + \
                           [f'n_bid{i}' for i in range(1,6)] + [f'n_ask{i}' for i in range(1,6)] + \
                           [f'n_bsize{i}' for i in range(1,6)] + [f'n_asize{i}' for i in range(1,6)] + \
                           [f'rsi_{w}' for w in windows] + \
                           [f'boll_{w}' for w in windows] + \
                           [f'ofi_sum_{w}' for w in windows] + \
                           [f'std_{w}' for w in windows] + \
                           [f'roc_{w}' for w in windows] + \
                           [f'skew_{w}' for w in windows if w >= 20] + \
                           [f'kurt_{w}' for w in windows if w >= 20] + \
                           lag_cols
            
            if self.deep_features_dir:
                self.feature_names.extend([f'deep_{d}' for d in range(64)])

            X = df_clean[self.feature_names].values.astype(np.float32)
            y = df_clean[label_cols].values.astype(np.int32)
            rets = df_clean[[f'ret_{h}' for h in horizons]].values.astype(np.float32)
            
            all_features.append(X)
            all_labels.append(y)
            all_returns.append(rets)
            
        # 合并所有文件的数据
        X_all = np.concatenate(all_features, axis=0)
        y_all = np.concatenate(all_labels, axis=0)
        rets_all = np.concatenate(all_returns, axis=0)
        
        return X_all, y_all, rets_all

if __name__ == '__main__':
    # Test
    ds = XGBDataset('data', split='train')
    X, y, r = ds.load_data()
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
