import matplotlib.pyplot as plt
import xgboost as xgb
import pandas as pd
import numpy as np
import os
import glob
import torch
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.deeplob import DeepLOB
from utils.xgb_dataset import XGBDataset

# 设置风格
plt.style.use('seaborn-v0_8-whitegrid')
# plt.rcParams['font.sans-serif'] = ['SimHei'] # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号

def plot_lob_snapshot(data_path, save_path='lob_snapshot.png'):
    """绘制 LOB 深度图 (Cumulative Volume)"""
    print(f"Plotting LOB snapshot from {data_path}...")
    df = pd.read_csv(data_path)
    row = df.iloc[100] # 取第100行
    
    bids = [row[f'n_bid{i}'] for i in range(1, 6)]
    bid_sizes = [row[f'n_bsize{i}'] for i in range(1, 6)]
    asks = [row[f'n_ask{i}'] for i in range(1, 6)]
    ask_sizes = [row[f'n_asize{i}'] for i in range(1, 6)]
    
    # 计算累计量
    cum_bid_sizes = np.cumsum(bid_sizes)
    cum_ask_sizes = np.cumsum(ask_sizes)
    
    plt.figure(figsize=(10, 6))
    
    # Bid Side (Green for Buy)
    plt.step(bids, cum_bid_sizes, where='post', color='green', label='Bid (Buy)')
    plt.fill_between(bids, cum_bid_sizes, step='post', alpha=0.3, color='green')
    
    # Ask Side (Red for Sell)
    plt.step(asks, cum_ask_sizes, where='pre', color='red', label='Ask (Sell)')
    plt.fill_between(asks, cum_ask_sizes, step='pre', alpha=0.3, color='red')
    
    plt.xlabel('Price')
    plt.ylabel('Cumulative Volume')
    plt.title('Limit Order Book Depth Chart')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved {save_path}")

def plot_feature_importance(model_path, save_path='feature_importance.png'):
    """绘制特征重要性"""
    print(f"Plotting feature importance from {model_path}...")
    bst = xgb.Booster()
    bst.load_model(model_path)
    
    # 获取重要性
    importance = bst.get_score(importance_type='gain')
    sorted_idx = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20] # Top 20
    
    feats = [k for k, v in sorted_idx]
    scores = [v for k, v in sorted_idx]
    
    # 区分颜色: Deep Features vs Others
    colors = ['#1f77b4' if 'deep' in f else '#ff7f0e' for f in feats]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(scores)), scores, color=colors)
    plt.yticks(range(len(scores)), feats)
    plt.gca().invert_yaxis()
    plt.xlabel('Gain (Importance)')
    plt.title('Top 20 Feature Importance (Blue: Deep Features, Orange: Hand-crafted)')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved {save_path}")

def plot_prediction_distribution(preds, threshold, save_path='pred_dist.png'):
    """绘制预测分布"""
    print("Plotting prediction distribution...")
    plt.figure(figsize=(10, 6))
    plt.hist(preds, bins=100, color='gray', alpha=0.7, label='Predictions')
    plt.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Buy Threshold ({threshold:.4f})')
    plt.axvline(-threshold, color='green', linestyle='--', linewidth=2, label=f'Sell Threshold ({-threshold:.4f})')
    
    plt.xlabel('Predicted Return')
    plt.ylabel('Count')
    plt.title('Prediction Distribution & Dynamic Thresholding')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved {save_path}")

def plot_cumulative_pnl(preds, rets, threshold, save_path='cumulative_pnl.png'):
    """绘制累计 PnL"""
    print("Plotting cumulative PnL...")
    signals = np.zeros_like(preds)
    signals[preds > threshold] = 1  # Long
    signals[preds < -threshold] = -1 # Short
    
    pnl = signals * rets
    cum_pnl = np.cumsum(pnl)
    
    plt.figure(figsize=(12, 6))
    plt.plot(cum_pnl, label='Stacking Strategy', color='purple', linewidth=2)
    plt.xlabel('Time (Ticks)')
    plt.ylabel('Cumulative PnL')
    plt.title('Cumulative PnL Curve (Validation Set Sample)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved {save_path}")

def run_inference_sample():
    """运行小样本推理以生成数据"""
    print("Running inference on sample data...")
    # 1. Load one file
    ds = XGBDataset('data', split='val', deep_features_dir='data/deep_features')
    # Hack: force load only first 2 files to be fast
    ds.active_files = ds.active_files[:2] 
    X, y, rets_all = ds.load_data()
    rets = rets_all[:, 2] # Horizon 20
    
    # 2. Load Model
    bst = xgb.Booster()
    bst.load_model('checkpoints/XGB_Stacking/xgb_h20_seed42.json')
    
    # 3. Predict
    dtest = xgb.DMatrix(X, feature_names=ds.feature_names)
    preds = bst.predict(dtest)
    
    return preds, rets

if __name__ == "__main__":
    # 1. LOB Snapshot
    data_files = glob.glob('data/*.csv')
    if data_files:
        plot_lob_snapshot(data_files[0])
    
    # 2. Feature Importance
    model_path = 'checkpoints/XGB_Stacking/xgb_h20_seed42.json'
    if os.path.exists(model_path):
        plot_feature_importance(model_path)
        
    # 3. Inference & PnL Plots
    if os.path.exists(model_path):
        preds, rets = run_inference_sample()
        
        # Dynamic threshold for visualization to ensure we see signals
        # We pick a threshold that triggers on top 0.5% of absolute predictions
        threshold = np.percentile(np.abs(preds), 99.5)
        print(f"Dynamic threshold for visualization: {threshold:.6f}")
        
        plot_prediction_distribution(preds, threshold)
        plot_cumulative_pnl(preds, rets, threshold)
