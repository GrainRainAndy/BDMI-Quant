import argparse
import os
import numpy as np
import xgboost as xgb
import random
import itertools
from utils.xgb_dataset import XGBDataset

def search_best_threshold_silent(preds, returns, min_recall=0.03):
    best_pnl = -np.inf
    best_thr = 0.0
    
    max_abs_pred = np.max(np.abs(preds))
    thresholds = np.linspace(0, max_abs_pred, 100)
    
    for thr in thresholds:
        if thr == 0: continue
        
        signals = np.ones(len(preds), dtype=int)
        signals[preds > thr] = 2
        signals[preds < -thr] = 0
        
        n_traded = np.sum(signals != 1)
        recall = n_traded / len(preds)
        
        if recall < min_recall:
            continue
            
        pnl_arr = np.zeros(len(preds))
        pnl_arr[signals == 2] = returns[signals == 2]
        pnl_arr[signals == 0] = -returns[signals == 0]
        
        avg_pnl = np.sum(pnl_arr) / n_traded # PnL per Trade
        
        if avg_pnl > best_pnl:
            best_pnl = avg_pnl
            best_thr = thr
            
    return best_pnl

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--deep_features_dir', type=str, default='data/deep_features')
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--trials', type=int, default=15)
    args = parser.parse_args()

    # 1. Load Data
    print("Loading Data for Tuning...")
    train_ds = XGBDataset(args.data_dir, split='train', deep_features_dir=args.deep_features_dir)
    X_train, y_train_all, rets_train_all = train_ds.load_data()
    
    val_ds = XGBDataset(args.data_dir, split='val', deep_features_dir=args.deep_features_dir)
    X_val, y_val_all, rets_val_all = val_ds.load_data()
    
    # Horizon 20
    h_idx = 2
    rets_train = rets_train_all[:, h_idx]
    rets_val = rets_val_all[:, h_idx]
    
    dtrain = xgb.DMatrix(X_train, label=rets_train, feature_names=train_ds.feature_names)
    dval = xgb.DMatrix(X_val, label=rets_val, feature_names=train_ds.feature_names)
    
    # 2. Search Space
    param_grid = {
        'max_depth': [4, 6, 8],
        'eta': [0.01, 0.05, 0.1],
        'subsample': [0.6, 0.8, 0.9],
        'colsample_bytree': [0.6, 0.8, 0.9],
        'min_child_weight': [1, 5],
        'gamma': [0, 0.1, 0.5],
        'reg_alpha': [0, 0.1, 1],
        'reg_lambda': [0.1, 1, 5]
    }
    
    print(f"Starting Random Search ({args.trials} trials)...")
    print(f"{'Trial':<5} | {'Params':<60} | {'PnL':<10}")
    print("-" * 80)
    
    best_global_pnl = -np.inf
    best_params = None
    
    for i in range(args.trials):
        # Sample params
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'tree_method': 'hist',
            'device': 'cuda',
            'verbosity': 0
        }
        
        # Randomly sample from grid
        sampled = {k: random.choice(v) for k, v in param_grid.items()}
        params.update(sampled)
        
        # Train
        try:
            model = xgb.train(
                params, 
                dtrain, 
                num_boost_round=1000, 
                evals=[(dval, 'val')], 
                early_stopping_rounds=30, 
                verbose_eval=False
            )
            
            preds = model.predict(dval)
            pnl = search_best_threshold_silent(preds, rets_val, min_recall=0.03)
            
            param_str = str(sampled)
            print(f"{i+1:<5} | {param_str[:60]:<60} | {pnl:.6f}")
            
            if pnl > best_global_pnl:
                best_global_pnl = pnl
                best_params = params
                print(f"   >>> New Best! {best_global_pnl:.6f}")
                
        except Exception as e:
            print(f"Trial {i+1} failed: {e}")
            
    print("=" * 80)
    print("Best PnL:", best_global_pnl)
    print("Best Params:", best_params)

if __name__ == "__main__":
    main()
