import argparse
import os
import numpy as np
import xgboost as xgb
import joblib
from utils.xgb_dataset import XGBDataset
from sklearn.metrics import classification_report, confusion_matrix

def calculate_metrics(preds, labels, returns, threshold):
    """
    preds: (N, 3) probabilities
    labels: (N,)
    returns: (N,) future return
    threshold: float
    """
    # preds[:, 2] is prob of UP (Class 2)
    # preds[:, 0] is prob of DOWN (Class 0)
    
    n_samples = len(labels)
    
    # Generate signals
    # 2 if prob_2 > thr
    # 0 if prob_0 > thr
    # 1 otherwise (or if both > thr, usually pick max, but here we prioritize confidence)
    
    signals = np.ones(n_samples, dtype=int)
    
    # Simple logic: if p2 > thr -> 2, elif p0 > thr -> 0. 
    # (Assuming we don't have both > thr often if thr > 0.5, but for lower thr we might.
    #  Let's use argmax if both exceed, or just priority.)
    
    # Vectorized approach
    is_up = preds[:, 2] > threshold
    is_down = preds[:, 0] > threshold
    
    # Conflict resolution: if both, pick higher prob
    conflict = is_up & is_down
    if np.any(conflict):
        better_up = preds[:, 2] > preds[:, 0]
        is_up[conflict] = better_up[conflict]
        is_down[conflict] = ~better_up[conflict]
        
    signals[is_up] = 2
    signals[is_down] = 0
    
    # Calculate Recall (Coverage)
    # Recall = (Count of Signals != 1) / Total Samples
    n_traded = np.sum(signals != 1)
    recall = n_traded / n_samples
    
    # Calculate PnL
    # If signal 2 (Long), PnL = return
    # If signal 0 (Short), PnL = -return
    # If signal 1 (Hold), PnL = 0
    
    pnl_arr = np.zeros(n_samples)
    pnl_arr[signals == 2] = returns[signals == 2]
    pnl_arr[signals == 0] = -returns[signals == 0]
    
    # Fee adjustment (optional, if needed. Assuming returns are raw midprice changes)
    # If there's a fee, subtract it. For now, raw PnL.
    
    avg_pnl = np.mean(pnl_arr) # This is average over ALL samples
    # Usually "Average PnL" in the prompt context meant "Average PnL per trade" or "Total PnL / Total Samples"?
    # Re-reading previous context: "Average PnL" usually refers to the mean PnL over the whole dataset (including zeros), 
    # or sometimes mean PnL per executed trade.
    # In `inference.py` (DeepLOB), it was `total_pnl / len(dataset)`. So it's average over all samples.
    
    return recall, avg_pnl

def search_best_threshold(preds, labels, returns, min_recall=0.03):
    best_thr = 0.0
    best_pnl = -np.inf
    best_recall = 0.0
    
    # Search range
    thresholds = np.arange(0.3, 0.95, 0.05)
    
    print(f"{'Thr':<6} | {'Recall':<8} | {'PnL':<10}")
    print("-" * 30)
    
    for thr in thresholds:
        recall, pnl = calculate_metrics(preds, labels, returns, thr)
        print(f"{thr:<6.2f} | {recall*100:<7.2f}% | {pnl:.6f}")
        
        if recall >= min_recall:
            if pnl > best_pnl:
                best_pnl = pnl
                best_thr = thr
                best_recall = recall
                
    return best_thr, best_pnl, best_recall

def search_best_threshold_reg(preds, returns, min_recall=0.001):
    best_thr = 0.0
    best_pnl = -np.inf
    best_recall = 0.0
    
    # Search range for regression
    # preds are returns, so they are small (e.g. 0.001)
    # We need to check the distribution of preds
    max_abs_pred = np.max(np.abs(preds))
    print(f"Max abs prediction: {max_abs_pred:.6f}")
    
    # Fine-grained search near the tail
    thresholds = np.linspace(0, max_abs_pred, 200)
    
    print(f"{'Thr':<10} | {'Recall':<8} | {'Avg PnL':<12} | {'PnL/Trade':<12} | {'Trades':<8}")
    print("-" * 60)
    
    for thr in thresholds:
        if thr == 0: continue
        
        # Signal
        signals = np.ones(len(preds), dtype=int)
        signals[preds > thr] = 2
        signals[preds < -thr] = 0
        
        n_traded = np.sum(signals != 1)
        recall = n_traded / len(preds)
        
        if n_traded == 0: continue
        
        pnl_arr = np.zeros(len(preds))
        pnl_arr[signals == 2] = returns[signals == 2]
        pnl_arr[signals == 0] = -returns[signals == 0]
        
        total_pnl = np.sum(pnl_arr)
        avg_pnl = total_pnl / len(preds) # Per Sample PnL
        pnl_per_trade = total_pnl / n_traded # Per Trade PnL
        
        if recall >= 0.001 and recall <= 0.2: # Focus on the tail
             if n_traded > 100: # Ensure statistical significance
                print(f"{thr:<10.6f} | {recall*100:<7.2f}% | {avg_pnl:.8f}   | {pnl_per_trade:.8f}   | {n_traded:<8}")
        
        if recall >= min_recall:
            if avg_pnl > best_pnl:
                best_pnl = avg_pnl
                best_thr = thr
                best_recall = recall
                
    return best_thr, best_pnl, best_recall

def main(args):
    # 1. Load Data
    print("Loading Training Data...")
    train_ds = XGBDataset(args.data_dir, split='train', deep_features_dir=args.deep_features_dir)
    X_train, y_train_all, rets_train_all = train_ds.load_data()
    
    print("Loading Validation Data...")
    val_ds = XGBDataset(args.data_dir, split='val', deep_features_dir=args.deep_features_dir)
    X_val, y_val_all, rets_val_all = val_ds.load_data()
    
    # Select Horizon
    # Horizons: 5, 10, 20, 40, 60
    h_map = {5:0, 10:1, 20:2, 40:3, 60:4}
    h_idx = h_map[args.horizon]
    
    y_train = y_train_all[:, h_idx]
    y_val = y_val_all[:, h_idx]
    rets_train = rets_train_all[:, h_idx]
    rets_val = rets_val_all[:, h_idx]
    
    print(f"Training for Horizon {args.horizon} (Index {h_idx})")
    print(f"Train samples: {len(y_train)}, Val samples: {len(y_val)}")
    
    # 2. Train XGBoost
    # Use GPU if available
    tree_method = 'hist'
    device = 'cpu'
    # Check for GPU (simple check, user said they have 4090)
    try:
        import torch
        if torch.cuda.is_available():
            tree_method = 'hist'
            device = 'cuda'
            print("Using GPU for XGBoost")
    except:
        pass

    if args.mode == 'classification':
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=train_ds.feature_names)
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=train_ds.feature_names)
        
        params = {
            'objective': 'multi:softprob',
            'num_class': 3,
            'max_depth': 6,
            'eta': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'tree_method': tree_method,
            'device': device,
            'eval_metric': 'mlogloss'
        }
    else: # regression
        dtrain = xgb.DMatrix(X_train, label=rets_train, feature_names=train_ds.feature_names)
        dval = xgb.DMatrix(X_val, label=rets_val, feature_names=train_ds.feature_names)
        
        # Optimized Params (from Random Search)
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 8,
            'eta': 0.1,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'min_child_weight': 1,
            'gamma': 0,
            'reg_alpha': 0.1,
            'reg_lambda': 5,
            'tree_method': tree_method,
            'device': device,
            'eval_metric': 'rmse',
            'seed': args.seed
        }
        
        # Override with config params if available
        if hasattr(args, 'xgb_params') and args.xgb_params:
            params.update(args.xgb_params)
            # Ensure seed is consistent
            params['seed'] = args.seed

    evals = [(dtrain, 'train'), (dval, 'val')]
    
    print("Start Training...")
    model = xgb.train(
        params, 
        dtrain, 
        num_boost_round=1000, 
        evals=evals, 
        early_stopping_rounds=50, 
        verbose_eval=50
    )
    
    # 3. Evaluate
    print("Predicting on Validation Set...")
    preds = model.predict(dval) # (N, 3) or (N,)
    
    # 4. Threshold Search
    print("Searching for best threshold (Recall >= 3%)...")
    
    if args.mode == 'classification':
        max_prob = np.max(preds)
        print(f"Max predicted probability: {max_prob:.4f}")
        best_thr, best_pnl, best_recall = search_best_threshold(preds, y_val, rets_val, min_recall=0.03)
    else:
        # Regression threshold search
        # preds is (N,)
        # Signal: > thr -> 2, < -thr -> 0
        # We need a new search function or adapt existing one
        best_thr, best_pnl, best_recall = search_best_threshold_reg(preds, rets_val, min_recall=0.03)

    print("="*40)
    print(f"Results for Horizon {args.horizon} ({args.mode})")
    print(f"Best Threshold: {best_thr:.6f}")
    print(f"Recall:         {best_recall*100:.2f}%")
    print(f"Average PnL:    {best_pnl:.6f}")
    print("="*40)
    
    # 5. Save Model
    os.makedirs(args.save_dir, exist_ok=True)
    if args.model_name:
        model_path = os.path.join(args.save_dir, args.model_name)
    else:
        model_path = os.path.join(args.save_dir, f'xgb_h{args.horizon}_{args.mode}.json')
    model.save_model(model_path)
    print(f"Model saved to {model_path}")
    
    # 6. Feature Importance
    importance = model.get_score(importance_type='gain')
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 20 Features by Gain:")
    for k, v in sorted_importance[:20]:
        print(f"{k}: {v:.2e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to config json')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--horizon', type=int, default=40, choices=[5, 10, 20, 40, 60])
    parser.add_argument('--mode', type=str, default='classification', choices=['classification', 'regression'])
    parser.add_argument('--deep_features_dir', type=str, default=None, help='Directory containing extracted deep features (.npy)')
    args = parser.parse_args()
    
    if args.config:
        import json
        with open(args.config, 'r') as f:
            config = json.load(f)
            for k, v in config.items():
                setattr(args, k, v)
                
    main(args)
