import argparse
import os
import numpy as np
import xgboost as xgb
from utils.xgb_dataset import XGBDataset

def evaluate_ensemble(args):
    # 1. Load Data
    print("Loading Validation Data...")
    val_ds = XGBDataset(args.data_dir, split='val', deep_features_dir=args.deep_features_dir)
    X_val, y_val_all, rets_val_all = val_ds.load_data()
    
    # Horizon 20
    h_idx = 2
    rets_val = rets_val_all[:, h_idx]
    dval = xgb.DMatrix(X_val, feature_names=val_ds.feature_names)
    
    # 2. Load Models
    models = []
    for seed in args.seeds:
        model_path = os.path.join(args.model_dir, f'xgb_h20_seed{seed}.json')
        if os.path.exists(model_path):
            print(f"Loading {model_path}...")
            bst = xgb.Booster()
            bst.load_model(model_path)
            models.append(bst)
        else:
            print(f"Warning: {model_path} not found.")
            
    if not models:
        print("No models loaded!")
        return

    # 3. Predict & Average
    print(f"Ensembling {len(models)} models...")
    all_preds = []
    for model in models:
        all_preds.append(model.predict(dval))
        
    avg_preds = np.mean(all_preds, axis=0)
    
    # 4. Search Best Threshold
    print("Searching for best threshold for Ensemble...")
    max_abs_pred = np.max(np.abs(avg_preds))
    thresholds = np.linspace(0, max_abs_pred, 200)
    
    best_pnl = -np.inf
    best_thr = 0.0
    best_metrics = {}
    
    print(f"{'Thr':<10} | {'Recall':<8} | {'Avg PnL':<12} | {'PnL/Trade':<12} | {'Trades':<8}")
    print("-" * 60)
    
    for thr in thresholds:
        if thr == 0: continue
        
        signals = np.ones(len(avg_preds), dtype=int)
        signals[avg_preds > thr] = 2
        signals[avg_preds < -thr] = 0
        
        n_traded = np.sum(signals != 1)
        recall = n_traded / len(avg_preds)
        
        if n_traded == 0: continue
        
        pnl_arr = np.zeros(len(avg_preds))
        pnl_arr[signals == 2] = rets_val[signals == 2]
        pnl_arr[signals == 0] = -rets_val[signals == 0]
        
        total_pnl = np.sum(pnl_arr)
        avg_pnl_per_trade = total_pnl / n_traded
        
        # Print some candidates near 3%
        if 0.028 <= recall <= 0.035:
             print(f"{thr:<10.6f} | {recall*100:<7.2f}% | {total_pnl/len(avg_preds):.8f}   | {avg_pnl_per_trade:.8f}   | {n_traded:<8}")

        if recall >= 0.03:
            if avg_pnl_per_trade > best_pnl:
                best_pnl = avg_pnl_per_trade
                best_thr = thr
                best_metrics = {
                    'recall': recall,
                    'n_traded': n_traded,
                    'precision': np.sum(((signals==2)&(rets_val>0))|((signals==0)&(rets_val<0))) / n_traded
                }
                
    print("=" * 60)
    print(f"Best Ensemble Result (Recall >= 3%)")
    print(f"Threshold:   {best_thr:.6f}")
    print(f"Recall:      {best_metrics['recall']*100:.4f}%")
    print(f"Precision:   {best_metrics['precision']*100:.4f}%")
    print(f"PnL / Trade: {best_pnl:.8f}")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--deep_features_dir', type=str, default='data/deep_features')
    parser.add_argument('--model_dir', type=str, default='checkpoints/XGB_Stacking')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    args = parser.parse_args()
    evaluate_ensemble(args)
