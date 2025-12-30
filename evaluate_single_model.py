import argparse
import os
import numpy as np
import xgboost as xgb
import pandas as pd
from utils.xgb_dataset import XGBDataset
from sklearn.metrics import precision_score, recall_score, fbeta_score

def evaluate(args):
    # 1. Load Data
    print("Loading Validation Data...")
    val_ds = XGBDataset(args.data_dir, split='val', deep_features_dir=args.deep_features_dir)
    X_val, y_val_all, rets_val_all = val_ds.load_data()
    
    # Horizon 20
    h_idx = 2 # 5, 10, 20, 40, 60
    rets_val = rets_val_all[:, h_idx]
    
    # 2. Load Model
    model = xgb.Booster()
    model.load_model(args.model_path)
    
    # 3. Predict
    dval = xgb.DMatrix(X_val, feature_names=val_ds.feature_names)
    preds = model.predict(dval)
    
    # 4. Apply Threshold
    threshold = args.threshold
    print(f"Evaluating with Threshold: {threshold}")
    
    signals = np.ones(len(preds), dtype=int) # 1 = Hold
    signals[preds > threshold] = 2 # Buy
    signals[preds < -threshold] = 0 # Sell
    
    # 5. Calculate Metrics
    # True Labels for Classification Metrics?
    # We need to convert returns to labels to calculate Precision/Recall/F0.5 in the traditional sense.
    # Usually: 
    # Label 2 if ret > 0 (or ret > cost)
    # Label 0 if ret < 0
    # Label 1 if ret == 0
    # But strictly speaking, Precision = (Correct Trades) / (Total Trades)
    # Correct Trade: Signal 2 and Ret > 0, OR Signal 0 and Ret < 0.
    
    n_trades = np.sum(signals != 1)
    
    if n_trades == 0:
        print("No trades generated!")
        return

    # PnL
    pnl_arr = np.zeros(len(preds))
    pnl_arr[signals == 2] = rets_val[signals == 2]
    pnl_arr[signals == 0] = -rets_val[signals == 0]
    
    total_pnl = np.sum(pnl_arr)
    avg_pnl_per_trade = total_pnl / n_trades
    
    # Classification Metrics
    # We define "Ground Truth" based on the direction of the return
    # This is a bit loose because small returns might be noise, but it's standard for direction prediction.
    true_labels = np.ones(len(preds), dtype=int)
    true_labels[rets_val > 0] = 2
    true_labels[rets_val < 0] = 0
    
    # We only evaluate on the traded samples for Precision
    # But Recall is usually against ALL relevant opportunities.
    # However, in the context of "Recall >= 3%", it usually refers to "Percentage of samples traded" (Coverage), 
    # NOT the classification recall (TP / (TP+FN)).
    # The user prompt "Recall: 3.02% (满足 >= 3% 约束)" implies Coverage.
    # Let's calculate both.
    
    coverage = n_trades / len(preds)
    
    # For Precision/F0.5, we look at the trades we made.
    # Correct trade: (Signal 2 & Ret > 0) or (Signal 0 & Ret < 0)
    correct_trades = ((signals == 2) & (rets_val > 0)) | ((signals == 0) & (rets_val < 0))
    n_correct = np.sum(correct_trades)
    
    precision = n_correct / n_trades
    
    # F0.5 Score
    # F0.5 = (1.25 * P * R) / (0.25 * P + R)
    # Here R usually refers to Classification Recall: Correct Trades / Total Profitable Opportunities.
    # Total Profitable Opportunities: (Ret > 0) + (Ret < 0) (ignoring 0s)
    n_opportunities = np.sum(rets_val != 0)
    class_recall = n_correct / n_opportunities
    
    f05 = (1.25 * precision * class_recall) / (0.25 * precision + class_recall)
    
    print("-" * 30)
    print(f"Metrics for Stacking Model (H=20)")
    print("-" * 30)
    print(f"Threshold:       {threshold}")
    print(f"Trade Count:     {n_trades}")
    print(f"Coverage (Rate): {coverage*100:.4f}% (Target >= 3%)")
    print(f"Precision:       {precision*100:.4f}%")
    print(f"Recall (Class):  {class_recall*100:.4f}%")
    print(f"F0.5 Score:      {f05:.4f}")
    print(f"Average PnL:     {avg_pnl_per_trade:.8f}")
    print("-" * 30)
    
    # Final Score (Custom)
    # Assuming Final Score = Avg PnL (as per previous context)
    print(f"Final Score:     {avg_pnl_per_trade:.8f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--deep_features_dir', type=str, default='data/deep_features')
    parser.add_argument('--model_path', type=str, default='checkpoints/XGB_Stacking/xgb_h20_regression.json')
    parser.add_argument('--threshold', type=float, default=0.001680)
    args = parser.parse_args()
    evaluate(args)
