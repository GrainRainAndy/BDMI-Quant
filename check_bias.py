import xgboost as xgb
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.xgb_dataset import XGBDataset

def check_bias():
    print("Running inference on sample data to check bias...")
    # 1. Load one file
    ds = XGBDataset('data', split='val', deep_features_dir='data/deep_features')
    # Hack: force load only first 2 files to be fast
    ds.active_files = ds.active_files[:2] 
    X, y, rets_all = ds.load_data()
    
    # 2. Load Model
    bst = xgb.Booster()
    bst.load_model('checkpoints/XGB_Stacking/xgb_h20_seed42.json')
    
    # 3. Predict
    dtest = xgb.DMatrix(X, feature_names=ds.feature_names)
    preds = bst.predict(dtest)
    
    # 4. Analyze
    threshold = np.percentile(np.abs(preds), 99.5)
    
    n_buy = np.sum(preds > threshold)
    n_sell = np.sum(preds < -threshold)
    n_total = len(preds)
    
    mean_pred = np.mean(preds)
    median_pred = np.median(preds)
    
    print(f"Total Samples: {n_total}")
    print(f"Threshold (99.5% abs): {threshold:.6f}")
    print(f"Num Buys (> {threshold:.6f}): {n_buy} ({n_buy/n_total*100:.2f}%)")
    print(f"Num Sells (< -{threshold:.6f}): {n_sell} ({n_sell/n_total*100:.2f}%)")
    print(f"Mean Prediction: {mean_pred:.6f}")
    print(f"Median Prediction: {median_pred:.6f}")
    
    if n_buy > n_sell * 1.5:
        print("CONCLUSION: Significant BUY bias.")
    elif n_sell > n_buy * 1.5:
        print("CONCLUSION: Significant SELL bias.")
    else:
        print("CONCLUSION: Relatively balanced.")

if __name__ == "__main__":
    check_bias()