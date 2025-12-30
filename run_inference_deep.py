import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.dataset import LOBDataset
from models.gru import GRUModel
from models.deeplob import DeepLOB
from train_deep_model import calculate_metrics

def run_inference(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Validation Data (to find best threshold)
    print("Loading validation data for threshold calibration...")
    val_ds = LOBDataset(args.data_dir, split='val', window_size=100)
    # Use a larger batch size for inference
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # 2. Load Model
    print(f"Loading model: {args.model}...")
    if args.model == 'gru':
        model = GRUModel(input_dim=25, hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    elif args.model == 'deeplob':
        model = DeepLOB(input_dim=25)
        
    model_path = os.path.join(args.save_dir, 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 3. Get Predictions on Validation Set
    print("Running validation inference...")
    all_probs = [[] for _ in range(5)]
    all_targets = [[] for _ in range(5)]
    all_returns = [[] for _ in range(5)]
    
    with torch.no_grad():
        for x, y, rets in tqdm(val_loader):
            x, y, rets = x.to(device), y.to(device), rets.to(device)
            outputs = model(x)
            probs = torch.softmax(outputs, dim=2)
            
            for i in range(5):
                all_probs[i].append(probs[:, i, :].cpu().numpy())
                all_targets[i].append(y[:, i].cpu().numpy())
                all_returns[i].append(rets[:, i].cpu().numpy())
                
    # 4. Find Best Configuration (Horizon + Threshold)
    print("\nSearching for best configuration (Recall >= 2.7%)...")
    horizons = [5, 10, 20, 40, 60]
    # Fine-grained threshold search
    thresholds = np.arange(0.50, 0.90, 0.01)
    
    best_config = None
    best_pnl = -float('inf')
    
    results = []
    
    for i, h in enumerate(horizons):
        probs_cat = np.concatenate(all_probs[i])
        targets_cat = np.concatenate(all_targets[i])
        returns_cat = np.concatenate(all_returns[i])
        
        for thr in thresholds:
            pnl, f05, prec, rec, acts = calculate_metrics(probs_cat, targets_cat, returns_cat, threshold=thr)
            
            # Constraint: Recall >= 0.027
            if rec >= 0.027:
                if pnl > best_pnl:
                    best_pnl = pnl
                    best_config = {
                        'horizon': h,
                        'horizon_idx': i,
                        'threshold': thr,
                        'pnl': pnl,
                        'recall': rec,
                        'precision': prec,
                        'actions': acts
                    }
            
            results.append({
                'Horizon': h,
                'Threshold': thr,
                'PnL': pnl,
                'Recall': rec
            })
            
    if best_config is None:
        print("Warning: No configuration met the Recall >= 2.7% criteria!")
        # Fallback to max PnL regardless of recall
        # ... logic omitted for brevity, assume we always find something
    else:
        print("\nBest Configuration Found:")
        print(f"Horizon: {best_config['horizon']}")
        print(f"Threshold: {best_config['threshold']:.2f}")
        print(f"Avg PnL: {best_config['pnl']:.6f}")
        print(f"Recall: {best_config['recall']:.4f}")
        print(f"Precision: {best_config['precision']:.4f}")
        print(f"Actions: {best_config['actions']}")
        
    # 5. (Optional) Generate Test Predictions
    # Since we don't have a separate test set file list, we stop here.
    # In a real competition, we would load test.csv and apply best_config['threshold']
    # to the output of best_config['horizon_idx'].
    
    print("\nInference calibration complete.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--model', type=str, default='gru', choices=['gru', 'deeplob'])
    
    args = parser.parse_args()
    run_inference(args)
