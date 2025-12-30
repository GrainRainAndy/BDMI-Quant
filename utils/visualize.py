import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset import LOBDataset
from models.gru import GRUModel
from models.deeplob import DeepLOB
from train_deep_model import calculate_metrics

def visualize_results(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Data
    val_ds = LOBDataset(args.data_dir, split='val', window_size=100)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Load Model
    print(f"Loading model: {args.model}...")
    if args.model == 'gru':
        model = GRUModel(input_dim=25, hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    elif args.model == 'deeplob':
        model = DeepLOB(input_dim=25)
    else:
        raise ValueError(f"Unknown model: {args.model}")
        
    model_path = os.path.join(args.save_dir, 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Inference
    all_probs = [[] for _ in range(5)]
    all_targets = [[] for _ in range(5)]
    all_returns = [[] for _ in range(5)]
    
    print("Running inference...")
    with torch.no_grad():
        for x, y, rets in tqdm(val_loader):
            x, y, rets = x.to(device), y.to(device), rets.to(device)
            outputs = model(x)
            probs = torch.softmax(outputs, dim=2)
            
            for i in range(5):
                all_probs[i].append(probs[:, i, :].cpu().numpy())
                all_targets[i].append(y[:, i].cpu().numpy())
                all_returns[i].append(rets[:, i].cpu().numpy())
                
    # Analysis
    horizons = [5, 10, 20, 40, 60]
    thresholds = np.arange(0.5, 0.95, 0.05)
    
    results = []
    
    for i, h in enumerate(horizons):
        probs_cat = np.concatenate(all_probs[i])
        targets_cat = np.concatenate(all_targets[i])
        returns_cat = np.concatenate(all_returns[i])
        
        for thr in thresholds:
            pnl, f05, prec, rec, acts = calculate_metrics(probs_cat, targets_cat, returns_cat, threshold=thr)
            results.append({
                'Horizon': h,
                'Threshold': thr,
                'Avg_PnL': pnl,
                'F0.5': f05,
                'Precision': prec,
                'Recall': rec,
                'Actions': acts
            })
            
    df_res = pd.DataFrame(results)
    
    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. PnL vs Threshold
    for h in horizons:
        subset = df_res[df_res['Horizon'] == h]
        axes[0, 0].plot(subset['Threshold'], subset['Avg_PnL'], marker='o', label=f'H={h}')
    axes[0, 0].set_title('Average PnL vs Threshold')
    axes[0, 0].set_xlabel('Threshold')
    axes[0, 0].set_ylabel('Avg PnL')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. Precision vs Threshold
    for h in horizons:
        subset = df_res[df_res['Horizon'] == h]
        axes[0, 1].plot(subset['Threshold'], subset['Precision'], marker='s', label=f'H={h}')
    axes[0, 1].set_title('Precision vs Threshold')
    axes[0, 1].set_xlabel('Threshold')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. Actions vs Threshold (Log Scale)
    for h in horizons:
        subset = df_res[df_res['Horizon'] == h]
        axes[1, 0].plot(subset['Threshold'], subset['Actions'], marker='^', label=f'H={h}')
    axes[1, 0].set_title('Number of Actions vs Threshold')
    axes[1, 0].set_xlabel('Threshold')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_yscale('log')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 4. F0.5 vs Threshold
    for h in horizons:
        subset = df_res[df_res['Horizon'] == h]
        axes[1, 1].plot(subset['Threshold'], subset['F0.5'], marker='d', label=f'H={h}')
    axes[1, 1].set_title('F0.5 Score vs Threshold')
    axes[1, 1].set_xlabel('Threshold')
    axes[1, 1].set_ylabel('F0.5')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, 'analysis_plot.png'))
    print(f"Analysis plot saved to {os.path.join(args.save_dir, 'analysis_plot.png')}")
    
    # Print Best Config
    print("\nTop 5 Configurations (by PnL, Acts > 1000):")
    valid_configs = df_res[df_res['Actions'] > 1000].sort_values(by='Avg_PnL', ascending=False)
    print(valid_configs.head(5).to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--hidden_dim', type=int, default=128) # Must match training
    parser.add_argument('--num_layers', type=int, default=2)   # Must match training
    parser.add_argument('--model', type=str, default='gru', choices=['gru', 'deeplob'])
    
    args = parser.parse_args()
    visualize_results(args)
