import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support

from utils.dataset import LOBDataset
from models.gru import GRUModel
from models.deeplob import DeepLOB

def calculate_metrics(preds_prob, targets, returns, threshold=0.6):
    """
    计算 PnL 和 F0.5
    preds_prob: (N, 3) - Softmax 后的概率
    targets: (N,) - 真实标签 0, 1, 2
    returns: (N,) - 真实收益率 (mid_price[t+n] - mid_price[t])
    threshold: 置信度阈值
    """
    # 1. 应用阈值策略
    # 默认预测为 1 (Flat)
    pred_labels = np.ones(len(targets), dtype=int)
    
    # 只有当概率超过阈值时才预测为 0 或 2
    # preds_prob[:, 0] -> Down, preds_prob[:, 2] -> Up
    
    down_mask = preds_prob[:, 0] > threshold
    up_mask = preds_prob[:, 2] > threshold
    
    # 如果同时满足 (极少见)，取概率大的那个，或者优先 Up/Down? 
    # 简单起见，假设不会同时 > 0.6 (因为 sum=1)
    
    pred_labels[down_mask] = 0
    pred_labels[up_mask] = 2
    
    # 2. 计算 F0.5 (只关注 Label 0 和 2?)
    # 官方公式 F0.5 是基于 Precision 和 Recall
    # 这里我们使用 sklearn 计算 macro average 或者 weighted average
    # 但官方只关心 "预测涨跌" 的准确性
    # 我们可以把问题简化为: 二分类 (出手 vs 不出手) 或者 三分类
    # 按照 rule.md: F-Score_beta = ...
    # 通常这是针对每个类别算的。这里我们主要关注 Label 0 和 2 的平均表现
    
    precision, recall, fbeta, _ = precision_recall_fscore_support(
        targets, pred_labels, beta=0.5, labels=[0, 2], average='macro', zero_division=0
    )
    
    # 3. 计算 Average PnL
    # 找出所有预测为 0 或 2 的样本
    act_mask = (pred_labels == 0) | (pred_labels == 2)
    n_acts = np.sum(act_mask)
    
    if n_acts == 0:
        avg_pnl = 0.0
    else:
        # PnL calculation
        # Pred 2 (Up): return
        # Pred 0 (Down): -return
        pnl = np.zeros(len(targets))
        pnl[pred_labels == 2] = returns[pred_labels == 2]
        pnl[pred_labels == 0] = -returns[pred_labels == 0]
        
        avg_pnl = np.sum(pnl) / n_acts
        
    return avg_pnl, fbeta, precision, recall, n_acts

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Enable CuDNN benchmark for faster training on fixed input sizes
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    # --- Data ---
    print("Loading datasets...")
    train_ds = LOBDataset(args.data_dir, split='train', window_size=100)
    val_ds = LOBDataset(args.data_dir, split='val', window_size=100)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    # --- Model ---
    # Input dim = 25 (calculated from dataset)
    if args.model == 'gru':
        model = GRUModel(input_dim=25, hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    elif args.model == 'deeplob':
        model = DeepLOB(input_dim=25, hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    else:
        raise ValueError(f"Unknown model: {args.model}")
        
    model.to(device)
    
    # --- Optimizer ---
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # --- Loss ---
    # Class weights: Down(0) and Up(2) are rare, Flat(1) is common.
    # Give more weight to 0 and 2.
    weights = torch.tensor([5.0, 1.0, 5.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    best_score = -float('inf')
    
    for epoch in range(args.epochs):
        # --- Train ---
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for x, y, _ in pbar:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x) # (B, 5, 3)
            
            # Calculate loss for all 5 horizons
            loss = 0
            for i in range(5):
                loss += criterion(outputs[:, i, :], y[:, i])
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
            
        scheduler.step()
        
        # --- Validation ---
        model.eval()
        val_loss = 0
        
        # Store predictions for metrics
        all_probs = [[] for _ in range(5)]
        all_targets = [[] for _ in range(5)]
        all_returns = [[] for _ in range(5)]
        
        with torch.no_grad():
            for x, y, rets in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                x, y, rets = x.to(device), y.to(device), rets.to(device)
                
                outputs = model(x) # (B, 5, 3)
                probs = torch.softmax(outputs, dim=2)
                
                for i in range(5):
                    loss = criterion(outputs[:, i, :], y[:, i])
                    val_loss += loss.item()
                    
                    all_probs[i].append(probs[:, i, :].cpu().numpy())
                    all_targets[i].append(y[:, i].cpu().numpy())
                    all_returns[i].append(rets[:, i].cpu().numpy())
        
        val_loss /= len(val_loader) * 5 # Average over batches and heads
        
        # Calculate Metrics for each horizon
        print(f"\nValidation Results (Epoch {epoch+1}):")
        
        horizons = [5, 10, 20, 40, 60]
        thresholds = [0.6, 0.7, 0.8]
        
        # 记录本轮最佳 PnL (用于 Model Checkpoint)
        epoch_best_pnl = -float('inf')
        
        for thr in thresholds:
            print(f"--- Threshold {thr} ---")
            print(f"{'Horizon':<10} {'Avg PnL':<15} {'F0.5':<10} {'Prec':<10} {'Recall':<10} {'Acts':<10}")
            
            for i, h in enumerate(horizons):
                probs_cat = np.concatenate(all_probs[i])
                targets_cat = np.concatenate(all_targets[i])
                returns_cat = np.concatenate(all_returns[i])
                
                pnl, f05, prec, rec, acts = calculate_metrics(probs_cat, targets_cat, returns_cat, threshold=thr)
                
                print(f"{h:<10} {pnl:.6f}        {f05:.4f}     {prec:.4f}     {rec:.4f}     {acts:<10}")
                
                # 简单的模型选择逻辑: 
                # 只要有一个 Horizon 在某个阈值下表现出色 (PnL高 且 Acts足够)，就认为这个模型有价值
                if acts > 1000 and pnl > epoch_best_pnl:
                    epoch_best_pnl = pnl
            
        # Save best model based on max single-horizon PnL
        if epoch_best_pnl > best_score:
            best_score = epoch_best_pnl
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))
            print(f"New best model saved! Max PnL: {best_score:.6f}")
            
        print("-" * 80)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to config json')
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--model', type=str, default='gru', choices=['gru', 'deeplob'])
    
    args = parser.parse_args()
    
    if args.config:
        import json
        with open(args.config, 'r') as f:
            config = json.load(f)
            for k, v in config.items():
                setattr(args, k, v)
    
    os.makedirs(args.save_dir, exist_ok=True)
    train(args)
