import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from models.deeplob import DeepLOB

class RawLOBDataset(Dataset):
    """
    Dataset for feature extraction.
    Returns (window, file_idx, row_idx)
    """
    def __init__(self, file_path, window_size=100):
        self.window_size = window_size
        self.df = pd.read_csv(file_path)
        
        # Preprocess same as LOBDataset
        # 1. Log Amount
        self.df['amount_delta'] = np.log1p(self.df['amount_delta'])
        # 2. Spread
        self.df['spread'] = self.df['n_ask1'] - self.df['n_bid1']
        # 3. Imbalance
        self.df['imbalance'] = (self.df['n_bsize1'] - self.df['n_asize1']) / (self.df['n_bsize1'] + self.df['n_asize1'] + 1e-8)
        self.df = self.df.fillna(0)
        
        feature_cols = ['n_close', 'n_midprice', 'amount_delta']
        for i in range(1, 6):
            feature_cols.extend([f'n_bid{i}', f'n_bsize{i}', f'n_ask{i}', f'n_asize{i}'])
        feature_cols.extend(['spread', 'imbalance'])
        
        self.data = self.df[feature_cols].values.astype(np.float32)
        
    def __len__(self):
        # We can extract features starting from index 99
        return max(0, len(self.data) - self.window_size + 1)
        
    def __getitem__(self, idx):
        # idx 0 -> window [0:100] -> feature for row 99
        x = self.data[idx : idx + self.window_size]
        return torch.from_numpy(x)

def extract_features(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Model
    print(f"Loading model from {args.model_path}...")
    # Note: We need to ensure the model definition matches the checkpoint
    # The checkpoint has Attention and Dropout
    # Use hidden_dim and num_layers from args if available, else default
    hidden_dim = getattr(args, 'hidden_dim', 64)
    num_layers = getattr(args, 'num_layers', 1)
    
    model = DeepLOB(input_dim=25, hidden_dim=hidden_dim, num_layers=num_layers, use_attention=True, dropout=0.1)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Hook to capture attention output
    # The attention output is the input to the heads
    # In DeepLOB.forward:
    # ...
    # if self.use_attention:
    #     feature_vector = self.attention(out)
    # ...
    # We can modify DeepLOB to return feature_vector, or use a hook.
    # Since we have the code, let's just use a hook on the attention layer?
    # Or better, since I can't easily modify the loaded class instance method without reloading,
    # I will define a wrapper or just modify the forward pass in a subclass if needed.
    # Actually, I can just register a forward hook on `attention`.
    
    features = {}
    def get_activation(name):
        def hook(model, input, output):
            features[name] = output.detach()
        return hook
        
    model.attention.register_forward_hook(get_activation('attention_out'))
    
    # 2. Process Files
    files = glob.glob(os.path.join(args.data_dir, 'snapshot_sym*_date*_*.csv'))
    print(f"Found {len(files)} files.")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    for fp in tqdm(files):
        fname = os.path.basename(fp)
        save_path = os.path.join(args.output_dir, fname.replace('.csv', '.npy'))
        
        if os.path.exists(save_path):
            continue
            
        ds = RawLOBDataset(fp)
        if len(ds) == 0:
            continue
            
        loader = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=4)
        
        file_feats = []
        
        with torch.no_grad():
            for x in loader:
                x = x.to(device)
                _ = model(x) # Forward pass triggers hook
                feat = features['attention_out'].cpu().numpy() # (Batch, 64)
                file_feats.append(feat)
                
        if len(file_feats) > 0:
            all_feats = np.concatenate(file_feats, axis=0)
            np.save(save_path, all_feats)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--output_dir', type=str, default='data/deep_features')
    parser.add_argument('--model_path', type=str, required=True)
    args = parser.parse_args()
    
    extract_features(args)
