import os
import sys
import argparse
import json
import time
import shutil
from types import SimpleNamespace

# Import functions from other scripts
from train_deep_model import train
from utils.extract_features import extract_features
from train_stacking import main as train_xgb_main
from evaluate_ensemble import evaluate_ensemble

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def get_next_experiment_id(experiments_dir='experiments'):
    os.makedirs(experiments_dir, exist_ok=True)
    id_file = os.path.join(experiments_dir, '.experiment_id')
    if os.path.exists(id_file):
        with open(id_file, 'r') as f:
            try:
                current_id = int(f.read().strip())
            except ValueError:
                current_id = 1
    else:
        current_id = 1
    
    # Increment and save
    with open(id_file, 'w') as f:
        f.write(str(current_id + 1))
        
    return current_id

def setup_experiment_dir(base_dir='experiments'):
    exp_id = get_next_experiment_id(base_dir)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    exp_name = f"EXP-{exp_id:03d}_{timestamp}"
    exp_dir = os.path.join(base_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    print(f"Initialized Experiment: {exp_name}")
    print(f"Directory: {exp_dir}")
    return exp_dir

def run_pipeline(args):
    # Setup Experiment Directory
    EXP_DIR = setup_experiment_dir()
    
    # Load Configs
    deep_config = load_config('config/deeplob.json')
    xgb_config = load_config('config/xgboost.json')
    
    # Save configs to experiment dir for reproducibility
    os.makedirs(os.path.join(EXP_DIR, 'config'), exist_ok=True)
    with open(os.path.join(EXP_DIR, 'config', 'deeplob.json'), 'w') as f:
        json.dump(deep_config, f, indent=4)
    with open(os.path.join(EXP_DIR, 'config', 'xgboost.json'), 'w') as f:
        json.dump(xgb_config, f, indent=4)

    # Configuration
    DATA_DIR = args.data_dir
    SEEDS = [42, 43, 44]
    
    # Determine Paths based on execution mode
    # 1. DeepLOB Checkpoints
    if not args.skip_deep_train:
        DEEP_CHECKPOINT_DIR = os.path.join(EXP_DIR, 'checkpoints', 'DeepLOB')
        DEEP_MODEL_PATH = os.path.join(DEEP_CHECKPOINT_DIR, 'best_model.pth')
    else:
        if args.deep_model_path:
            DEEP_MODEL_PATH = args.deep_model_path
        else:
            # Use existing config path if skipping training
            DEEP_CHECKPOINT_DIR = deep_config.get('save_dir', 'checkpoints/DeepLOB_Attn_Dropout')
            DEEP_MODEL_PATH = os.path.join(DEEP_CHECKPOINT_DIR, 'best_model.pth')

    # 2. Deep Features
    if not args.skip_extract:
        # If extracting, save to experiment dir to avoid overwriting global data
        DEEP_FEATURES_DIR = os.path.join(EXP_DIR, 'deep_features')
    else:
        # Use existing config path if skipping extraction
        DEEP_FEATURES_DIR = xgb_config.get('deep_features_dir', 'data/deep_features')

    # 3. XGBoost Checkpoints
    # Always save new XGB models to experiment dir
    XGB_CHECKPOINT_DIR = os.path.join(EXP_DIR, 'checkpoints', 'XGB_Stacking')

    print(f"DeepLOB Model Path: {DEEP_MODEL_PATH}")
    print(f"Deep Features Dir: {DEEP_FEATURES_DIR}")
    print(f"XGBoost Checkpoint Dir: {XGB_CHECKPOINT_DIR}")

    # Step 1: Train DeepLOB
    if not args.skip_deep_train:
        print("="*80)
        print("STEP 1: Training DeepLOB Model")
        print("="*80)
        
        # Merge config with defaults/overrides
        deep_args = SimpleNamespace(**deep_config)
        deep_args.save_dir = DEEP_CHECKPOINT_DIR # Override save dir
        
        if args.data_dir != 'data':
             deep_args.data_dir = args.data_dir
             
        # Ensure directory exists
        os.makedirs(deep_args.save_dir, exist_ok=True)
        train(deep_args)
    else:
        print("Skipping Step 1: DeepLOB Training")
    
    # Step 2: Extract Deep Features
    if not args.skip_extract:
        print("\n" + "="*80)
        print("STEP 2: Extracting Deep Features")
        print("="*80)
        
        # Ensure directory exists
        os.makedirs(DEEP_FEATURES_DIR, exist_ok=True)
        
        extract_args = SimpleNamespace(
            data_dir=DATA_DIR,
            output_dir=DEEP_FEATURES_DIR,
            model_path=DEEP_MODEL_PATH,
            hidden_dim=deep_config.get('hidden_dim', 64),
            num_layers=deep_config.get('num_layers', 1)
        )
        extract_features(extract_args)
    else:
        print("Skipping Step 2: Feature Extraction")
    
    # Step 3: Train XGBoost Stacking
    if not args.skip_xgb:
        print("\n" + "="*80)
        print("STEP 3: Training XGBoost Stacking Models")
        print("="*80)
        
        for seed in SEEDS:
            print(f"\nTraining XGBoost with seed {seed}...")
            
            # Create namespace from config
            xgb_args = SimpleNamespace(**xgb_config)
            xgb_args.seed = seed
            xgb_args.save_dir = XGB_CHECKPOINT_DIR # Override save dir
            xgb_args.deep_features_dir = DEEP_FEATURES_DIR # Override features dir
            
            # Explicitly set model name to include seed
            xgb_args.model_name = f'xgb_h{xgb_args.horizon}_seed{seed}.json'
            
            if args.data_dir != 'data':
                xgb_args.data_dir = args.data_dir

            train_xgb_main(xgb_args)
    else:
        print("Skipping Step 3: XGBoost Training")
        
    # Step 4: Evaluate Ensemble
    if not args.skip_eval:
        print("\n" + "="*80)
        print("STEP 4: Evaluating Ensemble")
        print("="*80)
        
        eval_args = SimpleNamespace(
            data_dir=DATA_DIR,
            deep_features_dir=DEEP_FEATURES_DIR,
            model_dir=XGB_CHECKPOINT_DIR,
            seeds=SEEDS
        )
        evaluate_ensemble(eval_args)
    else:
        print("Skipping Step 4: Evaluation")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full BDMI Quant training pipeline.")
    parser.add_argument('--data_dir', type=str, default='data', help='Path to data directory')
    parser.add_argument('--deep_model_path', type=str, help='Path to pre-trained DeepLOB model (used when skipping training)')
    parser.add_argument('--skip_deep_train', action='store_true', help='Skip DeepLOB training')
    parser.add_argument('--skip_extract', action='store_true', help='Skip feature extraction')
    parser.add_argument('--skip_xgb', action='store_true', help='Skip XGBoost training')
    parser.add_argument('--skip_eval', action='store_true', help='Skip evaluation')
    
    args = parser.parse_args()
    run_pipeline(args)
