"""Full pipeline: Train all models and generate explanations."""

import argparse
import sys
import subprocess
from pathlib import Path
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def run_training(config_path: str, seed: int = 42):
    """Train a model using the training script."""
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "training" / "train_model.py"),
        "--config", str(config_path),
        "--seed", str(seed),
    ]
    
    print(f"\n{'='*60}")
    print(f"Training with config: {config_path}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, cwd=project_root)
    
    if result.returncode != 0:
        print(f"ERROR: Training failed for {config_path}")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Run full pipeline: train all models and generate explanations"
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--skip_training',
        action='store_true',
        help='Skip training (assume models are already trained)'
    )
    parser.add_argument(
        '--models',
        nargs='+',
        choices=['cnn', 'vit', 'hybrid', 'all'],
        default=['all'],
        help='Which models to train (default: all)'
    )
    
    args = parser.parse_args()
    
    configs_dir = project_root / "configs"
    
    # Determine which models to train
    if 'all' in args.models:
        models_to_train = ['cnn', 'vit', 'hybrid']
    else:
        models_to_train = args.models
    
    # Model config mapping
    model_configs = {
        'cnn': configs_dir / 'cnn_config.yaml',
        'vit': configs_dir / 'vit_config.yaml',
        'hybrid': configs_dir / 'hybrid_config.yaml',
    }
    
    print("="*60)
    print("VisionXplain: Full Pipeline")
    print("="*60)
    print(f"Seed: {args.seed}")
    print(f"Models to train: {models_to_train}")
    print("="*60)
    
    # Step 1: Train models
    if not args.skip_training:
        print("\n" + "="*60)
        print("STEP 1: Training Models")
        print("="*60)
        
        trained_models = []
        
        for model_name in models_to_train:
            config_path = model_configs[model_name]
            
            if not config_path.exists():
                print(f"WARNING: Config not found: {config_path}")
                continue
            
            success = run_training(config_path, args.seed)
            
            if success:
                trained_models.append(model_name)
                print(f"✓ {model_name.upper()} training completed")
            else:
                print(f"✗ {model_name.upper()} training failed")
        
        print(f"\n✓ Training completed for: {', '.join(trained_models)}")
    else:
        print("\nSkipping training (models assumed to be trained)")
        trained_models = models_to_train
    
    # Step 2: Generate explanations (to be implemented)
    print("\n" + "="*60)
    print("STEP 2: Generating Explanations")
    print("="*60)
    print("Explanation generation will be implemented next...")
    
    print("\n" + "="*60)
    print("Pipeline completed!")
    print("="*60)
    print("\nNext steps:")
    print("1. Generate explanations for all models")
    print("2. Evaluate explanations (fidelity, consistency, clinical relevance)")
    print("3. Comparative analysis")


if __name__ == '__main__':
    main()



