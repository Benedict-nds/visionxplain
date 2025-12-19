"""Generate explanations for all trained models."""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def main():
    parser = argparse.ArgumentParser(
        description="Generate explanations for all trained models"
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=100,
        help='Number of samples per model'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        choices=['train', 'val', 'test'],
        help='Data split to use'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/explanations',
        help='Output directory'
    )
    
    args = parser.parse_args()
    
    # Model configurations
    models = {
        'cnn': {
            'checkpoint': 'outputs/models/cnn_resnet50/checkpoint_best.pth',
            'config': 'configs/cnn_config.yaml',
            'methods': ['gradcam++', 'lime', 'shap'],
        },
        'vit': {
            'checkpoint': 'outputs/models/vit/checkpoint_best.pth',
            'config': 'configs/vit_config.yaml',
            'methods': ['attention', 'lime', 'shap'],
        },
        'hybrid': {
            'checkpoint': 'outputs/models/hybrid/checkpoint_best.pth',
            'config': 'configs/hybrid_config.yaml',
            'methods': ['gradcam++', 'lime', 'shap'],
        },
    }
    
    print("="*60)
    print("Generating Explanations for All Models")
    print("="*60)
    print(f"Split: {args.split}")
    print(f"Samples per model: {args.num_samples}")
    print("="*60)
    
    for model_name, model_info in models.items():
        checkpoint_path = Path(model_info['checkpoint'])
        config_path = Path(model_info['config'])
        
        if not checkpoint_path.exists():
            print(f"\n⚠️  Skipping {model_name}: checkpoint not found at {checkpoint_path}")
            continue
        
        if not config_path.exists():
            print(f"\n⚠️  Skipping {model_name}: config not found at {config_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Generating explanations for {model_name.upper()}")
        print(f"{'='*60}")
        
        # Build command
        cmd = [
            sys.executable,
            str(project_root / 'scripts' / 'explainability' / 'generate_explanations.py'),
            '--model_type', model_name,
            '--checkpoint_path', str(checkpoint_path),
            '--config_path', str(config_path),
            '--split', args.split,
            '--num_samples', str(args.num_samples),
            '--output_dir', args.output_dir,
            '--methods'] + model_info['methods']
        
        import subprocess
        result = subprocess.run(cmd, cwd=project_root)
        
        if result.returncode == 0:
            print(f"✓ {model_name.upper()} explanations completed")
        else:
            print(f"✗ {model_name.upper()} explanations failed")
    
    print("\n" + "="*60)
    print("Explanation Generation Completed!")
    print("="*60)
    print(f"\nExplanations saved to: {args.output_dir}")
    print("\nNext step: Run evaluation (fidelity, consistency, clinical relevance)")


if __name__ == '__main__':
    main()



