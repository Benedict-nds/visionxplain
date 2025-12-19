"""Generate confusion matrices for all trained models."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import yaml
from sklearn.metrics import confusion_matrix
import json

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_model
from src.data import create_dataloaders

def load_class_names(data_dir):
    """Load class names from dataset."""
    train_dir = Path(data_dir) / "train"
    if train_dir.exists():
        class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        return class_names
    return None

def generate_confusion_matrix(model, test_loader, device, class_names, output_path):
    """Generate and save confusion matrix for a model."""
    model.eval()
    all_preds = []
    all_labels = []
    
    print(f"Running inference on {len(test_loader.dataset)} test samples...")
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Handle division by zero
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=class_names if class_names else range(len(cm)),
                yticklabels=class_names if class_names else range(len(cm)),
                cbar_kws={'label': 'Count'})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45, labelsize=8)
    axes[0].tick_params(axis='y', labelsize=8)
    
    # Normalized percentages
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=axes[1],
                xticklabels=class_names if class_names else range(len(cm)),
                yticklabels=class_names if class_names else range(len(cm)),
                cbar_kws={'label': 'Proportion'})
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45, labelsize=8)
    axes[1].tick_params(axis='y', labelsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save confusion matrix as JSON
    json_path = output_path.with_suffix('.json')
    with open(json_path, 'w') as f:
        json.dump({
            'confusion_matrix': cm.tolist(),
            'confusion_matrix_normalized': cm_normalized.tolist(),
            'class_names': class_names if class_names else [f'Class_{i}' for i in range(len(cm))]
        }, f, indent=2)
    
    print(f"Saved confusion matrix to {output_path}")
    print(f"Saved confusion matrix data to {json_path}")
    
    return cm, cm_normalized

def main():
    """Generate confusion matrices for all models."""
    models_info = {
        'CNN': {
            'checkpoint': 'outputs/models/cnn_resnet50/checkpoint_best.pth',
            'config': 'configs/cnn_config.yaml',
        },
        'ViT': {
            'checkpoint': 'outputs/models/vit/checkpoint_best.pth',
            'config': 'configs/vit_config.yaml',
        },
        'Hybrid': {
            'checkpoint': 'outputs/models/hybrid/checkpoint_best.pth',
            'config': 'configs/hybrid_config.yaml',
        },
    }
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    output_dir = project_root / 'outputs/plots'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    for model_name, info in models_info.items():
        print(f"{'='*60}")
        print(f"Generating confusion matrix for {model_name}")
        print(f"{'='*60}")
        
        try:
            # Load config
            config_path = project_root / info['config']
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Load model
            model_config = config['model'].copy()
            model_config['img_size'] = config['dataset']['image_size']
            num_classes = config['dataset']['num_classes']
            
            model = create_model(model_config, num_classes=num_classes)
            checkpoint = torch.load(project_root / info['checkpoint'], map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            model.eval()
            
            # Create test dataloader
            data_dir = project_root / config['dataset']['data_dir'] / config['dataset']['name']
            _, _, test_loader, _ = create_dataloaders(
                data_dir=str(data_dir),
                batch_size=32,
                image_size=config['dataset']['image_size'],
                num_workers=0,
                train_split='train',
                val_split='val',
                test_split='test',
            )
            
            # Get class names
            class_names = load_class_names(data_dir)
            
            # Generate confusion matrix
            output_path = output_dir / f'confusion_matrix_{model_name.lower()}.png'
            cm, cm_norm = generate_confusion_matrix(
                model, test_loader, device, class_names, output_path
            )
            
            # Calculate per-class metrics
            per_class_metrics = []
            for i in range(len(cm)):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                tn = cm.sum() - tp - fp - fn
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                per_class_metrics.append({
                    'class': class_names[i] if class_names else f'Class_{i}',
                    'precision': float(precision),
                    'recall': float(recall),
                    'f1': float(f1),
                    'support': int(cm[i, :].sum())
                })
            
            results[model_name] = {
                'confusion_matrix': cm.tolist(),
                'per_class_metrics': per_class_metrics
            }
            
            print(f"Completed {model_name}\n")
            
        except Exception as e:
            print(f"ERROR generating confusion matrix for {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save summary
    summary_path = project_root / 'outputs/reports/confusion_matrix_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("Confusion matrices generated successfully!")
    print(f"Summary saved to: {summary_path}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()

