"""Training script for Vision Transformer models."""

import argparse
import sys
import yaml
from pathlib import Path
import torch

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_model, get_model_info
from src.data import create_dataloaders
from src.training import Trainer
from src.training.utils import (
    create_optimizer,
    create_scheduler,
    create_criterion,
    set_seed,
)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Ensure numeric values are properly typed (handle scientific notation strings)
    def convert_numeric(obj):
        if isinstance(obj, dict):
            return {k: convert_numeric(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numeric(item) for item in obj]
        elif isinstance(obj, str):
            # Try to convert scientific notation strings to float
            try:
                if 'e' in obj.lower() or 'E' in obj:
                    return float(obj)
            except (ValueError, AttributeError):
                pass
        return obj
    
    config = convert_numeric(config)
    return config


def main():
    parser = argparse.ArgumentParser(description="Train Vision Transformer for skin disease classification")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration YAML file'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed (overrides config if provided)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for models (overrides config if provided)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set seed
    seed = args.seed or config.get('seed', 42)
    set_seed(seed)
    print(f"Random seed: {seed}")
    
    # Device - prefer MPS (Apple Silicon) > CUDA > CPU
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using device: MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print("Using device: CUDA")
    else:
        device = torch.device('cpu')
        print("Using device: CPU")
    
    # Dataset configuration
    dataset_config = config['dataset']
    data_dir = Path(dataset_config['data_dir']) / dataset_config['name']
    image_size = dataset_config['image_size']
    num_classes = dataset_config['num_classes']
    
    # Model configuration
    model_config = config['model']
    model_config['img_size'] = image_size
    model_config['num_classes'] = num_classes
    
    # Training configuration
    training_config = config['training']
    augmentation_config = config.get('augmentation', {})
    
    # Create data loaders
    print("\n" + "="*60)
    print("Creating data loaders...")
    print("="*60)
    
    # Check if val split exists
    has_val_split = (data_dir / "val").exists()
    
    # Adjust num_workers and pin_memory based on device
    if device.type == 'cpu':
        num_workers = 0  # 0 is often faster on CPU
        pin_memory = False
    elif device.type == 'mps':
        num_workers = 4  # MPS can benefit from multiple workers
        pin_memory = False  # MPS doesn't support pin_memory
    else:  # CUDA
        num_workers = 4
        pin_memory = True
    
    train_loader, val_loader, test_loader, class_to_idx = create_dataloaders(
        data_dir=str(data_dir),
        batch_size=training_config['batch_size'],
        image_size=image_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        use_albumentations=True,
        augmentation_config=augmentation_config.get('train', {}),
        use_weighted_sampling=False,  # Can be enabled for imbalanced datasets
        train_split="train",
        val_split="val" if has_val_split else "test",
        test_split="test" if has_val_split else None,
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    if test_loader:
        print(f"Test batches: {len(test_loader)}")
    print(f"Number of classes: {num_classes}")
    print(f"Class mapping: {class_to_idx}")
    
    # Create model
    print("\n" + "="*60)
    print("Creating model...")
    print("="*60)
    
    model = create_model(model_config, num_classes=num_classes)
    model_info = get_model_info(model)
    print(f"Model: {model_config['architecture']}")
    print(f"Total parameters: {model_info['total_parameters']:,}")
    print(f"Trainable parameters: {model_info['trainable_parameters']:,}")
    print(f"Model size: {model_info['model_size_mb']:.2f} MB")
    
    # Create optimizer
    optimizer = create_optimizer(
        model,
        optimizer_name=training_config['optimizer'],
        learning_rate=float(training_config['learning_rate']),
        weight_decay=float(training_config['weight_decay']),
    )
    
    # Create scheduler
    scheduler = create_scheduler(
        optimizer,
        scheduler_name=training_config['scheduler'],
        num_epochs=training_config['num_epochs'],
        warmup_epochs=training_config.get('warmup_epochs', 0),
    )
    
    # Create loss function
    # Optionally use class weights for imbalanced datasets
    criterion = create_criterion(
        criterion_name="cross_entropy",
        class_weights=None,  # Can compute from dataset if needed
    )
    
    # Output directory
    output_dir = args.output_dir or f"outputs/models/{config['experiment_name']}"
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        output_dir=output_dir,
        save_best=True,
        early_stopping=training_config.get('early_stopping'),
        log_interval=10,
    )
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    history = trainer.train(
        num_epochs=training_config['num_epochs'],
        resume_from=args.resume,
    )
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    print(f"Best model saved to: {output_dir}/checkpoint_best.pth")
    print(f"Latest checkpoint saved to: {output_dir}/checkpoint_latest.pth")


if __name__ == '__main__':
    main()

