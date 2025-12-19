"""Preprocess skin disease dataset and save to data/processed/."""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import random

from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split


def resize_image(
    image_path: Path,
    output_path: Path,
    target_size: Tuple[int, int] = (224, 224),
    maintain_aspect_ratio: bool = True,
    quality: int = 95,
) -> bool:
    """
    Resize and save an image.
    
    Args:
        image_path: Path to input image
        output_path: Path to save processed image
        target_size: Target (width, height)
        maintain_aspect_ratio: If True, pad to maintain aspect ratio
        quality: JPEG quality (1-100)
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Open image
        img = Image.open(image_path).convert('RGB')
        
        if maintain_aspect_ratio:
            # Resize while maintaining aspect ratio with padding
            img.thumbnail(target_size, Image.Resampling.LANCZOS)
            
            # Create new image with target size and paste resized image
            new_img = Image.new('RGB', target_size, color=(0, 0, 0))
            x_offset = (target_size[0] - img.size[0]) // 2
            y_offset = (target_size[1] - img.size[1]) // 2
            new_img.paste(img, (x_offset, y_offset))
            img = new_img
        else:
            # Direct resize (may distort aspect ratio)
            img = img.resize(target_size, Image.Resampling.LANCZOS)
        
        # Save image
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as JPEG for consistency and smaller file size
        if output_path.suffix.lower() in ['.jpg', '.jpeg']:
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
        else:
            img.save(output_path, quality=quality, optimize=True)
        
        return True
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False


def get_image_paths(data_dir: Path, split: str) -> Dict[str, List[Path]]:
    """
    Get all image paths organized by class.
    
    Args:
        data_dir: Root data directory
        split: 'train' or 'test'
        
    Returns:
        Dictionary mapping class names to lists of image paths
    """
    split_dir = data_dir / split
    if not split_dir.exists():
        return {}
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    class_images = {}
    
    # Get all class directories
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        
        class_name = class_dir.name
        images = []
        
        # Get all images in this class
        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() in image_extensions:
                images.append(img_path)
        
        if len(images) > 0:
            class_images[class_name] = images
    
    return class_images


def create_train_val_test_split(
    class_images: Dict[str, List[Path]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]], Dict[str, List[Path]]]:
    """
    Create train/val/test splits from a single dataset.
    
    Args:
        class_images: Dictionary mapping class names to image paths
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_images, val_images, test_images) dictionaries
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    
    random.seed(seed)
    np.random.seed(seed)
    
    train_images = {}
    val_images = {}
    test_images = {}
    
    for class_name, images in class_images.items():
        # Shuffle images
        shuffled = images.copy()
        random.shuffle(shuffled)
        
        # Calculate split indices
        n = len(shuffled)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train_images[class_name] = shuffled[:train_end]
        val_images[class_name] = shuffled[train_end:val_end]
        test_images[class_name] = shuffled[val_end:]
    
    return train_images, val_images, test_images


def process_split(
    images_dict: Dict[str, List[Path]],
    output_dir: Path,
    split_name: str,
    target_size: Tuple[int, int],
    maintain_aspect_ratio: bool = True,
) -> Dict[str, int]:
    """
    Process all images in a split and save to output directory.
    
    Args:
        images_dict: Dictionary mapping class names to image paths
        output_dir: Root output directory
        split_name: Name of the split ('train', 'val', 'test')
        target_size: Target image size
        maintain_aspect_ratio: Whether to maintain aspect ratio
        
    Returns:
        Dictionary with processing statistics
    """
    stats = {
        'total_images': 0,
        'successful': 0,
        'failed': 0,
        'classes': len(images_dict),
    }
    
    split_output_dir = output_dir / split_name
    
    for class_name, image_paths in tqdm(
        images_dict.items(),
        desc=f"Processing {split_name}",
        unit="class"
    ):
        class_output_dir = split_output_dir / class_name
        class_output_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path in tqdm(image_paths, desc=f"  {class_name}", leave=False):
            stats['total_images'] += 1
            
            # Create output path with same filename
            output_path = class_output_dir / img_path.name
            
            # Skip if already processed
            if output_path.exists():
                stats['successful'] += 1
                continue
            
            # Process image
            if resize_image(
                img_path,
                output_path,
                target_size=target_size,
                maintain_aspect_ratio=maintain_aspect_ratio,
            ):
                stats['successful'] += 1
            else:
                stats['failed'] += 1
    
    return stats


def save_split_info(
    output_dir: Path,
    train_images: Dict[str, List[Path]],
    val_images: Dict[str, List[Path]],
    test_images: Dict[str, List[Path]],
    seed: int,
) -> None:
    """Save split information to JSON file."""
    splits_info = {
        'seed': seed,
        'train': {cls: len(imgs) for cls, imgs in train_images.items()},
        'val': {cls: len(imgs) for cls, imgs in val_images.items()},
        'test': {cls: len(imgs) for cls, imgs in test_images.items()},
        'total_classes': len(train_images),
    }
    
    # Calculate totals
    splits_info['train_total'] = sum(splits_info['train'].values())
    splits_info['val_total'] = sum(splits_info['val'].values())
    splits_info['test_total'] = sum(splits_info['test'].values())
    splits_info['total_images'] = (
        splits_info['train_total'] +
        splits_info['val_total'] +
        splits_info['test_total']
    )
    
    # Save to JSON
    info_path = output_dir / 'splits_info.json'
    with open(info_path, 'w') as f:
        json.dump(splits_info, f, indent=2)
    
    print(f"\nSplit information saved to {info_path}")
    print(f"Total images: {splits_info['total_images']}")
    print(f"  Train: {splits_info['train_total']}")
    print(f"  Val: {splits_info['val_total']}")
    print(f"  Test: {splits_info['test_total']}")
    print(f"  Classes: {splits_info['total_classes']}")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess skin disease dataset and save to data/processed/"
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data/raw',
        help='Root directory containing raw data (default: data/raw)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/processed',
        help='Output directory for processed data (default: data/processed)'
    )
    parser.add_argument(
        '--dataset_name',
        type=str,
        default='SkinDisease',
        help='Dataset name/folder (default: SkinDisease)'
    )
    parser.add_argument(
        '--image_size',
        type=int,
        default=224,
        help='Target image size (default: 224)'
    )
    parser.add_argument(
        '--maintain_aspect_ratio',
        action='store_true',
        help='Maintain aspect ratio with padding (default: False)'
    )
    parser.add_argument(
        '--create_splits',
        action='store_true',
        help='Create train/val/test splits from train folder (if only train/test exists)'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.7,
        help='Training split ratio (default: 0.7)'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='Validation split ratio (default: 0.15)'
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help='Test split ratio (default: 0.15)'
    )
    parser.add_argument(
        '--split_seed',
        type=int,
        default=42,
        help='Random seed for splitting (default: 42)'
    )
    parser.add_argument(
        '--skip_existing',
        action='store_true',
        help='Skip images that already exist in output directory'
    )
    
    args = parser.parse_args()
    
    # Setup paths
    data_dir = Path(args.data_dir) / args.dataset_name
    output_dir = Path(args.output_dir) / args.dataset_name
    
    print(f"Input directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"Maintain aspect ratio: {args.maintain_aspect_ratio}")
    print()
    
    if not data_dir.exists():
        raise ValueError(f"Input directory does not exist: {data_dir}")
    
    # Check if train/test folders exist
    has_train = (data_dir / 'train').exists()
    has_test = (data_dir / 'test').exists()
    
    if not has_train and not has_test:
        raise ValueError(f"No 'train' or 'test' folders found in {data_dir}")
    
    target_size = (args.image_size, args.image_size)
    
    # Process existing splits
    if has_train:
        print("Processing train split...")
        train_images = get_image_paths(data_dir, 'train')
        if train_images:
            train_stats = process_split(
                train_images,
                output_dir,
                'train',
                target_size,
                args.maintain_aspect_ratio,
            )
            print(f"Train: {train_stats['successful']}/{train_stats['total_images']} images processed")
    
    if has_test:
        print("\nProcessing test split...")
        test_images = get_image_paths(data_dir, 'test')
        if test_images:
            test_stats = process_split(
                test_images,
                output_dir,
                'test',
                target_size,
                args.maintain_aspect_ratio,
            )
            print(f"Test: {test_stats['successful']}/{test_stats['total_images']} images processed")
    
    # Create train/val/test splits if requested
    if args.create_splits and has_train:
        print("\nCreating train/val/test splits from train folder...")
        train_images = get_image_paths(data_dir, 'train')
        
        if train_images:
            train_split, val_split, test_split = create_train_val_test_split(
                train_images,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                seed=args.split_seed,
            )
            
            # Process val split
            print("\nProcessing val split...")
            val_stats = process_split(
                val_split,
                output_dir,
                'val',
                target_size,
                args.maintain_aspect_ratio,
            )
            print(f"Val: {val_stats['successful']}/{val_stats['total_images']} images processed")
            
            # Save split information
            save_split_info(
                output_dir,
                train_split,
                val_split,
                test_split,
                args.split_seed,
            )
    
    print(f"\n✓ Preprocessing complete! Processed images saved to {output_dir}")


if __name__ == '__main__':
    main()

