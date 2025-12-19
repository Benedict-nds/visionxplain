"""Generate explanations for trained models."""

import argparse
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import yaml
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_model
from src.data import SkinDiseaseDataset, get_val_transforms
from src.explainability import (
    GradCAMPlusPlus,
    AttentionRollout,
    LIMEExplainer,
    SHAPExplainer,
)


def load_model(checkpoint_path: str, config_path: str, device: torch.device):
    """Load trained model from checkpoint."""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create model
    model_config = config['model']
    model_config['img_size'] = config['dataset']['image_size']
    model_config['num_classes'] = config['dataset']['num_classes']
    
    model = create_model(model_config, num_classes=config['dataset']['num_classes'])
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, config


def preprocess_image(image_path: str, image_size: int = 224) -> torch.Tensor:
    """Preprocess image for model."""
    transform = get_val_transforms(image_size)
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image)
    
    return image_tensor.unsqueeze(0)  # Add batch dimension


def generate_gradcam_plus_plus(
    model: nn.Module,
    image_tensor: torch.Tensor,
    image_path: str,
    device: torch.device,
    target_class: int = None,
) -> np.ndarray:
    """Generate Grad-CAM++ explanation."""
    explainer = GradCAMPlusPlus(model, use_cuda=(device.type != 'cpu'))
    
    if target_class is None:
        with torch.no_grad():
            output = model(image_tensor.to(device))
            target_class = output.argmax(dim=1).item()
    
    heatmap = explainer.generate(image_tensor, target_class=target_class)
    
    return heatmap


def generate_attention_rollout(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    target_class: int = None,
) -> np.ndarray:
    """Generate Attention Rollout explanation."""
    explainer = AttentionRollout(model)
    
    heatmap = explainer.generate(image_tensor.to(device), target_class=target_class)
    
    return heatmap


def generate_lime(
    model: nn.Module,
    image_path: str,
    device: torch.device,
    target_class: int = None,
) -> tuple:
    """Generate LIME explanation."""
    # Load image as numpy array
    image = np.array(Image.open(image_path).convert('RGB'))
    
    def preprocess_fn(img):
        transform = get_val_transforms(224)
        img_pil = Image.fromarray(img.astype(np.uint8))
        return transform(img_pil).unsqueeze(0)
    
    explainer = LIMEExplainer(
        model,
        preprocess_fn=preprocess_fn,
        num_samples=1000,
        num_features=10,
        num_segments=50,
    )
    
    importance, segments = explainer.explain(image, target_class=target_class)
    
    return importance, segments


def generate_shap(
    model: nn.Module,
    image_path: str,
    device: torch.device,
    target_class: int = None,
    background_images: list = None,
) -> tuple:
    """Generate SHAP explanation."""
    # Load image as numpy array
    image = np.array(Image.open(image_path).convert('RGB'))
    
    def preprocess_fn(img):
        transform = get_val_transforms(224)
        img_pil = Image.fromarray(img.astype(np.uint8))
        return transform(img_pil).unsqueeze(0)
    
    explainer = SHAPExplainer(
        model,
        preprocess_fn=preprocess_fn,
        background_samples=50,
        num_samples=100,
        num_segments=50,
    )
    
    shap_values, segments = explainer.explain(
        image,
        target_class=target_class,
        background_images=background_images,
    )
    
    return shap_values, segments


def main():
    parser = argparse.ArgumentParser(
        description="Generate explanations for trained models"
    )
    parser.add_argument(
        '--model_type',
        type=str,
        choices=['cnn', 'vit', 'hybrid'],
        required=True,
        help='Model type'
    )
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config_path',
        type=str,
        required=True,
        help='Path to model config'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data/processed/SkinDisease',
        help='Data directory'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        choices=['train', 'val', 'test'],
        help='Data split to use'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=100,
        help='Number of samples to generate explanations for'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/explanations',
        help='Output directory for explanations'
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=['gradcam++', 'attention', 'lime', 'shap', 'all'],
        default=['all'],
        help='Explanation methods to generate'
    )
    
    args = parser.parse_args()
    
    # Device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint_path}...")
    model, config = load_model(args.checkpoint_path, args.config_path, device)
    print("✓ Model loaded")
    
    # Determine methods to use
    if 'all' in args.methods:
        if args.model_type in ['cnn', 'hybrid']:
            methods = ['gradcam++', 'lime', 'shap']
        else:  # vit
            methods = ['attention', 'lime', 'shap']
    else:
        methods = args.methods
    
    # Create dataset
    dataset = SkinDiseaseDataset(
        data_dir=args.data_dir,
        split=args.split,
        transform=None,  # We'll preprocess manually
    )
    
    # Limit samples
    num_samples = min(args.num_samples, len(dataset))
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    # Output directory
    output_dir = Path(args.output_dir) / args.model_type / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating explanations for {num_samples} samples...")
    print(f"Methods: {', '.join(methods)}")
    print(f"Output directory: {output_dir}")
    
    # Generate explanations
    for idx in tqdm(indices, desc="Generating explanations"):
        image, label, image_path = dataset[idx]
        
        # Preprocess image
        image_tensor = preprocess_image(image_path, config['dataset']['image_size'])
        
        # Get prediction
        with torch.no_grad():
            output = model(image_tensor.to(device))
            probs = torch.softmax(output, dim=1)
            pred_class = output.argmax(dim=1).item()
            confidence = probs[0, pred_class].item()
        
        # Generate explanations
        explanations = {}
        
        # Grad-CAM++
        if 'gradcam++' in methods and args.model_type in ['cnn', 'hybrid']:
            try:
                heatmap = generate_gradcam_plus_plus(
                    model, image_tensor, image_path, device, target_class=pred_class
                )
                explanations['gradcam++'] = heatmap
            except Exception as e:
                print(f"Error generating Grad-CAM++: {e}")
        
        # Attention Rollout
        if 'attention' in methods and args.model_type == 'vit':
            try:
                heatmap = generate_attention_rollout(
                    model, image_tensor, device, target_class=pred_class
                )
                explanations['attention'] = heatmap
            except Exception as e:
                print(f"Error generating Attention Rollout: {e}")
        
        # LIME
        if 'lime' in methods:
            try:
                importance, segments = generate_lime(
                    model, image_path, device, target_class=pred_class
                )
                explanations['lime'] = (importance, segments)
            except Exception as e:
                print(f"Error generating LIME: {e}")
        
        # SHAP
        if 'shap' in methods:
            try:
                shap_values, segments = generate_shap(
                    model, image_path, device, target_class=pred_class
                )
                explanations['shap'] = (shap_values, segments)
            except Exception as e:
                print(f"Error generating SHAP: {e}")
        
        # Save explanations
        sample_name = Path(image_path).stem
        save_path = output_dir / sample_name
        save_path.mkdir(exist_ok=True)
        
        # Save metadata
        metadata = {
            'image_path': str(image_path),
            'true_label': int(label),
            'predicted_label': int(pred_class),
            'confidence': float(confidence),
            'methods': list(explanations.keys()),
        }
        
        import json
        with open(save_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save explanations
        for method, explanation in explanations.items():
            if method in ['gradcam++', 'attention']:
                # Heatmap
                np.save(save_path / f'{method}_heatmap.npy', explanation)
            elif method in ['lime', 'shap']:
                # Importance scores and segments
                importance, segments = explanation
                np.save(save_path / f'{method}_importance.npy', importance)
                np.save(save_path / f'{method}_segments.npy', segments)
    
    print(f"\n✓ Explanations saved to {output_dir}")


if __name__ == '__main__':
    main()



