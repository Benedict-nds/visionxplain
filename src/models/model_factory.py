"""Model factory for creating models from configuration."""

from typing import Dict, Any, Optional
import torch.nn as nn

from .vit.vit import VisionTransformer, create_vit
from .cnn.resnet import ResNetBaseline
from .hybrid.cnn_vit import CNNViTHybrid


def create_model(
    model_config: Dict[str, Any],
    num_classes: Optional[int] = None,
) -> nn.Module:
    """
    Create a model from configuration dictionary.
    
    Args:
        model_config: Model configuration dictionary with keys:
            - architecture: Model type ('resnet50', 'vit_base', 'hybrid', etc.)
            - Other model-specific parameters
        num_classes: Number of output classes (overrides config if provided)
        
    Returns:
        PyTorch model
    """
    architecture = model_config.get('architecture', 'vit_base')
    num_classes = num_classes or model_config.get('num_classes', 22)
    
    # CNN Models
    if architecture.startswith('resnet'):
        return ResNetBaseline(
            num_classes=num_classes,
            architecture=architecture,
            pretrained=model_config.get('pretrained', True),
            freeze_backbone=model_config.get('freeze_backbone', False),
        )
    
    # Vision Transformer
    elif architecture.startswith('vit'):
        variant = 'base' if 'base' in architecture else 'large'
        
        return create_vit(
            img_size=model_config.get('img_size', 224),
            patch_size=model_config.get('patch_size', 16),
            num_classes=num_classes,
            variant=variant,
            pretrained=model_config.get('pretrained', False),
        )
    
    # Hybrid CNN-ViT
    elif architecture.startswith('hybrid'):
        return CNNViTHybrid(
            num_classes=num_classes,
            cnn_backbone=model_config.get('cnn_backbone', 'resnet50'),
            cnn_pretrained=model_config.get('cnn_pretrained', True),
            vit_embed_dim=model_config.get('vit_embed_dim', 768),
            vit_num_layers=model_config.get('vit_num_layers', 6),
            vit_num_heads=model_config.get('vit_num_heads', 12),
            vit_mlp_dim=model_config.get('vit_mlp_dim', 3072),
            vit_dropout=model_config.get('vit_dropout', 0.1),
            fusion_method=model_config.get('fusion_method', 'concat'),
            freeze_cnn=model_config.get('freeze_cnn', False),
        )
    
    else:
        raise ValueError(
            f"Unknown architecture: {architecture}. "
            f"Supported: resnet*, vit_base, vit_large, hybrid"
        )


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get information about a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with model information
    """
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    info = {
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': count_parameters(model),
        'model_size_mb': sum(p.numel() * 4 for p in model.parameters()) / (1024 ** 2),  # Assuming float32
    }
    
    # Add model-specific info
    if hasattr(model, 'num_classes'):
        info['num_classes'] = model.num_classes
    
    if hasattr(model, 'architecture'):
        info['architecture'] = model.architecture
    
    if hasattr(model, 'embed_dim'):
        info['embed_dim'] = model.embed_dim
        info['num_layers'] = model.num_layers
        info['num_heads'] = model.num_heads
    
    return info
