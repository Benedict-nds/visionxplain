"""CNN-ViT Hybrid model combining CNN backbone with Vision Transformer encoder."""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional

from ..vit.vit import VisionTransformer, PatchEmbedding


class CNNViTHybrid(nn.Module):
    """
    Hybrid model combining CNN backbone with Vision Transformer.
    
    Architecture:
    1. CNN backbone extracts features
    2. Features are reshaped into patches
    3. ViT encoder processes patches
    4. Classification head outputs predictions
    """
    
    def __init__(
        self,
        num_classes: int = 22,
        cnn_backbone: str = "resnet50",
        cnn_pretrained: bool = True,
        vit_embed_dim: int = 768,
        vit_num_layers: int = 6,  # Smaller than pure ViT
        vit_num_heads: int = 12,
        vit_mlp_dim: int = 3072,
        vit_dropout: float = 0.1,
        fusion_method: str = "concat",  # 'concat', 'add', 'attention'
        freeze_cnn: bool = False,
    ):
        """
        Initialize CNN-ViT Hybrid model.
        
        Args:
            num_classes: Number of output classes
            cnn_backbone: CNN backbone architecture ('resnet50', 'resnet101')
            cnn_pretrained: Whether to use pretrained CNN weights
            vit_embed_dim: ViT embedding dimension
            vit_num_layers: Number of ViT transformer layers
            vit_num_heads: Number of attention heads
            vit_mlp_dim: MLP dimension in ViT
            vit_dropout: Dropout in ViT
            fusion_method: How to fuse CNN and ViT features
            freeze_cnn: Whether to freeze CNN backbone
        """
        super().__init__()
        
        # CNN Backbone
        if cnn_backbone == "resnet50":
            cnn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if cnn_pretrained else None)
            cnn_features = 2048
        elif cnn_backbone == "resnet101":
            cnn = models.resnet101(weights=models.ResNet101_Weights.DEFAULT if cnn_pretrained else None)
            cnn_features = 2048
        else:
            raise ValueError(f"Unsupported CNN backbone: {cnn_backbone}")
        
        # Remove classification head, keep up to layer4
        self.cnn_backbone = nn.Sequential(*list(cnn.children())[:-2])
        
        if freeze_cnn:
            for param in self.cnn_backbone.parameters():
                param.requires_grad = False
        
        # CNN feature dimensions (assuming 224x224 input -> 7x7 feature map)
        self.cnn_feat_h = 7
        self.cnn_feat_w = 7
        self.cnn_feat_dim = cnn_features
        
        # Project CNN features to ViT embedding dimension
        self.cnn_proj = nn.Conv2d(cnn_features, vit_embed_dim, kernel_size=1)
        
        # ViT Encoder (without patch embedding, using CNN features as input)
        self.vit_encoder = nn.ModuleList([
            nn.ModuleDict({
                'norm1': nn.LayerNorm(vit_embed_dim),
                'attn': nn.MultiheadAttention(vit_embed_dim, vit_num_heads, dropout=vit_dropout, batch_first=True),
                'norm2': nn.LayerNorm(vit_embed_dim),
                'mlp': nn.Sequential(
                    nn.Linear(vit_embed_dim, vit_mlp_dim),
                    nn.GELU(),
                    nn.Dropout(vit_dropout),
                    nn.Linear(vit_mlp_dim, vit_embed_dim),
                    nn.Dropout(vit_dropout),
                ),
            })
            for _ in range(vit_num_layers)
        ])
        
        # Positional encoding for CNN feature patches
        n_patches = self.cnn_feat_h * self.cnn_feat_w
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, vit_embed_dim))  # +1 for CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, vit_embed_dim))
        
        # Classification head
        self.norm = nn.LayerNorm(vit_embed_dim)
        self.head = nn.Linear(vit_embed_dim, num_classes)
        
        self.num_classes = num_classes
        self.fusion_method = fusion_method
        
        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Logits of shape (B, num_classes)
        """
        B = x.shape[0]
        
        # CNN feature extraction
        cnn_features = self.cnn_backbone(x)  # (B, cnn_feat_dim, H', W')
        
        # Project to ViT embedding dimension
        vit_features = self.cnn_proj(cnn_features)  # (B, vit_embed_dim, H', W')
        
        # Reshape to patches: (B, vit_embed_dim, H', W') -> (B, vit_embed_dim, H'*W')
        vit_features = vit_features.flatten(2).transpose(1, 2)  # (B, n_patches, vit_embed_dim)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, vit_features], dim=1)  # (B, n_patches+1, vit_embed_dim)
        
        # Add positional encoding
        x = x + self.pos_embed
        
        # Apply ViT encoder layers
        for layer in self.vit_encoder:
            # Self-attention
            residual = x
            x = layer['norm1'](x)
            attn_out, _ = layer['attn'](x, x, x)
            x = residual + attn_out
            
            # MLP
            residual = x
            x = layer['norm2'](x)
            x = residual + layer['mlp'](x)
        
        # Classification
        x = self.norm(x)
        cls_token_final = x[:, 0]  # Extract CLS token
        logits = self.head(cls_token_final)
        
        return logits
    
    def get_cnn_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get CNN features for Grad-CAM.
        
        Args:
            x: Input tensor
            
        Returns:
            CNN features
        """
        return self.cnn_backbone(x)
    
    def get_last_conv_layer(self):
        """
        Get the last convolutional layer for Grad-CAM.
        
        Returns:
            Last convolutional layer in CNN backbone
        """
        for module in reversed(list(self.cnn_backbone.modules())):
            if isinstance(module, nn.Conv2d):
                return module
        return None

