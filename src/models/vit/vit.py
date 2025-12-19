"""Vision Transformer (ViT) implementation for medical image classification."""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import math


class PatchEmbedding(nn.Module):
    """Convert image to patch embeddings."""
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
    ):
        """
        Initialize patch embedding layer.
        
        Args:
            img_size: Input image size (assumed square)
            patch_size: Size of each patch (assumed square)
            in_channels: Number of input channels
            embed_dim: Embedding dimension
        """
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Convolutional patch embedding
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Patch embeddings of shape (B, n_patches, embed_dim)
        """
        B, C, H, W = x.shape
        # (B, C, H, W) -> (B, embed_dim, H//patch_size, W//patch_size)
        x = self.proj(x)
        # Flatten: (B, embed_dim, H//patch_size, W//patch_size) -> (B, embed_dim, n_patches)
        x = x.flatten(2)
        # Transpose: (B, embed_dim, n_patches) -> (B, n_patches, embed_dim)
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        dropout: float = 0.1,
    ):
        """
        Initialize multi-head self-attention.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, n_patches, embed_dim)
            
        Returns:
            Tuple of (output, attention_weights)
            - output: (B, n_patches, embed_dim)
            - attention_weights: (B, num_heads, n_patches, n_patches)
        """
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn_weights = attn.clone()  # Save for visualization
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x, attn_weights


class TransformerBlock(nn.Module):
    """Transformer encoder block."""
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_dim: int = 3072,
        dropout: float = 0.1,
    ):
        """
        Initialize transformer block.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            mlp_dim: MLP hidden dimension
            dropout: Dropout probability
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, n_patches+1, embed_dim)
            
        Returns:
            Tuple of (output, attention_weights)
        """
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attn(x_norm)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        
        return x, attn_weights


class VisionTransformer(nn.Module):
    """
    Vision Transformer for image classification.
    
    Based on "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
    (Dosovitskiy et al., 2020)
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        mlp_dim: int = 3072,
        dropout: float = 0.1,
        pretrained: bool = False,
    ):
        """
        Initialize Vision Transformer.
        
        Args:
            img_size: Input image size (assumed square)
            patch_size: Size of each patch (assumed square)
            in_channels: Number of input channels
            num_classes: Number of output classes
            embed_dim: Embedding dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            mlp_dim: MLP hidden dimension
            dropout: Dropout probability
            pretrained: Whether to load pretrained weights (from timm if available)
        """
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        n_patches = self.patch_embed.n_patches
        
        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # Classification head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
        # Initialize weights
        self._init_weights()
        
        # Load pretrained weights if requested
        if pretrained:
            self._load_pretrained_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        # Class token
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Position embedding
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Apply weight initialization to all modules
        self.apply(self._init_weights_fn)
    
    def _init_weights_fn(self, m):
        """Weight initialization function."""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def _load_pretrained_weights(self):
        """Load pretrained weights from timm if available."""
        try:
            import timm
            model_name = f'vit_base_patch16_224' if self.embed_dim == 768 else f'vit_large_patch16_224'
            pretrained_model = timm.create_model(model_name, pretrained=True)
            
            # Load compatible weights
            state_dict = self.state_dict()
            pretrained_dict = pretrained_model.state_dict()
            
            # Filter out incompatible keys
            compatible_dict = {}
            for k, v in pretrained_dict.items():
                if k in state_dict and state_dict[k].shape == v.shape:
                    compatible_dict[k] = v
            
            state_dict.update(compatible_dict)
            self.load_state_dict(state_dict, strict=False)
            print(f"Loaded pretrained weights from timm ({len(compatible_dict)} layers)")
        except ImportError:
            print("timm not available, skipping pretrained weights")
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")
    
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            return_attention: Whether to return attention weights
            
        Returns:
            If return_attention=False: logits of shape (B, num_classes)
            If return_attention=True: tuple of (logits, attention_weights_list)
        """
        B = x.shape[0]
        
        # Patch embedding: (B, C, H, W) -> (B, n_patches, embed_dim)
        x = self.patch_embed(x)
        
        # Add class token: (B, n_patches, embed_dim) -> (B, n_patches+1, embed_dim)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add position embedding
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Store attention weights if requested
        attention_weights_list = []
        
        # Apply transformer blocks
        for block in self.blocks:
            x, attn_weights = block(x)
            if return_attention:
                attention_weights_list.append(attn_weights)
        
        # Classification
        x = self.norm(x)
        cls_token_final = x[:, 0]  # Extract class token
        logits = self.head(cls_token_final)
        
        if return_attention:
            return logits, attention_weights_list
        return logits
    
    def get_attention_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get attention maps for visualization.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Attention maps of shape (B, num_layers, num_heads, n_patches+1, n_patches+1)
        """
        _, attention_weights_list = self.forward(x, return_attention=True)
        # Stack: list of (B, num_heads, n_patches+1, n_patches+1) -> (B, num_layers, num_heads, n_patches+1, n_patches+1)
        attention_maps = torch.stack(attention_weights_list, dim=1)
        return attention_maps


def create_vit(
    img_size: int = 224,
    patch_size: int = 16,
    num_classes: int = 1000,
    variant: str = "base",
    pretrained: bool = False,
) -> VisionTransformer:
    """
    Factory function to create Vision Transformer models.
    
    Args:
        img_size: Input image size
        patch_size: Patch size
        num_classes: Number of classes
        variant: Model variant ('base' or 'large')
        pretrained: Whether to load pretrained weights
        
    Returns:
        VisionTransformer model
    """
    variants = {
        "base": {
            "embed_dim": 768,
            "num_layers": 12,
            "num_heads": 12,
            "mlp_dim": 3072,
        },
        "large": {
            "embed_dim": 1024,
            "num_layers": 24,
            "num_heads": 16,
            "mlp_dim": 4096,
        },
    }
    
    if variant not in variants:
        raise ValueError(f"Unknown variant: {variant}. Choose from {list(variants.keys())}")
    
    config = variants[variant]
    
    return VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        num_classes=num_classes,
        embed_dim=config["embed_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        mlp_dim=config["mlp_dim"],
        pretrained=pretrained,
    )

