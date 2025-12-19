"""Attention Rollout for Vision Transformers."""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, List, Tuple
import cv2


class AttentionRollout:
    """
    Attention Rollout for Vision Transformers.
    
    Computes how attention flows through transformer layers by recursively
    multiplying attention matrices and projecting CLS token attention to image patches.
    """
    
    def __init__(
        self,
        model: nn.Module,
        head_fusion: str = "mean",
        discard_ratio: float = 0.9,
    ):
        """
        Initialize Attention Rollout.
        
        Args:
            model: Vision Transformer model
            head_fusion: How to fuse attention heads ('mean', 'max', 'min')
            discard_ratio: Ratio of attention to discard (keep top 1-discard_ratio)
        """
        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        self.attention_weights = []
        self._register_hooks()
    
    def _register_hooks(self):
        """Register hooks to capture attention weights."""
        def attention_hook(module, input, output):
            # output is (x, attention_weights) from MultiHeadSelfAttention
            if isinstance(output, tuple) and len(output) == 2:
                _, attn_weights = output
                self.attention_weights.append(attn_weights.detach())
        
        # Register hooks on all attention layers
        for module in self.model.modules():
            if hasattr(module, '__class__') and 'MultiHeadSelfAttention' in str(module.__class__):
                module.register_forward_hook(attention_hook)
    
    def _fuse_heads(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Fuse attention heads.
        
        Args:
            attention: Attention tensor (B, num_heads, N, N)
            
        Returns:
            Fused attention (B, N, N)
        """
        if self.head_fusion == "mean":
            return attention.mean(dim=1)
        elif self.head_fusion == "max":
            return attention.max(dim=1)[0]
        elif self.head_fusion == "min":
            return attention.min(dim=1)[0]
        else:
            raise ValueError(f"Unknown head fusion: {self.head_fusion}")
    
    def _rollout_attention(
        self,
        attention_weights: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute attention rollout by recursively multiplying attention matrices.
        
        Args:
            attention_weights: List of attention matrices from each layer
            
        Returns:
            Rolled out attention matrix
        """
        # Start with identity matrix
        rollout = torch.eye(attention_weights[0].shape[-1]).to(attention_weights[0].device)
        
        for attn in attention_weights:
            # Fuse heads
            attn_fused = self._fuse_heads(attn)  # (B, N, N)
            
            # Take mean over batch
            attn_fused = attn_fused.mean(dim=0)  # (N, N)
            
            # Add residual connection (identity)
            attn_fused = attn_fused + torch.eye(attn_fused.shape[0]).to(attn_fused.device)
            
            # Normalize
            attn_fused = attn_fused / attn_fused.sum(dim=-1, keepdim=True)
            
            # Multiply with previous rollout
            rollout = torch.matmul(attn_fused, rollout)
        
        return rollout
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate attention rollout explanation.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W) or (C, H, W)
            target_class: Target class (not used, but kept for API consistency)
            
        Returns:
            Attention rollout heatmap as numpy array
        """
        self.attention_weights = []
        
        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        
        # Forward pass to collect attention weights
        self.model.eval()
        with torch.no_grad():
            _ = self.model(input_tensor, return_attention=True)
        
        if len(self.attention_weights) == 0:
            raise ValueError("No attention weights captured. Check model architecture.")
        
        # Compute rollout
        rollout = self._rollout_attention(self.attention_weights)
        
        # Extract CLS token attention (first row, excluding CLS token itself)
        cls_attention = rollout[0, 1:].cpu().numpy()  # (n_patches,)
        
        # Reshape to spatial dimensions
        # Assuming square patches: sqrt(n_patches) x sqrt(n_patches)
        n_patches = len(cls_attention)
        patch_size = int(np.sqrt(n_patches))
        
        if patch_size * patch_size != n_patches:
            # Non-square, try to infer from model
            img_size = self.model.img_size
            patch_size_model = self.model.patch_size
            patch_size = img_size // patch_size_model
            if patch_size * patch_size != n_patches:
                raise ValueError(f"Cannot reshape {n_patches} patches to square grid")
        
        heatmap = cls_attention.reshape(patch_size, patch_size)
        
        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-7)
        
        return heatmap
    
    def visualize(
        self,
        input_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Visualize attention rollout overlaid on image.
        
        Args:
            input_image: Original image (H, W, C) in range [0, 255]
            heatmap: Attention rollout heatmap (patch_size, patch_size)
            alpha: Transparency factor
            colormap: OpenCV colormap
            
        Returns:
            Visualization image
        """
        # Resize heatmap to image size
        input_h, input_w = input_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (input_w, input_h))
        
        # Normalize to [0, 255]
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        
        # Convert to RGB if needed
        if input_image.shape[-1] == 3:
            if input_image.dtype != np.uint8:
                input_image = (input_image * 255).astype(np.uint8)
            input_image = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
        
        # Overlay
        visualization = cv2.addWeighted(
            input_image, 1 - alpha, heatmap_colored, alpha, 0
        )
        
        return visualization



