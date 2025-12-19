"""Grad-CAM++ implementation for CNN and Hybrid models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
import cv2


class GradCAMPlusPlus:
    """
    Grad-CAM++ implementation for CNN and Hybrid models.
    
    Improved version of Grad-CAM that better handles multiple object instances
    and provides more accurate localization.
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        use_cuda: bool = True,
    ):
        """
        Initialize Grad-CAM++.
        
        Args:
            model: PyTorch model (CNN or Hybrid)
            target_layer: Target convolutional layer (if None, will find last conv layer)
            use_cuda: Whether to use CUDA
        """
        self.model = model
        self.target_layer = target_layer
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_cuda else 'cpu')
        
        # Find target layer if not provided
        if self.target_layer is None:
            self.target_layer = self._find_target_layer()
        
        if self.target_layer is None:
            raise ValueError("Could not find a convolutional layer for Grad-CAM++")
        
        # Register hooks
        self.gradients = None
        self.activations = None
        self._register_hooks()
    
    def _find_target_layer(self) -> Optional[nn.Module]:
        """Find the last convolutional layer in the model."""
        # Try to get last conv layer from model
        if hasattr(self.model, 'get_last_conv_layer'):
            return self.model.get_last_conv_layer()
        
        # Otherwise, search for last conv layer
        for module in reversed(list(self.model.modules())):
            if isinstance(module, nn.Conv2d):
                return module
        
        return None
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        def forward_hook(module, input, output):
            self.activations = output
        
        self.target_layer.register_full_backward_hook(backward_hook)
        self.target_layer.register_forward_hook(forward_hook)
    
    def _generate_gradcam_plus_plus(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM++ heatmap.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index (if None, uses predicted class)
            
        Returns:
            Grad-CAM++ heatmap as numpy array
        """
        self.model.eval()
        self.model.to(self.device)
        input_tensor = input_tensor.to(self.device)
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Get gradients and activations
        gradients = self.gradients[0].cpu().data.numpy()  # (C, H, W)
        activations = self.activations[0].cpu().data.numpy()  # (C, H, W)
        
        # Grad-CAM++ computation
        # Compute alpha (importance weights)
        num_channels = gradients.shape[0]
        alpha = np.zeros_like(gradients)
        
        for i in range(num_channels):
            grad = gradients[i]
            grad_sq = grad ** 2
            grad_cubed = grad_sq * grad
            alpha[i] = grad_sq / (2 * grad_sq + np.sum(activations[i]) + 1e-7)
        
        # Weighted combination
        weights = np.maximum(gradients, 0)  # ReLU
        weights = weights * alpha
        
        # Generate heatmap
        heatmap = np.zeros(activations.shape[1:])
        for i in range(num_channels):
            heatmap += weights[i] * activations[i]
        
        # Apply ReLU
        heatmap = np.maximum(heatmap, 0)
        
        # Normalize
        heatmap = heatmap / (np.max(heatmap) + 1e-7)
        
        return heatmap
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        resize_to_input: bool = True,
    ) -> np.ndarray:
        """
        Generate Grad-CAM++ explanation.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W) or (C, H, W)
            target_class: Target class index (if None, uses predicted class)
            resize_to_input: Whether to resize heatmap to input image size
            
        Returns:
            Grad-CAM++ heatmap as numpy array
        """
        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        
        # Generate heatmap
        heatmap = self._generate_gradcam_plus_plus(input_tensor, target_class)
        
        # Resize to input size if requested
        if resize_to_input:
            input_h, input_w = input_tensor.shape[-2:]
            heatmap = cv2.resize(heatmap, (input_w, input_h))
        
        return heatmap
    
    def visualize(
        self,
        input_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Visualize Grad-CAM++ heatmap overlaid on image.
        
        Args:
            input_image: Original image (H, W, C) in range [0, 255]
            heatmap: Grad-CAM++ heatmap (H, W)
            alpha: Transparency factor for overlay
            colormap: OpenCV colormap
        
        Returns:
            Visualization image
        """
        # Normalize heatmap to [0, 255]
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        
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



