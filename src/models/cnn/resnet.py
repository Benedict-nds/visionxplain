"""CNN baseline models (ResNet) for medical image classification."""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


class ResNetBaseline(nn.Module):
    """
    ResNet-based baseline model for medical image classification.
    
    Uses a pretrained ResNet backbone with a custom classification head.
    """
    
    def __init__(
        self,
        num_classes: int = 22,
        architecture: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        """
        Initialize ResNet baseline.
        
        Args:
            num_classes: Number of output classes
            architecture: ResNet architecture ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152')
            pretrained: Whether to use pretrained ImageNet weights
            freeze_backbone: Whether to freeze backbone weights
        """
        super().__init__()
        
        # Load pretrained ResNet
        if architecture == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            in_features = 512
        elif architecture == "resnet34":
            backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
            in_features = 512
        elif architecture == "resnet50":
            backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            in_features = 2048
        elif architecture == "resnet101":
            backbone = models.resnet101(weights=models.ResNet101_Weights.DEFAULT if pretrained else None)
            in_features = 2048
        elif architecture == "resnet152":
            backbone = models.resnet152(weights=models.ResNet152_Weights.DEFAULT if pretrained else None)
            in_features = 2048
        else:
            raise ValueError(f"Unknown ResNet architecture: {architecture}")
        
        # Remove the original classification head
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )
        
        self.num_classes = num_classes
        self.architecture = architecture
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Logits of shape (B, num_classes)
        """
        # Extract features
        features = self.backbone(x)
        
        # Classification
        logits = self.classifier(features)
        
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before classification head.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Features of shape (B, in_features)
        """
        features = self.backbone(x)
        features = nn.AdaptiveAvgPool2d((1, 1))(features)
        features = nn.Flatten()(features)
        return features
    
    def get_last_conv_layer(self):
        """
        Get the last convolutional layer for Grad-CAM.
        
        Returns:
            Last convolutional layer
        """
        # Find the last conv layer in ResNet
        for module in reversed(list(self.backbone.modules())):
            if isinstance(module, nn.Conv2d):
                return module
        return None

