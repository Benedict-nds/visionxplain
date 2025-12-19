"""Training utilities: optimizers, schedulers, loss functions, metrics."""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def create_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    **kwargs
) -> optim.Optimizer:
    """
    Create optimizer for model.
    
    Args:
        model: PyTorch model
        optimizer_name: Optimizer name ('adam', 'adamw', 'sgd')
        learning_rate: Learning rate
        weight_decay: Weight decay
        **kwargs: Additional optimizer arguments
        
    Returns:
        Optimizer
    """
    params = model.parameters()
    
    if optimizer_name.lower() == "adam":
        return optim.Adam(params, lr=learning_rate, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == "adamw":
        return optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == "sgd":
        momentum = kwargs.get('momentum', 0.9)
        return optim.SGD(params, lr=learning_rate, momentum=momentum, weight_decay=weight_decay, **kwargs)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = "cosine",
    num_epochs: int = 100,
    warmup_epochs: int = 0,
    **kwargs
) -> Optional[Any]:
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        scheduler_name: Scheduler name ('cosine', 'step', 'plateau', 'warmup_cosine')
        num_epochs: Total number of epochs
        warmup_epochs: Number of warmup epochs
        **kwargs: Additional scheduler arguments
        
    Returns:
        Learning rate scheduler or None
    """
    if scheduler_name.lower() == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            **kwargs
        )
    elif scheduler_name.lower() == "step":
        step_size = kwargs.get('step_size', 30)
        gamma = kwargs.get('gamma', 0.1)
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
            **kwargs
        )
    elif scheduler_name.lower() == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=kwargs.get('factor', 0.5),
            patience=kwargs.get('patience', 5),
            **kwargs
        )
    elif scheduler_name.lower() == "warmup_cosine":
        # Warmup + Cosine annealing
        from torch.optim.lr_scheduler import LambdaLR
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
                return 0.5 * (1 + np.cos(np.pi * progress))
        
        return LambdaLR(optimizer, lr_lambda)
    else:
        return None


def create_criterion(
    criterion_name: str = "cross_entropy",
    class_weights: Optional[torch.Tensor] = None,
    **kwargs
) -> nn.Module:
    """
    Create loss function.
    
    Args:
        criterion_name: Loss function name ('cross_entropy', 'focal')
        class_weights: Optional class weights for imbalanced datasets
        **kwargs: Additional criterion arguments
        
    Returns:
        Loss function
    """
    if criterion_name.lower() == "cross_entropy":
        if class_weights is not None:
            return nn.CrossEntropyLoss(weight=class_weights, **kwargs)
        return nn.CrossEntropyLoss(**kwargs)
    elif criterion_name.lower() == "focal":
        # Focal loss for imbalanced datasets
        alpha = kwargs.get('alpha', 1.0)
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha=alpha, gamma=gamma, class_weights=class_weights)
    else:
        raise ValueError(f"Unknown criterion: {criterion_name}")


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focal Loss: FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, class_weights: Optional[torch.Tensor] = None):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor
            gamma: Focusing parameter
            class_weights: Optional class weights
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            inputs: Model predictions (B, num_classes)
            targets: Ground truth labels (B,)
            
        Returns:
            Focal loss value
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.class_weights)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Dict[str, Any]:
    """
    Calculate classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        num_classes: Number of classes
        
    Returns:
        Dictionary with metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Per-class metrics
    metrics = {
        'accuracy': accuracy,
        'macro_precision': precision.mean(),
        'macro_recall': recall.mean(),
        'macro_f1': f1.mean(),
        'weighted_precision': np.average(precision, weights=support),
        'weighted_recall': np.average(recall, weights=support),
        'weighted_f1': np.average(f1, weights=support),
        'per_class_precision': precision.tolist(),
        'per_class_recall': recall.tolist(),
        'per_class_f1': f1.tolist(),
        'per_class_support': support.tolist(),
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



