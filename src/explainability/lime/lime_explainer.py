"""LIME (Local Interpretable Model-agnostic Explanations) for image classification."""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Callable
from skimage.segmentation import slic
from skimage.color import label2rgb
import cv2


class LIMEExplainer:
    """
    LIME explainer for image classification.
    
    Generates explanations by perturbing image regions (superpixels) and
    measuring how predictions change.
    """
    
    def __init__(
        self,
        model: nn.Module,
        preprocess_fn: Optional[Callable] = None,
        num_samples: int = 1000,
        num_features: int = 10,
        num_segments: int = 50,
        random_state: int = 42,
    ):
        """
        Initialize LIME explainer.
        
        Args:
            model: PyTorch model
            preprocess_fn: Function to preprocess images for model
            num_samples: Number of perturbed samples to generate
            num_features: Number of top features to return
            num_segments: Number of superpixels for segmentation
            random_state: Random seed
        """
        self.model = model
        self.preprocess_fn = preprocess_fn
        self.num_samples = num_samples
        self.num_features = num_features
        self.num_segments = num_segments
        self.random_state = random_state
        
        self.model.eval()
    
    def _segment_image(self, image: np.ndarray) -> np.ndarray:
        """
        Segment image into superpixels.
        
        Args:
            image: Input image (H, W, C) in range [0, 255]
            
        Returns:
            Segmentation mask (H, W)
        """
        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # Use SLIC for superpixel segmentation
        segments = slic(
            image,
            n_segments=self.num_segments,
            compactness=10,
            sigma=1,
            start_label=1
        )
        
        return segments
    
    def _perturb_image(
        self,
        image: np.ndarray,
        segments: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Perturb image by masking out segments.
        
        Args:
            image: Original image
            segments: Segmentation mask
            mask: Binary mask indicating which segments to keep
            
        Returns:
            Perturbed image
        """
        perturbed = image.copy()
        
        # Mask out segments where mask is 0
        for seg_id in np.unique(segments):
            if mask[seg_id - 1] == 0:  # segments start from 1
                perturbed[segments == seg_id] = 0  # or use mean/median
        
        return perturbed
    
    def _generate_perturbations(
        self,
        image: np.ndarray,
        segments: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate perturbed images and their masks.
        
        Args:
            image: Original image
            segments: Segmentation mask
            
        Returns:
            Tuple of (perturbed_images, masks)
        """
        n_segments = len(np.unique(segments))
        np.random.seed(self.random_state)
        
        perturbed_images = []
        masks = []
        
        for _ in range(self.num_samples):
            # Random binary mask for segments
            mask = np.random.binomial(1, 0.5, n_segments)
            perturbed = self._perturb_image(image, segments, mask)
            perturbed_images.append(perturbed)
            masks.append(mask)
        
        return np.array(perturbed_images), np.array(masks)
    
    def _predict_batch(
        self,
        images: np.ndarray,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Get model predictions for batch of images.
        
        Args:
            images: Batch of images (N, H, W, C)
            target_class: Target class (if None, uses predicted class)
            
        Returns:
            Predictions (N,)
        """
        predictions = []
        
        for img in images:
            # Preprocess
            if self.preprocess_fn:
                img_tensor = self.preprocess_fn(img)
            else:
                # Default preprocessing: normalize to [0, 1] and convert to tensor
                img_tensor = torch.from_numpy(img).float() / 255.0
                if img_tensor.dim() == 3:
                    img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
                img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
            
            # Predict
            with torch.no_grad():
                output = self.model(img_tensor)
                probs = torch.softmax(output, dim=1)
                
                if target_class is not None:
                    pred = probs[0, target_class].item()
                else:
                    pred = probs[0].max().item()
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def explain(
        self,
        image: np.ndarray,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate LIME explanation.
        
        Args:
            image: Input image (H, W, C) in range [0, 255]
            target_class: Target class (if None, uses predicted class)
            
        Returns:
            Tuple of (importance_scores, segments)
            - importance_scores: Importance for each segment
            - segments: Segmentation mask
        """
        # Segment image
        segments = self._segment_image(image)
        n_segments = len(np.unique(segments))
        
        # Generate perturbations
        perturbed_images, masks = self._generate_perturbations(image, segments)
        
        # Get predictions
        predictions = self._predict_batch(perturbed_images, target_class)
        
        # Fit linear model to learn segment importance
        # Simple linear regression: predictions ~ masks
        from sklearn.linear_model import Ridge
        
        # Add intercept
        X = np.column_stack([np.ones(len(masks)), masks])
        
        # Fit model
        model = Ridge(alpha=0.1)
        model.fit(X, predictions)
        
        # Get coefficients (excluding intercept)
        importance = model.coef_[1:]  # (n_segments,)
        
        return importance, segments
    
    def visualize(
        self,
        image: np.ndarray,
        importance: np.ndarray,
        segments: np.ndarray,
        alpha: float = 0.6,
    ) -> np.ndarray:
        """
        Visualize LIME explanation.
        
        Args:
            image: Original image
            importance: Importance scores for each segment
            segments: Segmentation mask
            alpha: Transparency factor
            
        Returns:
            Visualization image
        """
        # Normalize importance to [0, 1]
        importance_norm = (importance - importance.min()) / (importance.max() - importance.min() + 1e-7)
        
        # Create heatmap from segments
        heatmap = np.zeros_like(segments, dtype=np.float32)
        for i, seg_id in enumerate(np.unique(segments)):
            heatmap[segments == seg_id] = importance_norm[i]
        
        # Resize to image size if needed
        if heatmap.shape != image.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Apply colormap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Overlay
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        visualization = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return visualization



