"""SHAP (SHapley Additive exPlanations) for image classification."""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Callable, List
from itertools import combinations
import cv2


class SHAPExplainer:
    """
    SHAP explainer for image classification.
    
    Uses KernelSHAP approximation for computational efficiency.
    SHAP values represent the marginal contribution of each feature.
    """
    
    def __init__(
        self,
        model: nn.Module,
        preprocess_fn: Optional[Callable] = None,
        background_samples: int = 50,
        num_samples: int = 100,
        num_features: int = 10,
        num_segments: int = 50,
        random_state: int = 42,
    ):
        """
        Initialize SHAP explainer.
        
        Args:
            model: PyTorch model
            preprocess_fn: Function to preprocess images for model
            background_samples: Number of background samples for baseline
            num_samples: Number of samples for SHAP value estimation
            num_features: Number of top features to return
            num_segments: Number of superpixels for segmentation
            random_state: Random seed
        """
        self.model = model
        self.preprocess_fn = preprocess_fn
        self.background_samples = background_samples
        self.num_samples = num_samples
        self.num_features = num_features
        self.num_segments = num_segments
        self.random_state = random_state
        
        self.model.eval()
        self.background_data = None
    
    def _segment_image(self, image: np.ndarray) -> np.ndarray:
        """Segment image into superpixels."""
        from skimage.segmentation import slic
        
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        segments = slic(
            image,
            n_segments=self.num_segments,
            compactness=10,
            sigma=1,
            start_label=1
        )
        
        return segments
    
    def _set_background(self, background_images: List[np.ndarray]):
        """
        Set background data for SHAP computation.
        
        Args:
            background_images: List of background images
        """
        self.background_data = background_images[:self.background_samples]
    
    def _get_background_value(self, image: np.ndarray) -> np.ndarray:
        """
        Get background value (mean of background images).
        
        Args:
            image: Input image
            
        Returns:
            Background image (mean of background samples)
        """
        if self.background_data is None:
            # Use zeros as background
            return np.zeros_like(image)
        
        # Compute mean of background images
        background = np.mean(self.background_data, axis=0)
        return background.astype(image.dtype)
    
    def _mask_image(
        self,
        image: np.ndarray,
        segments: np.ndarray,
        mask: np.ndarray,
        background: np.ndarray,
    ) -> np.ndarray:
        """
        Mask image based on segment mask.
        
        Args:
            image: Original image
            segments: Segmentation mask
            mask: Binary mask for segments
            background: Background image
            
        Returns:
            Masked image
        """
        masked = background.copy()
        
        for i, seg_id in enumerate(np.unique(segments)):
            if mask[i] == 1:
                masked[segments == seg_id] = image[segments == seg_id]
        
        return masked
    
    def _predict(self, image: np.ndarray, target_class: Optional[int] = None) -> float:
        """Get model prediction for single image."""
        if self.preprocess_fn:
            img_tensor = self.preprocess_fn(image)
        else:
            img_tensor = torch.from_numpy(image).float() / 255.0
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.permute(2, 0, 1)
            img_tensor = img_tensor.unsqueeze(0)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            probs = torch.softmax(output, dim=1)
            
            if target_class is not None:
                return probs[0, target_class].item()
            else:
                return probs[0].max().item()
    
    def _kernel_shap(
        self,
        image: np.ndarray,
        segments: np.ndarray,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute SHAP values using KernelSHAP approximation.
        
        Args:
            image: Input image
            segments: Segmentation mask
            target_class: Target class
            
        Returns:
            SHAP values for each segment
        """
        n_segments = len(np.unique(segments))
        background = self._get_background_value(image)
        
        # Baseline prediction (all features masked)
        baseline_pred = self._predict(background, target_class)
        
        # Generate samples
        np.random.seed(self.random_state)
        samples = []
        predictions = []
        
        for _ in range(self.num_samples):
            # Random binary mask
            mask = np.random.binomial(1, 0.5, n_segments)
            masked_image = self._mask_image(image, segments, mask, background)
            pred = self._predict(masked_image, target_class)
            
            samples.append(mask)
            predictions.append(pred - baseline_pred)  # Difference from baseline
        
        samples = np.array(samples)
        predictions = np.array(predictions)
        
        # Solve for SHAP values using weighted linear regression
        # Kernel weights: w(z) = (M-1) / (C(M, |z|) * |z| * (M - |z|))
        # where M = number of features, |z| = number of features in coalition
        M = n_segments
        weights = np.zeros(len(samples))
        
        for i, sample in enumerate(samples):
            z = np.sum(sample)
            if z == 0 or z == M:
                weights[i] = 1e6  # Large weight for empty/full sets
            else:
                # Approximate kernel weight
                weights[i] = (M - 1) / (z * (M - z) + 1e-7)
        
        # Weighted linear regression
        from sklearn.linear_model import Ridge
        
        X = samples
        y = predictions
        sample_weights = weights
        
        model = Ridge(alpha=0.01)
        model.fit(X, y, sample_weight=sample_weights)
        
        shap_values = model.coef_
        
        return shap_values
    
    def explain(
        self,
        image: np.ndarray,
        target_class: Optional[int] = None,
        background_images: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate SHAP explanation.
        
        Args:
            image: Input image (H, W, C) in range [0, 255]
            target_class: Target class (if None, uses predicted class)
            background_images: Optional background images for baseline
            
        Returns:
            Tuple of (shap_values, segments)
        """
        # Set background if provided
        if background_images is not None:
            self._set_background(background_images)
        
        # Segment image
        segments = self._segment_image(image)
        
        # Compute SHAP values
        shap_values = self._kernel_shap(image, segments, target_class)
        
        return shap_values, segments
    
    def visualize(
        self,
        image: np.ndarray,
        shap_values: np.ndarray,
        segments: np.ndarray,
        alpha: float = 0.6,
    ) -> np.ndarray:
        """
        Visualize SHAP explanation.
        
        Args:
            image: Original image
            shap_values: SHAP values for each segment
            segments: Segmentation mask
            alpha: Transparency factor
            
        Returns:
            Visualization image
        """
        # Normalize SHAP values
        shap_abs = np.abs(shap_values)
        shap_norm = (shap_abs - shap_abs.min()) / (shap_abs.max() - shap_abs.min() + 1e-7)
        
        # Create heatmap
        heatmap = np.zeros_like(segments, dtype=np.float32)
        for i, seg_id in enumerate(np.unique(segments)):
            heatmap[segments == seg_id] = shap_norm[i]
        
        # Resize if needed
        if heatmap.shape != image.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Apply colormap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_RdBu)
        
        # Overlay
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        visualization = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return visualization



