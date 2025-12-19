"""Generate comprehensive visualization plots for all explainability methods across all models."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import json
from PIL import Image
import cv2

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

def load_class_names(data_dir):
    """Load class names from dataset."""
    train_dir = Path(data_dir) / "train"
    if train_dir.exists():
        class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        return class_names
    return None

def visualize_explanations_for_sample(sample_dir, class_names, output_path):
    """Visualize all available explanation methods for a single sample."""
    # Load metadata
    with open(sample_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    
    # Load original image
    image_path = metadata['image_path']
    image = np.array(Image.open(image_path).convert('RGB'))
    
    methods = metadata.get('methods', [])
    num_methods = len(methods)
    
    # Calculate grid layout
    num_cols = 3
    num_rows = (num_methods + 2) // num_cols  # +1 for original image
    if num_rows < 2:
        num_rows = 2
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(18, 6*num_rows))
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    # Original image
    axes[0].imshow(image)
    true_label = metadata.get('true_label', 'Unknown')
    pred_label = metadata.get('predicted_label', 'Unknown')
    conf = metadata.get('confidence', 0.0)
    true_class = class_names[true_label] if class_names and true_label != 'Unknown' else f'Class {true_label}'
    pred_class = class_names[pred_label] if class_names and pred_label != 'Unknown' else f'Class {pred_label}'
    axes[0].set_title(f"Original\nTrue: {true_class}\nPred: {pred_class} ({conf:.2f})", 
                     fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    idx = 1
    
    # Grad-CAM++
    if (sample_dir / 'gradcam++_heatmap.npy').exists():
        heatmap = np.load(sample_dir / 'gradcam++_heatmap.npy')
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
        axes[idx].imshow(overlay)
        axes[idx].set_title("Grad-CAM++", fontsize=12, fontweight='bold')
        axes[idx].axis('off')
        idx += 1
    
    # Attention Rollout
    if (sample_dir / 'attention_heatmap.npy').exists():
        heatmap = np.load(sample_dir / 'attention_heatmap.npy')
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
        axes[idx].imshow(overlay)
        axes[idx].set_title("Attention Rollout", fontsize=12, fontweight='bold')
        axes[idx].axis('off')
        idx += 1
    
    # LIME
    if (sample_dir / 'lime_importance.npy').exists() and (sample_dir / 'lime_segments.npy').exists():
        importance = np.load(sample_dir / 'lime_importance.npy')
        segments = np.load(sample_dir / 'lime_segments.npy')
        
        # Create heatmap from segments
        heatmap = np.zeros_like(segments, dtype=np.float32)
        for i, seg_id in enumerate(np.unique(segments)):
            if i < len(importance):
                heatmap[segments == seg_id] = importance[i]
        
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-7)
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
        axes[idx].imshow(overlay)
        axes[idx].set_title("LIME", fontsize=12, fontweight='bold')
        axes[idx].axis('off')
        idx += 1
    
    # SHAP
    if (sample_dir / 'shap_importance.npy').exists() and (sample_dir / 'shap_segments.npy').exists():
        shap_values = np.load(sample_dir / 'shap_importance.npy')
        segments = np.load(sample_dir / 'shap_segments.npy')
        
        # Create heatmap from segments
        shap_abs = np.abs(shap_values)
        heatmap = np.zeros_like(segments, dtype=np.float32)
        for i, seg_id in enumerate(np.unique(segments)):
            if i < len(shap_abs):
                heatmap[segments == seg_id] = shap_abs[i]
        
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-7)
        heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Use matplotlib's RdBu colormap for red-blue diverging colors
        rdbu = cm.get_cmap('RdBu')
        heatmap_colored = (rdbu(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)
        overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
        axes[idx].imshow(overlay)
        axes[idx].set_title("SHAP", fontsize=12, fontweight='bold')
        axes[idx].axis('off')
        idx += 1
    
    # Hide unused axes
    for i in range(idx, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f"Explanation Methods Comparison - {sample_dir.parent.parent.name.upper()} Model", 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return output_path

def main():
    """Generate visualization plots for all explanation methods across all models."""
    explanation_dir = project_root / "outputs/explanations"
    output_dir = project_root / 'outputs/plots/explanations'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load class names
    data_dir = project_root / "data/processed/SkinDisease"
    class_names = load_class_names(data_dir)
    
    models = ['cnn', 'vit', 'hybrid']
    
    print("Generating explanation visualizations...\n")
    
    for model in models:
        print(f"{'='*60}")
        print(f"Processing {model.upper()} model")
        print(f"{'='*60}")
        
        model_dir = explanation_dir / model / "test"
        if not model_dir.exists():
            print(f"  No explanations found for {model}")
            continue
        
        # Get sample directories
        sample_dirs = [d for d in model_dir.iterdir() if d.is_dir() and (d / 'metadata.json').exists()]
        
        if len(sample_dirs) == 0:
            print(f"  No valid samples found for {model}")
            continue
        
        print(f"  Found {len(sample_dirs)} samples")
        
        # Generate visualization for each sample
        for i, sample_dir in enumerate(sample_dirs[:10]):  # Limit to first 10 samples
            try:
                output_path = output_dir / f"{model}_{sample_dir.name}_explanations.png"
                visualize_explanations_for_sample(sample_dir, class_names, output_path)
                if (i + 1) % 5 == 0:
                    print(f"  Processed {i + 1}/{min(len(sample_dirs), 10)} samples...")
            except Exception as e:
                print(f"  Error processing {sample_dir.name}: {str(e)}")
                continue
        
        # Create a summary comparison plot (one sample per model)
        if len(sample_dirs) > 0:
            sample_dir = sample_dirs[0]
            output_path = output_dir / f"{model}_summary_explanations.png"
            try:
                visualize_explanations_for_sample(sample_dir, class_names, output_path)
                print(f"  Summary plot saved: {output_path.name}")
            except Exception as e:
                print(f"  Error creating summary plot: {str(e)}")
        
        print()
    
    # Create a cross-model comparison (one sample from each model)
    print(f"{'='*60}")
    print("Creating cross-model comparison")
    print(f"{'='*60}")
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    
    for model_idx, model in enumerate(models):
        model_dir = explanation_dir / model / "test"
        if not model_dir.exists():
            continue
        
        sample_dirs = [d for d in model_dir.iterdir() if d.is_dir() and (d / 'metadata.json').exists()]
        if len(sample_dirs) == 0:
            continue
        
        sample_dir = sample_dirs[0]
        
        # Load metadata and image
        with open(sample_dir / 'metadata.json', 'r') as f:
            metadata = json.load(f)
        
        image_path = metadata['image_path']
        image = np.array(Image.open(image_path).convert('RGB'))
        
        # Original
        axes[model_idx, 0].imshow(image)
        axes[model_idx, 0].set_title(f"{model.upper()} - Original", fontsize=12, fontweight='bold')
        axes[model_idx, 0].axis('off')
        
        # Methods (limit to 3 for comparison)
        method_idx = 1
        for method_file, method_name in [('gradcam++_heatmap.npy', 'Grad-CAM++'),
                                         ('attention_heatmap.npy', 'Attention'),
                                         ('lime_importance.npy', 'LIME')]:
            if (sample_dir / method_file).exists() or (method_file == 'lime_importance.npy' and (sample_dir / 'lime_segments.npy').exists()):
                # Simplified visualization
                if method_file == 'gradcam++_heatmap.npy':
                    heatmap = np.load(sample_dir / method_file)
                    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
                    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
                    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                    overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
                    axes[model_idx, method_idx].imshow(overlay)
                elif method_file == 'attention_heatmap.npy':
                    heatmap = np.load(sample_dir / method_file)
                    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
                    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
                    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                    overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
                    axes[model_idx, method_idx].imshow(overlay)
                elif method_file == 'lime_importance.npy':
                    importance = np.load(sample_dir / method_file)
                    segments = np.load(sample_dir / 'lime_segments.npy')
                    heatmap = np.zeros_like(segments, dtype=np.float32)
                    for i, seg_id in enumerate(np.unique(segments)):
                        if i < len(importance):
                            heatmap[segments == seg_id] = importance[i]
                    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-7)
                    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
                    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
                    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                    overlay = (image * 0.6 + heatmap_colored * 0.4).astype(np.uint8)
                    axes[model_idx, method_idx].imshow(overlay)
                
                axes[model_idx, method_idx].set_title(method_name, fontsize=10, fontweight='bold')
                axes[model_idx, method_idx].axis('off')
                method_idx += 1
                if method_idx >= 4:
                    break
    
    # Hide unused axes
    for model_idx in range(3):
        for method_idx in range(4):
            if axes[model_idx, method_idx].has_data() == False:
                axes[model_idx, method_idx].axis('off')
    
    plt.suptitle('Explanation Methods Comparison Across Models', fontsize=16, fontweight='bold')
    plt.tight_layout()
    comparison_path = output_dir / 'all_models_explanation_comparison.png'
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Cross-model comparison saved: {comparison_path.name}\n")
    
    print(f"{'='*60}")
    print("Explanation visualization generation complete!")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()

