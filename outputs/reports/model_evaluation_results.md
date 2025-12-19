# Model Evaluation Results Report
**VisionXplain: Interpretable Vision Transformers for Medical Imaging**  
**Skin Disease Classification Task**  
**Date**: December 2024

---

## Executive Summary

This report presents a comprehensive evaluation of three model architectures (CNN, ViT, and Hybrid) for skin disease classification across 22 classes. The evaluation reveals significant performance differences between validation and test sets, indicating potential overfitting in CNN and Hybrid models, while ViT shows more consistent but lower performance.

**Key Findings:**
- **Hybrid model** achieves the best test performance (76.39% accuracy)
- **CNN baseline** performs competitively (75.55% accuracy)
- **ViT model** underperforms (61.97% accuracy) but shows better generalization
- **Large validation-test gap** (20%+) for CNN and Hybrid suggests overfitting
- **ViT shows minimal overfitting** (2.75% gap) but needs performance improvement

---

## 1. Model Performance Metrics

### 1.1 Test Set Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|-------|----------|-----------------|--------------|----------|-------------|
| **Hybrid** | **76.39%** | **73.63%** | **73.23%** | **73.20%** | **76.37%** |
| **CNN** | **75.55%** | **73.93%** | **72.44%** | **72.98%** | **75.47%** |
| **ViT** | **61.97%** | **59.90%** | **58.39%** | **58.85%** | **61.79%** |

**Performance Ranking:**
1. **Hybrid** - Best overall performance (76.39% accuracy)
2. **CNN** - Strong baseline (75.55% accuracy)
3. **ViT** - Needs improvement (61.97% accuracy)

### 1.2 Validation Set Performance (During Training)

| Model | Best Validation Accuracy | Best Epoch | Total Epochs |
|-------|-------------------------|------------|--------------|
| **Hybrid** | **96.58%** | 39 | 40 |
| **CNN** | **96.10%** | 37 | 38 |
| **ViT** | **64.72%** | 35 | 36 |

---

## 2. Validation vs Test Accuracy Gap Analysis

### 2.1 Performance Gap Comparison

| Model | Validation Accuracy | Test Accuracy | Absolute Gap | Relative Drop |
|-------|---------------------|---------------|--------------|---------------|
| **CNN** | 96.10% | 75.55% | **-20.55%** | **-21.4%** |
| **Hybrid** | 96.58% | 76.39% | **-20.19%** | **-20.9%** |
| **ViT** | 64.72% | 61.97% | **-2.75%** | **-4.3%** |

### 2.2 Key Observations

**CNN and Hybrid Models:**
- Show **severe overfitting** with 20%+ gap between validation and test performance
- Validation accuracy (~96%) is misleading and not representative of real-world performance
- Test accuracy (~75-76%) is the more reliable metric for deployment
- Models may have memorized validation set patterns

**ViT Model:**
- Shows **minimal overfitting** (only 2.75% gap)
- More consistent performance across validation and test sets
- Lower absolute performance but better generalization
- Suggests ViT architecture may be more robust to overfitting

---

## 3. Detailed Performance Analysis

### 3.1 Hybrid Model (Best Performer)

**Strengths:**
- Highest test accuracy: 76.39%
- Best F1 score: 73.20%
- Balanced precision and recall (73.63% / 73.23%)
- Combines CNN feature extraction with ViT attention mechanisms effectively

**Concerns:**
- Large validation-test gap (20.19%) indicates overfitting
- May not generalize well to new data distributions
- Requires careful regularization for production use

**Recommendation:** Best candidate for deployment with additional regularization

### 3.2 CNN Model (ResNet50 Baseline)

**Strengths:**
- Strong baseline performance: 75.55% accuracy
- Competitive with Hybrid model (only 0.84% difference)
- Proven architecture with good feature extraction
- Highest macro precision: 73.93%

**Concerns:**
- Large validation-test gap (20.55%) - worst overfitting
- May have overfit to validation set
- Needs stronger regularization

**Recommendation:** Good fallback option, requires regularization improvements

### 3.3 ViT Model (Needs Improvement)

**Strengths:**
- Best generalization (only 2.75% validation-test gap)
- More consistent performance across datasets
- Less prone to overfitting
- Architecture shows promise for interpretability

**Weaknesses:**
- Low absolute performance: 61.97% accuracy
- 14-15% gap behind CNN/Hybrid models
- Underutilized potential - needs optimization

**Recommendation:** Requires significant tuning but has potential for better generalization

---

## 4. Training Characteristics

### 4.1 Training Duration

| Model | Total Epochs | Best Epoch | Early Stopping |
|-------|--------------|------------|----------------|
| **Hybrid** | 40 | 39 | Yes (patience: 5) |
| **CNN** | 38 | 37 | Yes (patience: 5) |
| **ViT** | 36 | 35 | Yes (patience: 5) |

All models used early stopping with patience of 5 epochs, stopping when validation performance plateaued.

### 4.2 Training Configuration

- **Batch Size**: 32
- **Learning Rate**: 5e-5
- **Optimizer**: AdamW
- **Scheduler**: Cosine Annealing
- **Weight Decay**: 1e-3
- **Dropout**: 0.3 (ViT/Hybrid), model-specific (CNN)
- **Device**: MPS (Apple Silicon GPU)

---

## 5. Critical Findings

### 5.1 Overfitting Issue

**Severity: HIGH**

The 20%+ gap between validation and test accuracy for CNN and Hybrid models is a critical concern:

1. **Root Causes:**
   - Models may have memorized validation set patterns
   - Insufficient regularization during training
   - Possible data distribution mismatch between validation and test sets
   - Early stopping based on validation may have selected overfit models

2. **Impact:**
   - Validation metrics are unreliable for model selection
   - Test performance (75-76%) is the true indicator of model capability
   - Models may fail in production with new data distributions

### 5.2 ViT Underperformance

**Severity: MEDIUM**

ViT model shows significantly lower performance but better generalization:

1. **Possible Causes:**
   - Insufficient training data for transformer architecture
   - Suboptimal hyperparameters (learning rate, architecture size)
   - Need for more aggressive data augmentation
   - Vision Transformers typically require more data than CNNs

2. **Potential:**
   - Better generalization suggests architecture is sound
   - With proper tuning, could match or exceed CNN/Hybrid
   - Better suited for interpretability analysis

### 5.3 Hybrid Model Advantage

**Finding: POSITIVE**

The Hybrid model successfully combines CNN and ViT strengths:

- Slight edge over pure CNN (0.84% improvement)
- Leverages both local (CNN) and global (ViT) features
- Best overall performance on test set
- Demonstrates value of hybrid architectures

---

## 6. Recommendations

### 6.1 Immediate Actions

1. **Address Overfitting (Priority: HIGH)**
   - Increase dropout rates (0.4-0.5)
   - Add stronger weight decay (1e-2)
   - Implement more aggressive data augmentation
   - Consider cross-validation instead of single validation split
   - Use test set only for final evaluation, not model selection

2. **Improve ViT Performance (Priority: MEDIUM)**
   - Increase training epochs or adjust learning rate schedule
   - Try different ViT variants (smaller/larger)
   - Implement stronger augmentation strategies
   - Consider pretraining on larger medical imaging datasets
   - Experiment with different patch sizes

3. **Validate Data Splits (Priority: HIGH)**
   - Verify train/val/test splits are properly separated
   - Check for data leakage between splits
   - Ensure class distribution is similar across splits
   - Analyze if validation set is easier than test set

### 6.2 Model Selection for Deployment

**Recommended: Hybrid Model**
- Best test performance (76.39%)
- Small advantage over CNN
- Requires regularization improvements before deployment

**Fallback: CNN Model**
- Strong baseline (75.55%)
- Only 0.84% behind Hybrid
- More stable and proven architecture
- Better choice if Hybrid shows instability

**Future Work: ViT Model**
- Not ready for deployment
- Requires significant optimization
- Has potential for better generalization
- Better suited for interpretability research

### 6.3 Future Improvements

1. **Regularization Strategies**
   - Implement mixup/cutmix augmentation
   - Add label smoothing
   - Use stronger weight decay
   - Consider model ensembling

2. **Data Strategies**
   - Collect more training data
   - Implement stratified cross-validation
   - Ensure balanced class distributions
   - Validate data quality and annotations

3. **Architecture Optimization**
   - Experiment with different ViT configurations
   - Try EfficientNet or other modern CNNs
   - Explore different hybrid fusion methods
   - Consider attention mechanisms in CNN

4. **Evaluation Improvements**
   - Implement k-fold cross-validation
   - Add per-class performance metrics
   - Include confusion matrices
   - Calculate ROC-AUC for each class
   - Add statistical significance testing

---

## 7. Conclusion

The evaluation reveals that while the Hybrid model achieves the best test performance (76.39%), all models show concerning overfitting patterns, particularly CNN and Hybrid with 20%+ gaps between validation and test accuracy. The ViT model, while underperforming, shows better generalization characteristics.

**Key Takeaways:**
- Test accuracy (75-76%) is the reliable metric, not validation accuracy (96%)
- Overfitting is a critical issue requiring immediate attention
- Hybrid architecture shows promise but needs regularization
- ViT has potential but requires significant optimization
- All models need validation of data splits and distribution consistency

**Next Steps:**
1. Investigate and fix overfitting issues
2. Validate data split integrity
3. Optimize ViT model performance
4. Implement stronger regularization strategies
5. Conduct cross-validation for more reliable metrics

---

## Appendix A: Performance Metrics Summary

### A.1 Test Set Metrics (Detailed)

**Hybrid Model:**
- Accuracy: 76.39%
- Macro Precision: 73.63%
- Macro Recall: 73.23%
- Macro F1: 73.20%
- Weighted F1: 76.37%

**CNN Model:**
- Accuracy: 75.55%
- Macro Precision: 73.93%
- Macro Recall: 72.44%
- Macro F1: 72.98%
- Weighted F1: 75.47%

**ViT Model:**
- Accuracy: 61.97%
- Macro Precision: 59.90%
- Macro Recall: 58.39%
- Macro F1: 58.85%
- Weighted F1: 61.79%

### A.2 Training History

**Hybrid:**
- Best Validation Accuracy: 96.58% (Epoch 39)
- Total Training Epochs: 40
- Early Stopping: Triggered

**CNN:**
- Best Validation Accuracy: 96.10% (Epoch 37)
- Total Training Epochs: 38
- Early Stopping: Triggered

**ViT:**
- Best Validation Accuracy: 64.72% (Epoch 35)
- Total Training Epochs: 36
- Early Stopping: Triggered

---

**Report Generated**: December 2024  
**Evaluation Dataset**: Skin Disease Classification (22 classes)  
**Test Set Size**: ~1,546 images  
**Validation Set Size**: ~2,075 images  
**Training Set Size**: ~13,898 images

