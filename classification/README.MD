# Weed Classification in Sugarcane Fields

This directory contains the implementation of various deep learning models for weed classification in sugarcane fields.

## Directory Structure

```
.
├── um-mae/         # Code adapted from UM-MAE repository
└── mmpretrain/     # Implementation using MMPretrain framework
```

## Approaches

We explored two main architectural families for classification:

1. **Convolutional Neural Networks (CNNs)**
   - ResNet (18, 50, 101)
   - ResNeXt-101
   - ConvNeXt-v2
   - EfficientNet

2. **Transformers**
   - Vision Transformer (ViT-B)
   - Swin Transformer (SwinViT-B)
   - Swin Transformer with MAE pretraining
   - MobileViT
   - DeiT

## Setup Instructions

### UM-MAE

The `um-mae` directory contains code adapted from the [UM-MAE repository](https://github.com/implus/UM-MAE/). To use this code:

1. Clone the original repository:
   ```bash
   git clone https://github.com/implus/UM-MAE/
   ```
2. Replace the original files with the modified ones from this directory.
3. Follow the instructions in the UM-MAE documentation for training.

### MMPretrain

The `mmpretrain` directory contains implementations using the MMPretrain framework:

1. Install [MMPretrain](https://github.com/open-mmlab/mmpretrain/) following the instructions in the repository.
2. Copy the files from this directory to the appropriate locations in your MMPretrain installation.
3. Use the configuration files in the `configs/` directory to train or test the models.

## Results

Our extensive evaluation of classification models shows:

| **Architecture** | **Type** | **Accuracy** | **Precision** | **Recall** | **F1-Score** |
|------------------|----------|--------------|---------------|------------|--------------|
| ViT-B            | Transformer | 98.12 | **98.45** | **98.03** | **98.23** |
| SwinViT-B w/ MAE | Transformer | **99.06** | 89.98 | 89.44 | 89.71 |
| SwinViT-B        | Transformer | 88.96 | 91.27 | 86.26 | 87.93 |
| ResNet-18        | CNN | 95.33 | 95.51 | 95.27 | 95.37 |
| ResNet-34        | CNN | 93.72 | 93.12 | 93.45 | 93.09 |
| ResNet-50        | CNN | 91.31 | 92.79 | 92.23 | 92.34 |
| ResNet-101       | CNN | 92.48 | 94.21 | 91.73 | 92.85 |
| ResNext-101      | CNN | 92.25 | 93.45 | 92.53 | 92.82 |
| ConvNeXt-v2      | CNN | 68.13 | 79.36 | 45.05 | 52.35 |
| EfficientNet     | CNN | 94.36 | 94.88 | 93.29 | 94.06 |
| MobileViT        | Transformer | 81.22 | 85.93 | 79.63 | 81.19 |
| DeiT             | Transformer | 85.21 | 88.25 | 73.81 | 79.25 |

### Key Findings

- **SwinViT-B with MAE** pretraining achieved the highest accuracy (99.06%)
- **ViT-B** demonstrated the best balance of precision, recall, and F1-score
- Traditional CNNs like **ResNet-18** showed competitive performance (95.33% accuracy)
- **ConvNeXt-v2** underperformed compared to other architectures

## Model Weights

Trained model weights are available upon request.