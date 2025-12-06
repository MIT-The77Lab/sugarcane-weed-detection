# Weed Detection in Sugarcane Fields

This directory contains the implementation of object detection models for identifying weeds in sugarcane fields.

## Directory Structure

```
.
└── mmdetection/    # Implementation using MMDetection framework
```

## Approach

We experimented with multiple detection architectures, backbones, and preprocessing techniques:

### Detection Architectures
- Mask R-CNN
- DiNO
- RetinaNet
- YOLOv11L
- RTMDeT
- TransConv RTMDeT (our novel hybrid approach)

### Backbones
- ResNet (50, 101)
- ResNeXt101
- SwinViT (B, L)
- ConvNeXt
- Hybrid approaches (SwinViT + ConvNeXt)

### Preprocessing Techniques
- Histogram Equalization
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- ExGR (Excess Green minus Excess Red)
- Combined approaches (CLAHE + ExGR)

## Setup Instructions

To use the MMDetection implementation:

1. Install  [MMDetection](https://github.com/open-mmlab/mmdetection/) following the instructions in the repository.
2. Copy the files from this directory to the appropriate locations in your MMDetection installation.
3. Configure the models using the provided configuration files.

## Results

Our comprehensive evaluation of detection models shows:

| Architecture        | Backbone            | Type      | Pretrained On              | Detector Head | Feature Fusion | Preprocessing       | AP50  |
|---------------------|---------------------|-----------|-----------------------------|---------------|----------------|----------------------|-------|
| Mask R-CNN          | ResNet50            | CNN       | ImageNet                    | FPN           | -              | Hist. Equalization  | 29.67 |
| Mask R-CNN          | ResNet101           | CNN       | ImageNet                    | FPN           | -              | Hist. Equalization  | 31.04 |
| Mask R-CNN          | ResNeXt101          | CNN       | ImageNet                    | FPN           | -              | Hist. Equalization  | 31.66 |
| Mask R-CNN          | ResNet50            | CNN       | ImageNet                    | FPN           | -              | CLAHE               | 32.04 |
| Mask R-CNN          | ResNet101           | CNN       | ImageNet                    | FPN           | -              | CLAHE               | 33.21 |
| Mask R-CNN          | ResNeXt101          | CNN       | ImageNet                    | FPN           | -              | CLAHE               | 35.76 |
| DiNO                | SwinViT-L           | ViT       | ImageNet                    | FFN           | -              | CLAHE               | 28.82 |
| RetinaNet           | ResNeXt101          | CNN       | ImageNet                    | FPN           | -              | CLAHE               | 35.60 |
| YOLOv11N            | -                   | CNN       | ImageNet                    | -             | -              | -                   | 30.5  |
| YOLOv11N            | -                   | CNN       | ImageNet                    | -             | -              | CLAHE               | 28.6  |
| YOLOv11S            | -                   | CNN       | ImageNet                    | -             | -              | -                   | 31.0  |
| YOLOv11S            | -                   | CNN       | ImageNet                    | -             | -              | CLAHE               | 31.0  |
| YOLOv11M            | -                   | CNN       | ImageNet                    | -             | -              | -                   | 35.5  |
| YOLOv11M            | -                   | CNN       | ImageNet                    | -             | -              | CLAHE               | 32.3  |
| YOLOv11L            | -                   | CNN       | ImageNet                    | -             | -              | -                   | 34.5  |
| YOLOv11L            | -                   | CNN       | ImageNet                    | -             | -              | CLAHE               | 35.1  |
| YOLOv11X            | -                   | CNN       | ImageNet                    | -             | -              | -                   | 34.6  |
| YOLOv11X            | -                   | CNN       | ImageNet                    | -             | -              | CLAHE               | 33.3  |
| RTMDeT              | SwinViT-B           | ViT       | ImageNet                    | CSP-PAFPN     | -              | CLAHE               | 37.96 |
| RTMDeT              | ConvNeXt            | CNN       | ImageNet                    | CSP-PAFPN     | -              | CLAHE               | 42.3  |
| RTMDeT              | SwinViT-B           | ViT       | MAE                        | CSP-PAFPN     | -              | CLAHE               | 11.93 |
| RTMDeT              | SwinViT-B           | ViT       | MAE + Classification        | CSP-PAFPN     | -              | CLAHE               | 33.31 |
| TransConv RTMDeT    | SwinViT+ConvNeXt    | Hybrid    | ImageNet + Classification   | CSP-PAFPN     | Add.           | CLAHE               | 36.94 |
| TransConv RTMDeT    | SwinViT+ConvNeXt    | Hybrid    | ImageNet + Classification   | CSP-PAFPN     | Concat.        | CLAHE               | 39.3  |
| TransConv RTMDeT    | SwinViT+ConvNeXt    | Hybrid    | ImageNet                    | CSP-PAFPN     | Concat.        | CLAHE               | 42.1  |
| TransConv RTMDeT    | SwinViT+ConvNeXt    | CNN       | ImageNet                    | CSP-PAFPN     | Concat.        | CLAHE + ExGR        | 40.9  |
| RTMDeT              | ConvNeXt            | CNN       | ImageNet                    | CSP-PAFPN     | -              | CLAHE + ExGR        | 41.3  |
| **RTMDeT + CIoU Loss** | **ConvNeXt**    | **CNN**   | **ImageNet**                | **CSP-PAFPN** | **-**          | **CLAHE + ExGR**    | **44.2** |

### Key Findings

- **RTMDeT with CIoU Loss** and ConvNeXt backbone achieved the best performance (44.2 AP50)
- Combined preprocessing techniques (**CLAHE + ExGR**) consistently improved results
- Our novel **TransConv RTMDeT** with feature concatenation showed promising results
- Traditional transformer-based approaches underperformed compared to CNN and hybrid models
- MAE pretraining without further classification fine-tuning led to poor performance

## Model Weights

Trained model weights are available upon request.