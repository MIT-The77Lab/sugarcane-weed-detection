# README

## Dataset setup

Before training, copy your dataset into the `datasets/` directory using the Ultralytics YOLO format:

```
datasets/
    weed_dataset/
        images/
            train/
            val/
            test/
        labels/
            train/
            val/
            test/
```

Each image in `images/` must have a corresponding YOLO annotation file in `labels/`.
Example:

```
datasets/weed_dataset/images/test/i1295.jpg  
datasets/weed_dataset/labels/test/i1295.txt
```

Training uses the configuration files:

* `weed.yaml`
* `weed_aug.yaml`

These files define dataset paths and class information for YOLOv11.

## Optional CLAHE preprocessing

If CLAHE preprocessing is required, use:

```
preproc_images.py
```

This script processes images and stores the results inside:

```
datasets/weed_dataset_aug/
```

The augmented dataset must keep the same structure as the original dataset (`train`, `val`, `test`).

## Training YOLOv11 models

Two training scripts are available:

* `train_yolo.py`
  – trains a single YOLOv11 model.

* `loop_yolo_models.py`
  – runs all YOLOv11 variants (N, S, M, L, X) on both datasets (`weed.yaml` and `weed_aug.yaml`).

Training outputs are stored under:

```
runs_yolo11/
```

## Benchmarking inference

To measure inference latency for all trained models, run:

```
benchmark_models.py
```

This script evaluates the PyTorch-only inference time of each model and reports the averaged per-image latency.