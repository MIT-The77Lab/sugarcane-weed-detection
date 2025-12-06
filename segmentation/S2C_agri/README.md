# S2C for Weed Segmentation in Agriculture

This repository provides an implementation of "From SAM to CAMs: Exploring Segment Anything Model for Weakly Supervised Semantic Segmentation" adapted for a custom agricultural dataset focused on weed detection.

The core logic is based on the original [S2C GitHub repository](https://github.com/sangrockEG/S2C). The scripts have been modified to work with agricultural imagery and specific label formats.

## Prerequisites

  - Tested on Ubuntu 18.04, with Python 3.8, PyTorch 1.8.2, CUDA 11.4, 4 GPUs.
  - The agricultural dataset with its specific folder structure.
  - ImageNet-pretrained weights for ResNet38d, which should be placed in `./pretrained/resnet_38d.params`.
  - Segment Anything Model (SAM) installed, with `mask_decoder.py` and `sam.py` in the `segment_anything/modeling` directory substituted with the files from the `modeling` directory of this repository.

## Usage: Generating Pseudo-Labels

This repository generates Class Activation Maps (CAMs) to serve as pseudo-labels for training a final segmentation network. The process has been updated to run on the agricultural dataset.

The running order is as follows:

1.  **Generate Visuals (`get_se_map.py`)**
    This script utilizes the Segment Anything Model (SAM) as a pre-processing step to generate initial segmentation visuals.

2.  **Pre-process Agricultural Labels (`preprocess_agri_labels.py`)**
    This is a new script designed to handle the specific format of the agricultural dataset labels, preparing them for the next stages.

3.  **Generate Superpixels (`step1_gen_superpixels.py`)**
    This script uses the visuals from the first step to generate superpixels, grouping pixels into larger, perceptually meaningful regions.

4.  **Generate Class Labels (`step2_gen_class_labels.py`)**
    Using the generated superpixels, this step produces the initial class labels. For this project, the train and validation labels are provided in the following files:

      * `agri_cls_labels_train.npy`
      * `agri_cls_labels_val.npy`

5.  **Generate Initial CAMs (`step3_train_cam.py`)**
    This script trains a model to produce the initial Class Activation Maps (CAMs).

6.  **Refine CAMs (`step4_eval_cam.py`)**
    Evaluates the quality of the generated CAMs.

7.  **Generate Final CAMs for Segmentation Training (`step5_make_cam.py`)**
    This is the final step to generate the refined CAMs that will be used as pseudo-masks to train the final segmentation network. It includes several refinement strategies.

## Citation

The code in this repository is built upon the research and implementation of the S2C paper. If you use this model or the original work, please cite the paper:

```bibtex
@inproceedings{kweon2024s2c,
  title={{From SAM to CAMs: Exploring Segment Anything Model for Weakly Supervised Semantic Segmentation}},
  author={Kweon, Hyeokjun and Madeo, Sehyun and Lee, Kung-hun and Kim, Kuk-Jin and Kim, Sang-rock},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2024}
}
```