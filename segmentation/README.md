# Weed Segmentation in Sugarcane Fields

This directory contains qualitative results and implementations for various segmentation approaches for weed detection in sugarcane fields.

## Approach

We explored three distinct methodologies for segmentation:

1.  **SAM (Segment Anything Model)**
    -   Uses detected bounding boxes as spatial prompts.
    -   Leverages SAM's prompt-based architecture.
    -   **Implementation process:**
        -   Generate bounding box coordinates using our best detection model.
        -   Forward these coordinates to SAM as rectangular prompts.
        -   Guide the model's attention to specific image regions to produce detailed segmentation masks.

2.  **ExGR-enhanced Otsu Thresholding**
    -   Combines vegetation index enhancement with adaptive thresholding.
    -   **Implementation process:**
        -   Detect weed regions using our best detection model.
        -   Apply ExGR (Excess Green minus Excess Red) transformation to enhance vegetation contrast.
        -   Perform Otsu's adaptive thresholding within each detected bounding box.
        -   Apply morphological operations to refine boundaries and remove noise.

3.  **S2C (Weakly Supervised Segmentation)**
    -   Utilizes image-level class labels (e.g., 'weed' or 'no weed') instead of detailed bounding boxes or masks.
    -   **Implementation process:**
        -   Train a classification model to generate Class Activation Maps (CAMs).
        -   Refine these CAMs to create high-quality pseudo-masks.
        -   Use these pseudo-masks to train a final segmentation network.
    -   Our implementation is based on the [original S2C repository](https://github.com/sangrockEG/S2C/) and the code, adapted for our agricultural dataset, is located in the `S2C_agri/` sub-directory.

## Results

This directory contains qualitative comparisons between the segmentation approaches.

-   The SAM-based approach tends to produce more precise boundary delineation when guided by accurate bounding boxes.
-   The ExGR-enhanced Otsu method benefits from the vegetation-specific enhancement, offering a robust baseline.
-   The S2C method provides an effective way to generate segmentation masks without requiring expensive pixel-level or bounding-box annotations.
-   Performance varies based on weed type, lighting conditions, and background complexity.

## Sample Images

The directory contains sample images demonstrating the performance of all segmentation approaches on various test images from sugarcane fields.

## Model Access

The implementation details and adapted code for all three methods can be found within this repository or provided upon request.