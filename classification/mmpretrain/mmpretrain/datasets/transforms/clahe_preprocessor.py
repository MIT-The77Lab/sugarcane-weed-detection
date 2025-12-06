import cv2
import numpy as np

from mmcv.transforms import BaseTransform
from mmcv.transforms import TRANSFORMS

@TRANSFORMS.register_module()
class CLAHEPreprocessor(BaseTransform):
    """Apply CLAHE to the image.

    Args:
        clip_limit (float): Threshold for contrast limiting. Defaults to 2.0.
        tile_grid_size (tuple[int, int]): Size of grid for histogram equalization. 
            Defaults to (8, 8).
    """

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def transform(self, results: dict) -> dict:
        """Call function to apply CLAHE on the input image.

        Args:
            results (dict): Result dict from the dataset pipeline. 
                Expected key: 'img' (a NumPy BGR image).

        Returns:
            dict: The updated result dict with the processed image in `results['img']`.
        """
        # Load image
        img = results['img']
        # Convert from BGR to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Apply CLAHE on the V channel
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
        # Convert back to BGR
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        # Update results
        results['img'] = img

        return results