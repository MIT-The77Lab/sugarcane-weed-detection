import cv2
import numpy as np

from mmcv.transforms import BaseTransform
from mmcv.transforms import TRANSFORMS

@TRANSFORMS.register_module()
class CLAHEExGRPreprocessor(BaseTransform):
    """Apply Excess Green minus Excess Red (ExGR) and CLAHE to enhance vegetation.
    
    Args:
        clip_limit (float): Threshold for contrast limiting. Defaults to 2.0.
        tile_grid_size (tuple[int, int]): Size of grid for histogram equalization. Defaults to (8, 8).
    """
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def transform(self, results: dict) -> dict:
        """Apply ExGR computation and CLAHE enhancement on the image.

        Args:
            results (dict): Dictionary with key 'img' (a NumPy BGR image).

        Returns:
            dict: Updated result dictionary with enhanced image in `results['img']`.
        """
        img = results['img']
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        R, G, B = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]

        ExG = 2 * G - (R + B)
        ExGR = ExG - (1.4 * R - B)

        ExGR_normalized = cv2.normalize(ExGR, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        ExGR_enhanced = clahe.apply(ExGR_normalized)
        
        colormap = cv2.applyColorMap(ExGR_enhanced, cv2.COLORMAP_JET)
        colormap = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
        
        enhanced_img = cv2.addWeighted(img_rgb, 0.7, colormap, 0.3, 0)
        
        results['img'] = cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)

        return results
