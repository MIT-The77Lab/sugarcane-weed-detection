import torch
import torch.nn as nn
from mmdet.models.builder import LOSSES
from mmdet.models.losses import GIoULoss

@LOSSES.register_module()
class SizeWeightedGIoULoss(GIoULoss):
    """GIoU Loss with size-aware penalization for large bounding boxes."""

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, **kwargs):
        loss = super().forward(pred, target, weight, avg_factor, reduction_override, **kwargs)

        # Compute bounding box areas
        gt_areas = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])

        # Assign lower weight to large boxes
        size_weight = 1.0 / (gt_areas + 1e-6)  # Inverse proportional weighting
        size_weight = size_weight / size_weight.max() * 0.9 + 0.1  # Normalize to [0.1, 1]

        # Apply weighting
        return (size_weight * loss).mean()
