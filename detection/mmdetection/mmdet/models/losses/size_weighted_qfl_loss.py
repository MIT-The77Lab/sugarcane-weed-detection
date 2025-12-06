import torch
import torch.nn as nn
from mmdet.models.builder import LOSSES
from mmdet.models.losses import QualityFocalLoss

@LOSSES.register_module()
class SizeWeightedQFLoss(QualityFocalLoss):
    """Quality Focal Loss with size-aware penalization for large bounding boxes."""

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, gt_bboxes=None, **kwargs):
        loss = super().forward(pred, target, weight, avg_factor, reduction_override, **kwargs)

        # Compute bounding box areas
        gt_areas = (gt_bboxes[:, 2] - gt_bboxes[:, 0]) * (gt_bboxes[:, 3] - gt_bboxes[:, 1])

        # Assign lower weight to large boxes
        size_weight = 1.0 / (gt_areas + 1e-6)
        size_weight = size_weight / size_weight.max() * 0.9 + 0.1  # Normalize to [0.1, 1]

        # Apply weighting
        return (size_weight * loss).mean()
