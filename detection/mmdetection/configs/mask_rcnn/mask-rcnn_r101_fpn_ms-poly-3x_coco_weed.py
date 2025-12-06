_base_ = [
    '../common/ms-poly_3x_coco-instance_weed.py',
    '../_base_/models/mask-rcnn_r50_fpn_weed.py'
]

model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained',
                      checkpoint='torchvision://resnet101')))

