_base_ = [
    '../_base_/models/resnext101_32x8d_weed.py',
    '../_base_/datasets/imagenet_bs32_pil_resize_weed.py',
    '../_base_/schedules/imagenet_bs256_weed.py', '../_base_/default_runtime.py'
]
