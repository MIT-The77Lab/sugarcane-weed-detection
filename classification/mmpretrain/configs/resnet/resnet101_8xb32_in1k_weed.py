_base_ = [
    '../_base_/models/resnet101_weed.py', '../_base_/datasets/imagenet_bs32_weed.py',
    '../_base_/schedules/imagenet_bs256_weed.py', '../_base_/default_runtime.py'
]

train_cfg = dict(by_epoch=True, max_epochs=10, val_interval=1)
