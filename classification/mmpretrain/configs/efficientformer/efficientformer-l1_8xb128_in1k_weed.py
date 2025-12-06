_base_ = [
    '../_base_/models/efficientformer-l1_weed.py',
    '../_base_/datasets/imagenet_bs128_poolformer_small_224_weed.py',
    '../_base_/schedules/imagenet_bs1024_adamw_swin_weed.py',
    '../_base_/default_runtime.py',
]

train_cfg = dict(by_epoch=True, max_epochs=10, val_interval=1)
