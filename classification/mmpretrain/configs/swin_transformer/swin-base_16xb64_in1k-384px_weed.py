_base_ = [
    '../_base_/models/swin_transformer/base_384_weed.py',
    '../_base_/datasets/imagenet_bs64_swin_384_weed.py',
    '../_base_/schedules/imagenet_bs1024_adamw_swin_weed.py',
    '../_base_/default_runtime.py'
]

# schedule settings
optim_wrapper = dict(clip_grad=dict(max_norm=5.0))

train_cfg = dict(
    by_epoch=True,
    max_epochs=50,
    val_interval=1
)