_base_ = [
    '../_base_/models/mobilevit/mobilevit_s_weed.py',
    '../_base_/datasets/imagenet_bs32_weed.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/imagenet_bs256_weed.py',
]

custom_imports = dict(
    imports=['mmpretrain.datasets.transforms.clahe_preprocessor'], allow_failed_imports=False)


train_cfg = dict(by_epoch=True, max_epochs=10, val_interval=1)

# no normalize for original implements
data_preprocessor = dict(
    # RGB format normalization parameters
    mean=[0, 0, 0],
    std=[255, 255, 255],
    # use bgr directly
    to_rgb=False,
)

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(type='ResizeEdge', scale=288, edge='short'),
    dict(type='CenterCrop', crop_size=256),
    dict(type='PackInputs'),
]

train_dataloader = dict(batch_size=32)

val_dataloader = dict(
    batch_size=32   ,
    dataset=dict(pipeline=test_pipeline),
)
test_dataloader = val_dataloader
