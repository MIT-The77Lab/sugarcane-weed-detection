_base_ = '../_base_/default_runtime.py'

# dataset settings
dataset_type = 'CocoDataset'
data_root = 'data/coco/'

custom_imports = dict(imports=['mmdet.datasets.transforms.clahe_preprocessor', 'mmdet.datasets.transforms.exgr_preprocessor'])

# Example to use different file client
# Method 1: simply set the data root and let the file I/O module
# automatically infer from prefix (not support LMDB and Memcache yet)

# data_root = 's3://openmmlab/datasets/detection/coco/'

# Method 2: Use `backend_args`, `file_client_args` in versions before 3.0.0rc6
# backend_args = dict(
#     backend='petrel',
#     path_mapping=dict({
#         './data/': 's3://openmmlab/datasets/detection/',
#         'data/': 's3://openmmlab/datasets/detection/'
#     }))
backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False, poly2mask=False),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(
        type='RandomResize', scale=[(1333, 640), (1333, 800)],
        keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=False, poly2mask=False),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

batch_size = 16

backend_args = None

data_root = '/home/jesus14/jrenato/agricultural/project_agricultural/'
metainfo = {
    'classes': ('weed', ),
    'palette': [
        (255, 0, 0),
    ]
}

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='CocoDataset',
        metainfo=metainfo,
        data_root=data_root,
        ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Clean/weed_dataset_detection_train_coco_format.json',
        data_prefix=dict(img=''),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=batch_size,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        metainfo=metainfo,
        data_root=data_root,
        ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Clean/weed_dataset_detection_val_coco_format.json',
        data_prefix=dict(img=''),
        pipeline=test_pipeline))

test_dataloader = dict(
    batch_size=batch_size,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        metainfo=metainfo,
        data_root=data_root,
        ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Clean/weed_dataset_detection_test_coco_format.json',
        data_prefix=dict(img=''),
        pipeline=test_pipeline))

default_hooks = dict(
    checkpoint=dict(max_keep_ckpts=2),
    visualization=dict(
        type='DetVisualizationHook',
        draw=True,  # Enables visualization
        interval=50  # Visualize predictions every 50 iterations
    )
)


val_evaluator = dict(
    type='CocoMetric',
    ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Clean/weed_dataset_detection_val_coco_format.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args)

test_evaluator = dict(
    type='CocoMetric',
    ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Clean/weed_dataset_detection_test_coco_format.json',  #change to test
    metric='bbox',
    format_only=False,
    backend_args=backend_args)

max_epochs = 120

# training schedule for 3x with `RepeatDataset`
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=100, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate
# Experiments show that using milestones=[9, 11] has higher performance
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.0001, by_epoch=False, begin=0, end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=100,
        by_epoch=True,
        milestones=[9, 11, 50],
        gamma=0.1)
]

# optimizer
# optim_wrapper = dict(
#     type='OptimWrapper',
#     optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001))

# Default setting for scaling LR automatically
#   - `enable` means enable scaling LR automatically
#       or not by default.
#   - `base_batch_size` = (8 GPUs) x (2 samples per GPU).
auto_scale_lr = dict(enable=False, base_batch_size=16)

