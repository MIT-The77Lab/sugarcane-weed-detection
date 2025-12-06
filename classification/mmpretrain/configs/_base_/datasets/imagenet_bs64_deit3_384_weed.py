# dataset settings
dataset_type = 'ImageNet'
data_preprocessor = dict(
    num_classes=3,
    # RGB format normalization parameters
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    # convert image from BGR to RGB
    to_rgb=True,
)

custom_imports = dict(
    imports=['mmpretrain.datasets.transforms.clahe_preprocessor'], allow_failed_imports=False)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(
        type='RandomResizedCrop',
        scale=384,
        backend='pillow',
        interpolation='bicubic'),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(
        type='ResizeEdge',
        scale=384,
        edge='short',
        backend='pillow',
        interpolation='bicubic'),
    dict(type='CenterCrop', crop_size=384),
    dict(type='PackInputs'),
]

CLASSES = ['sugarcane', 'SugarcaneWeeds', 'weeds']  # Replace with your actual class names

train_dataloader = dict(
    batch_size=16,
    num_workers=5,
    dataset=dict(
        type=dataset_type,
        data_root='/home/jesus14/jrenato/agricultural/project_agricultural/data/classification/train',
        classes=CLASSES,  # Add classes
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
)

val_dataloader = dict(
    batch_size=16,
    num_workers=5,
    dataset=dict(
        type=dataset_type,
        data_root='/home/jesus14/jrenato/agricultural/project_agricultural/data/classification/val',
        classes=CLASSES,  # Add classes
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
)

test_dataloader = dict(
    batch_size=16,
    num_workers=5,
    dataset=dict(
        type=dataset_type,
        data_root='/home/jesus14/jrenato/agricultural/project_agricultural/data/classification/test',
        classes=CLASSES,  # Add classes
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
)

val_evaluator = [
    dict(type='Accuracy'),
    dict(type='MultiLabelMetric'),
    dict(type='ConfusionMatrix')
]

test_evaluator = [
    dict(type='Accuracy'),
    dict(type='MultiLabelMetric'),
    dict(type='ConfusionMatrix')
]