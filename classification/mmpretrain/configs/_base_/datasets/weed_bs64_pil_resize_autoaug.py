# dataset settings
dataset_type = 'CustomDataset'  # Changed to CustomDataset
data_preprocessor = dict(
    num_classes=3,  # 3 classes
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)

bgr_mean = data_preprocessor['mean'][::-1]
bgr_std = data_preprocessor['std'][::-1]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='RandomResizedCrop',
        scale=224,
        backend='pillow',
        interpolation='bicubic'),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(
        type='AutoAugment',
        policies='imagenet',
        hparams=dict(
            pad_val=[round(x) for x in bgr_mean], interpolation='bicubic')),
    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='ResizeEdge',
        scale=256,
        edge='short',
        backend='pillow',
        interpolation='bicubic'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackInputs'),
]

# Define your classes
CLASSES = ['sugarcane', 'SugarcaneWeeds', 'weeds']  # Replace with your actual class names

train_dataloader = dict(
    batch_size=64,
    num_workers=5,
    dataset=dict(
        type=dataset_type,
        data_root='/home/jesus14/jrenato/agricultural/project_agricultural/data/classification/train',
        classes=CLASSES,  # Add classes
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
)

val_dataloader = dict(
    batch_size=64,
    num_workers=5,
    dataset=dict(
        type=dataset_type,
        data_root='/home/jesus14/jrenato/agricultural/project_agricultural/data/classification/val',
        classes=CLASSES,  # Add classes
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
)

test_dataloader = dict(
    batch_size=64,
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