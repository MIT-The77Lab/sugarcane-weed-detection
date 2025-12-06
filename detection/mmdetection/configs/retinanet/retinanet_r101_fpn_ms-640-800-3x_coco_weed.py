_base_ = ['../_base_/models/retinanet_r50_fpn_weed.py', '../common/ms_3x_coco_weed.py']
# optimizer
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained',
                      checkpoint='torchvision://resnet101')))
# optim_wrapper = dict(
#     optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001))

custom_imports = dict(imports=['mmdet.datasets.transforms.clahe_preprocessor'])

batch_size = 8

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args={{_base_.backend_args}}),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='PackDetInputs')
]


test_pipeline = [
    dict(type='LoadImageFromFile', backend_args={{_base_.backend_args}}),
    dict(type='CLAHEPreprocessor', clip_limit=2.0, tile_grid_size=(8, 8)),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]


data_root = '/home/jesus14/jrenato/agricultural/project_agricultural/'
metainfo = {
    'classes': ('weed', ),
    'palette': [
        (255, 0, 0),
    ]
}

backend_args = None

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='RepeatDataset',
        times=1,
        dataset=dict(
            type='CocoDataset',
            metainfo=metainfo,
            data_root=data_root,
            ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Format/weed_dataset_detection_train_coco_format.json',
            data_prefix=dict(img=''),
            pipeline=train_pipeline)
    )
)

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
        ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Format/weed_dataset_detection_val_coco_format.json',
        data_prefix=dict(img=''),
        pipeline=test_pipeline)
)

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
        ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Format/weed_dataset_detection_test_coco_format.json',
        data_prefix=dict(img=''),
        pipeline=test_pipeline)
)

# optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,  # 0.0002 for DeformDETR
        weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)})
)  # custom_keys contains sampling_offsets and reference_points in DeformDETR  # noqa

# learning policy
max_epochs = 500
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=5)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[50, 150, 334],
        gamma=0.1)
]

default_hooks = dict(
    checkpoint=dict(max_keep_ckpts=2),
    visualization=dict(
        type='DetVisualizationHook',
        draw=True,  # Enables visualization
        interval=50  # Visualize predictions every 50 iterations
    )
)

backend_args = None

vis_backends = [
    dict(type='TensorboardVisBackend'),  # Register Tensorboard
    dict(type='LocalVisBackend')        # Local visualization
]
visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

log_config = dict(
    interval=5,  # Interval to print logs
    hooks=[
        dict(type='TensorboardLoggerHook'),  # Enable Tensorboard logging
        dict(type='TextLoggerHook')         # Enable text logging
    ]
)


val_evaluator = dict(
    type='CocoMetric',
    ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Format/weed_dataset_detection_val_coco_format.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args)

test_evaluator = dict(
    type='CocoMetric',
    ann_file='/home/jesus14/jrenato/agricultural/project_agricultural/data/COCO_Format/weed_dataset_detection_test_coco_format.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args)

evaluation = dict(
    interval=1,  # Evaluate every epoch
    metric='bbox',  # Use bounding box evaluation
    save_best='bbox_mAP_50',  # Save best model based on bbox_mAP_50
)

checkpoint_config = dict(
    interval=1,  # Save checkpoint every epoch
    save_best='bbox_mAP_50',  # Save the best model checkpoint
    max_keep_ckpts=3  # Keep only the last 3 checkpoints
)


