default_scope = 'mmdet'

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(
        type='DetVisualizationHook',
        draw=True,  # Enables visualization
        interval=50  # Visualize predictions every 50 iterations
    ))

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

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
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)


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

log_level = 'INFO'
load_from = None
resume = False
