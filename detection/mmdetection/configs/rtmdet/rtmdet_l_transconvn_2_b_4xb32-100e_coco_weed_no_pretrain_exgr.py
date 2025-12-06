_base_ = './rtmdet_l_8xb32-300e_coco_weed_trans.py'

custom_imports = dict(
    imports=['mmdet.models.backbones.dual_backbone', 'mmdet.engine.optimizers.dual_backbone_layer_decay_optimizer_constructor', 'mmpretrain.models', 'mmdet.datasets.transforms.clahe_preprocessor', 'mmdet.datasets.transforms.exgr_preprocessor'], allow_failed_imports=False)


norm_cfg = dict(type='GN', num_groups=32)
# checkpoint_file = 'work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed/epoch_100.pth'  # noqa
# swin_checkpoint = 'work_dirs/rtmdet_l_swin_b_p6_4xb16-100e_coco_weed/epoch_100.pth'
# convnext_checkpoint = 'work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed/epoch_100.pth'
# bbox_head_checkpoint = 'work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed/epoch_100.pth'
swin_checkpoint = 'ckpt_mae/swin_base_patch4_window12_384_22k.pth'
convnext_checkpoint = 'ckpt_mae/convnext-base_in21k-pre-3rdparty_in1k-384px_20221219-4570f792.pth'

# backbone1_cfg = dict(
#     arch='base',
#     type='mmpretrain.ConvNeXt',
#     out_indices=[1, 2, 3],
#     drop_path_rate=0.7,
#     layer_scale_init_value=1.0,
#     gap_before_final_norm=False,
#     with_cp=True,
#     init_cfg=dict(
#         type='Pretrained',
#         checkpoint=convnext_checkpoint, prefix='backbone.'))

backbone1_cfg=dict(
    type='ResNeSt',
    stem_channels=64,
    depth=50,
    radix=2,
    reduction_factor=4,
    avg_down_stride=True,
    num_stages=4,
    out_indices=(0, 1, 2, 3),
    frozen_stages=1,
    norm_cfg=norm_cfg,
    norm_eval=False,
    style='pytorch',
    init_cfg=dict(type='Pretrained', checkpoint='open-mmlab://resnest50'))

# depths=[2, 2, 18, 2, 1],
# num_heads=[4, 8, 16, 32, 64],
# strides=(4, 2, 2, 2, 2),
# out_indices=(1, 2, 3, 4)

backbone2_cfg = dict(
        type='SwinTransformer',
        pretrain_img_size=384,
        embed_dims=128,
        # depths=[2, 2, 18, 2],
        depths=[2, 2, 18, 2, 1],
        # num_heads=[4, 8, 16, 32],
        num_heads=[4, 8, 16, 32, 64],
        strides=(4, 2, 2, 2, 2),
        window_size=12,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.3,
        patch_norm=True,
        # out_indices=(1, 2, 3),
        out_indices=(1, 2, 3, 4),
        with_cp=True,
        convert_weights=True)
        # init_cfg=dict(type='Pretrained', checkpoint=swin_checkpoint, prefix='backbone.', strict=False))
    

model = dict(
    type='RTMDet',
    data_preprocessor=dict(
        _delete_=True,
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        batch_augments=None),
    backbone=dict(
        type='DualBackbone',
        backbone1=backbone1_cfg,
        backbone2=backbone2_cfg,
        init_cfg=dict(
        ),
        fusion_type='concat',  # Options: 'add', 'concat', 'attention', 'self_attention', 'dot_product'
        fusion_cfg=dict(
            in_channels=[256, 512, 1024],
            fusion_channels=256,
            norm_cfg=dict(type='SyncBN'),
            act_cfg=dict(type='SiLU', inplace=True))),
    neck=dict(in_channels=[256, 512, 1024], norm_cfg=norm_cfg),
    bbox_head=dict(norm_cfg=norm_cfg)
    # neck=dict(in_channels=[256, 512, 1024], norm_cfg=norm_cfg,
    #           init_cfg=dict(
    #                 type='Pretrained',
    #                 checkpoint=convnext_checkpoint, prefix='neck.')),
    # bbox_head=dict(norm_cfg=norm_cfg,
    #                 init_cfg=dict(
    #                                 type='Pretrained',
    #                                 checkpoint=convnext_checkpoint, prefix='bbox_head.'))
    )

max_epochs = 250
stage2_num_epochs = 50
interval = 10
base_lr = 0.001

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=interval,
    dynamic_intervals=[(max_epochs - stage2_num_epochs, 1)])

optim_wrapper = dict(
    type='OptimWrapper',  # Standard MMDet optimizer wrapper
    constructor='DualBackboneLayerDecayOptimizerConstructor',
    paramwise_cfg={
        'decay_rate': 0.8,
        'decay_type': 'layer_wise',
        'num_layers': 12,  # This should match your deepest backbone's number of layers
        # Custom rules for parameter-wise learning rates
        'custom_keys': {
            'adapt_convnext': dict(lr_mult=1.0),
            'adapt_swin': dict(lr_mult=1.0),
            'fusion_layers': dict(lr_mult=1.0),
            'norm': dict(decay_mult=0.0),
            'bias': dict(decay_mult=0.0)
        }
    },
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=0.05,
        eps=1e-8,
        betas=(0.9, 0.999)
    )
)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=interval,
        save_best='coco/bbox_mAP_50',
        rule='greater',
        max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'))

# learning rate
# learning rate
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=1000),
    dict(
        # use cosine lr from 50 to 100 epoch
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.05,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True),
]

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type='PipelineSwitchHook',
        switch_epoch=max_epochs - stage2_num_epochs,
        switch_pipeline={{_base_.train_pipeline_stage2}})
]

