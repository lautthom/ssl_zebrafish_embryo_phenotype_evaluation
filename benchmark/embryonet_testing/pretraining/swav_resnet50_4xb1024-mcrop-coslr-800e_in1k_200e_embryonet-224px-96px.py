_base_ = [
    '../../_base_/schedules/imagenet_lars_coslr_200e.py',
    '../../_base_/default_runtime.py',
]


num_crops = [2, 6]
# model settings
model = dict(
    type='SwAV',
    data_preprocessor=dict(
        mean=(123.675, 116.28, 103.53),
        std=(58.395, 57.12, 57.375),
        to_rgb=True),
    backbone=dict(
        type='ResNet',
        depth=50,
        frozen_stages=1,
        norm_cfg=dict(type='SyncBN'),
        init_cfg=dict(type='Pretrained', checkpoint='work_dirs/swav_resnet50_4xb1024-mcrop-coslr-800e_in1k-224px-96px_backbone.pth'),
    ),
    neck=dict(
        type='SwAVNeck',
        in_channels=2048,
        hid_channels=2048,
        out_channels=128,
        with_avg_pool=True),
    head=dict(
        type='SwAVHead',
        loss=dict(
            type='SwAVLoss',
            feat_dim=128,  # equal to neck['out_channels']
            epsilon=0.05,
            temperature=0.1,
            num_crops=num_crops,
        )))

# optimizer
optim_wrapper = dict(type='OptimWrapper', optimizer=dict(type='LARS', lr=4.8))
find_unused_parameters = True


# dataset settings
data_preprocessor = dict(
    type='SelfSupDataPreprocessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True)


color_distort_strength = 1.0
view_pipeline1 = [
    dict(
        type='RandomResizedCrop',
        scale=224,
        crop_ratio_range=(0.14, 1.),
        backend='pillow'),
    dict(type='Albumentations', transforms=[dict(type='HorizontalFlip', p=0.5)]),
    dict(type='Albumentations', transforms=[dict(type='Affine', rotate=[0, 360], p=1)]),

    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
            dict(type='RandomBrightnessContrast', brightness_limit=0.3, contrast_limit=0.3, p=1),
            dict(type='RandomGamma', gamma_limit=(83, 125), p=1),
            dict(type='CLAHE', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
                dict(type='Sharpen', alpha=(0.1, 1.0), lightness=(0.5, 1.0), p=1),
                dict(type='MotionBlur', blur_limit=(3, 31), p=1),
                dict(type='Defocus', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
                dict(type='GridDistortion', distort_limit=(-0.3, 0.3), p=1),
                dict(type='OpticalDistortion', distort_limit=(0, 0.75), p=1),
                dict(type='ElasticTransform', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
            dict(type='SaltAndPepper', amount=(0.0, 0.02), salt_vs_pepper=(0.5, 0.5), p=1),
            dict(type='GaussNoise', p=1),
            dict(type='ShotNoise', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[dict(type='ToGray')]),

    dict(type='Albumentations', transforms=[dict(type='Solarize', p=0.5)]),
]
view_pipeline2 = [
    dict(
        type='RandomResizedCrop',
        scale=96,
        crop_ratio_range=(0.05, 0.14),
        backend='pillow'),
    dict(type='Albumentations', transforms=[dict(type='HorizontalFlip', p=0.5)]),
    dict(type='Albumentations', transforms=[dict(type='Affine', rotate=[0, 360], p=1)]),

    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
            dict(type='RandomBrightnessContrast', brightness_limit=0.3, contrast_limit=0.3, p=1),
            dict(type='RandomGamma', gamma_limit=(83, 125), p=1),
            dict(type='CLAHE', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
                dict(type='Sharpen', alpha=(0.1, 1.0), lightness=(0.5, 1.0), p=1),
                dict(type='MotionBlur', blur_limit=(3, 31), p=1),
                dict(type='Defocus', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
                dict(type='GridDistortion', distort_limit=(-0.3, 0.3), p=1),
                dict(type='OpticalDistortion', distort_limit=(0, 0.75), p=1),
                dict(type='ElasticTransform', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[
        dict(type='OneOf', transforms=[
            dict(type='SaltAndPepper', amount=(0.0, 0.02), salt_vs_pepper=(0.5, 0.5), p=1),
            dict(type='GaussNoise', p=1),
            dict(type='ShotNoise', p=1),
        ]),
    ]),
    dict(type='Albumentations', transforms=[dict(type='ToGray')]),

    dict(type='Albumentations', transforms=[dict(type='Solarize', p=0.5)]),
]
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiView',
        num_views=num_crops,
        transforms=[view_pipeline1, view_pipeline2]),
    dict(type='PackInputs')
]

train_dataloader = dict(
    batch_size=1024,
    num_workers=16,
    sampler=dict(type='DefaultSampler', shuffle=True),
    collate_fn=dict(type='default_collate'),
    dataset=dict(
        type='CustomDataset',
        ann_file='',
        data_prefix='',
        pipeline=train_pipeline))

# learning policy
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=200,
        eta_min=6e-4,
        by_epoch=True,
        begin=0,
        end=200,
        convert_to_iter_based=True)
]

# runtime settings
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=200)

# runtime settings
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1))

# additional hooks
custom_hooks = [
    dict(
        type='SwAVHook',
        priority='VERY_HIGH',
        batch_size=1024,
        epoch_queue_starts=15,
        crops_for_assign=[0, 1],
        feat_dim=128,
        queue_length=3840,
        frozen_layers_cfg=dict(prototypes=5005))
]

randomness = dict(seed=0, deterministic=True)

visualizer = dict(
    type='UniversalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='WandbVisBackend'),
    ]
)