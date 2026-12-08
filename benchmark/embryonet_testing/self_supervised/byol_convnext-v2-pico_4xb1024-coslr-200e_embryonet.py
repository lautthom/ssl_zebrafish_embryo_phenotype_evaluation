_base_ = [
    '../../_base_/datasets/imagenet_bs32_byol.py',
    '../../_base_/schedules/imagenet_lars_coslr_200e.py',
    '../../_base_/default_runtime.py',
]

# model settings
model = dict(
    type='BYOL',
    base_momentum=0.01,
    backbone=dict(
        type='ConvNeXt',
        arch='pico',
        drop_path_rate=0.1,
        layer_scale_init_value=0.,
        use_grn=True),
    neck=dict(
        type='NonLinearNeck',
        in_channels=512,
        hid_channels=4096,
        out_channels=256,
        num_layers=2,
        with_bias=True,
        with_last_bn=False,
        with_avg_pool=False),
    head=dict(
        type='LatentPredictHead',
        predictor=dict(
            type='NonLinearNeck',
            in_channels=256,
            hid_channels=4096,
            out_channels=256,
            num_layers=2,
            with_bias=True,
            with_last_bn=False,
            with_avg_pool=False),
        loss=dict(type='CosineSimilarityLoss')),
)

# optimizer
optimizer = dict(type='LARS', lr=4.8, momentum=0.9, weight_decay=1e-6)
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=optimizer,
    paramwise_cfg=dict(
        custom_keys={
            'bn': dict(decay_mult=0, lars_exclude=True),
            'bias': dict(decay_mult=0, lars_exclude=True),
            # bn layer in ResNet block downsample module
            'downsample.1': dict(decay_mult=0, lars_exclude=True),
        }),
)

view_pipeline = [  
    dict(type='Albumentations', transforms=[dict(type='RandomCropFromBorders', p=0.5)]),
    dict(type='Albumentations', transforms=[dict(type='Resize', height=224, width=224)]),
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
    dict(type='MultiView', num_views=2, transforms=[view_pipeline]),
    dict(type='PackInputs')
]

train_dataloader = dict(
    num_workers=16,
    batch_size=1024,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        ann_file='',
        data_prefix='',
        with_label=True,
        pipeline=train_pipeline,
    )
)

# runtime settings
default_hooks = dict(
    # only keeps the latest 3 checkpoints
    checkpoint=dict(type='CheckpointHook', interval=10, max_keep_ckpts=3))

randomness = dict(seed=0, deterministic=True)

visualizer = dict(
    type='UniversalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='WandbVisBackend'),
    ]
)