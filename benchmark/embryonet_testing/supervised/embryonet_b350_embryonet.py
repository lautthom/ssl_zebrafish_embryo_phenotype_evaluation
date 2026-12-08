_base_ = [
    '../../_base_/models/resnet50.py', '../../_base_/datasets/imagenet_bs32.py',
    '../../_base_/schedules/imagenet_bs256.py', '../../_base_/default_runtime.py'
]

### model
model = dict(
    backbone=dict(
        depth='embryonet',
    ),
    head = dict(
        num_classes=10,
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0, class_weight=[1.164, 0.508, 0.994, 0.598, 1.111, 2.252, 1.200, 1.062, 1.650, 1.295]),
    )
)
### datasets
data_preprocessor = dict(
    num_classes=10,
)


train_pipeline = [
    dict(type='LoadImageFromFile'),
    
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

    dict(type='PackInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='PackInputs'),
]

train_dataloader = dict(
    num_workers=16,
    batch_size=350,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        ann_file='',
        data_prefix='',
        with_label=True,
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    num_workers=16,
    batch_size=350,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        ann_file='',
        data_prefix='',
        with_label=True,
        pipeline=test_pipeline,
    )
)

test_dataloader = dict(
    num_workers=16,
    batch_size=350,
    dataset=dict(
        _delete_=True,
        type='CustomDataset',
        ann_file='',
        data_prefix='',
        with_label=True,
        pipeline=test_pipeline,
    )
)

# optimizer
optim_wrapper = dict(
    optimizer=dict(_delete_=True, type='Adam', lr=0.01))

# learning policy
param_scheduler = dict(
    type='MultiStepLR', by_epoch=True, milestones=[40, 80, 120], gamma=0.1)

# train, val, test setting
train_cfg = dict(by_epoch=True, max_epochs=152, val_interval=1)

default_hooks = dict(checkpoint=dict(save_best='auto'))

### other
randomness = dict(seed=0, deterministic=True)

visualizer = dict(
    type='UniversalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='WandbVisBackend'),
    ]
)