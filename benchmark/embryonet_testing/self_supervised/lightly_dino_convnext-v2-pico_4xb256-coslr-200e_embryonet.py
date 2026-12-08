import os
import copy

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import torch
import torch.nn as nn
import timm
import torchvision
import torchvision.transforms as T
import torch.multiprocessing as mp
from PIL import Image
import albumentations as A

from lightly.data import LightlyDataset
from lightly.transforms import SimCLRTransform, utils

import sys
import wandb
import argparse

seed = 0

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
pl.seed_everything(seed, workers=True)

wandb_logger = WandbLogger(log_model=False)

from lightly.loss import DINOLoss
from lightly.models.modules import DINOProjectionHead
from lightly.models.utils import deactivate_requires_grad, update_momentum
from lightly.transforms.dino_transform import DINOTransform, DINOViewTransform
from lightly.utils.scheduler import cosine_schedule
from lightly.transforms.multi_view_transform import MultiViewTransform

### modified from lightly.transforms.dino_transform DINOTransform
class EmbryoNetDINOTransform(MultiViewTransform):

    def __init__(self, n_local_views=6):
        global_transform_0 = EmbryoNetDINOViewTransform(224, 0.4, 1.0)
        global_transform_1 = EmbryoNetDINOViewTransform(224, 0.4, 1.0)
        local_transform = EmbryoNetDINOViewTransform(96, 0.05, 0.4)
        local_transforms = [local_transform] * n_local_views
        transforms = [global_transform_0, global_transform_1]
        transforms.extend(local_transforms)
        super().__init__(transforms)

### modified from lightly.transforms.dino_transform DINOViewTransform
class EmbryoNetDINOViewTransform():

    def __init__(self, size_crops, crop_ratio_min, crop_ratio_max):
        self.transform = A.Compose([
            A.RandomResizedCrop(size=[size_crops, size_crops], scale=[crop_ratio_min, crop_ratio_max]),
            A.HorizontalFlip(p=0.5),
            A.Affine(rotate=[0, 360], p=1),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1),
                A.RandomGamma(gamma_limit=[83, 125], p=1),
                A.CLAHE(p=1),
            ]),
            A.OneOf([
                A.Sharpen(alpha=[0.1, 1.0], lightness=[0.5, 1.0], p=1),
                A.MotionBlur(blur_limit=[3, 31], p=1),
                A.Defocus(p=1),
            ]),
            A.OneOf([
                A.GridDistortion(distort_limit=[-0.3, 0.3], p=1),
                A.OpticalDistortion(distort_limit=[0, 0.75], p=1),
                A.ElasticTransform(p=1),
            ]),
            A.OneOf([
                A.SaltAndPepper(amount=[0.0, 0.02], salt_vs_pepper=[0.5, 0.5], p=1),
                A.GaussNoise(p=1),
                A.ShotNoise(p=1),
            ]),
            A.ToGray(),
            A.Solarize(p=0.5),
            A.Normalize(mean=(123.675/255, 116.28/255, 103.53/255), std=(58.395/255, 57.12/255, 57.375/255)),
            A.ToTensorV2(),
        ], seed=seed)

    def __call__(self, image):
        image = np.array(image)
        transformed = self.transform(image=image)['image']
        return transformed

class DINO(pl.LightningModule):
    def __init__(self):
        super().__init__()

        backbone = timm.create_model(
            'convnextv2_pico',
            pretrained=False,
            num_classes=0,
            global_pool='avg'
        )

        input_dim = 512

        self.student_backbone = backbone
        self.student_head = DINOProjectionHead(input_dim, batch_norm=True, freeze_last_layer=1)

        self.teacher_backbone = copy.deepcopy(backbone)
        self.teacher_head = DINOProjectionHead(input_dim, batch_norm=True)
        self.teacher_head.load_state_dict(self.student_head.state_dict())
        
        deactivate_requires_grad(self.teacher_backbone)
        deactivate_requires_grad(self.teacher_head)

        self.criterion = DINOLoss(output_dim=65536, warmup_teacher_temp=0.04, teacher_temp=0.1, warmup_teacher_temp_epochs=30)
        
    def forward_student(self, x):
        y = self.student_backbone(x).flatten(start_dim=1)
        z = self.student_head(y)
        return z
    
    def forward_teacher(self, x):
        y = self.teacher_backbone(x).flatten(start_dim=1)
        z = self.teacher_head(y)
        return z
    
    def training_step(self, batch, batch_idx):
        momentum = cosine_schedule(self.current_epoch, max_steps=200, start_value=0.996, end_value=1) 
        update_momentum(self.student_backbone, self.teacher_backbone, m=momentum)
        update_momentum(self.student_head, self.teacher_head, m=momentum)

        views = batch[0]
        views = [view.to(self.device) for view in views]
        global_views = views[:2]

        optim = self.optimizers()
        weight_decay = cosine_schedule(self.current_epoch, max_steps=200, start_value=0.04, end_value=0.4)
        for param_group in optim.param_groups:
            if param_group['weight_decay'] > 0:
                param_group['weight_decay'] = weight_decay
        
        teacher_out = [self.forward_teacher(view) for view in global_views]        
        student_out = [self.forward_student(view) for view in views]
        loss = self.criterion(teacher_out, student_out, epoch=self.current_epoch)      

        learning_rate = optim.param_groups[0]['lr']

        self.log_dict({'weight decay': weight_decay, 'learning rate': learning_rate, 'train_loss_ssl': loss})
        return loss

    def on_training_epoch_end(self):
        lr_scheduler = self.lr_schedulers()
        lr_scheduler.step()
    
    def on_after_backward(self):
        self.student_head.cancel_last_layer_gradients(current_epoch=self.current_epoch)
    
    def configure_optimizers(self):
        decay = []
        no_decay = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if len(param.shape) == 1 or name.endswith('bias') or 'norm' in name:
                no_decay.append(param)
            else:
                decay.append(param)
        
        param_groups = [{'params': decay, 'weight_decay': 0.04}, {'params': no_decay, 'weight_decay': 0.0}]

        optimizer = torch.optim.AdamW(param_groups, lr=2e-3) # lr = 0.0005 * batchsize / 256 ; default_batchsize = 1024; default_lr = 0.0005 * 1024 / 256 = 2e-3
        lr_scheduler_linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=10)
        lr_scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=190)    

        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[lr_scheduler_linear, lr_scheduler_cosine], milestones=[10],)
            
        return [optimizer], [lr_scheduler]

parser = argparse.ArgumentParser()
parser.add_argument('--data_path', '-d', type=str, required=True, help='path to model')
args = parser.parse_args()
    
model = DINO()

transform = EmbryoNetDINOTransform()

dataset_dino = LightlyDataset(input_dir=args.data_path, transform=transform)

dataloader = torch.utils.data.DataLoader(
    dataset_dino,
    batch_size=256,
    shuffle=True,
    drop_last=True,
    num_workers=4,
    pin_memory=True,
    prefetch_factor=2,
)

trainer = pl.Trainer(
    max_epochs=200, 
    num_nodes=1,
    devices=4, 
    accelerator='gpu', 
    strategy='ddp',
    precision='bf16-mixed',
    deterministic=True, 
    sync_batchnorm=True, 
    use_distributed_sampler=True, 
    logger=wandb_logger,
)

trainer.fit(model, train_dataloaders=dataloader)

torch.save(model.teacher_backbone.state_dict(), 'work_dirs/lightly_dino_convnext-v2-pico_4xb256-coslr-200e_embryonet_lightly-backbone.pth')

wandb.finish()