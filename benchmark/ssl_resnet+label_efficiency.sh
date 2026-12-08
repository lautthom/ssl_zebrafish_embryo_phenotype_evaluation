#!/bin/bash
#SBATCH --partition="normal"
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=19
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --constraint=BEEOND

module load devel/cuda/12.4
source embryonet_edit/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8

export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

folder_name="embryonet_testing/pretraining"
config_name="swav_resnet50_4xb1024-mcrop-coslr-800e_embryonet-224px-96px_0.75lr"
arch="resnet50"

workspace="$(pwd)"

data="data"
date
ODFSDIR=/mnt/odfs/$SLURM_JOBID/stripe_1
train_path="${ODFSDIR}/${data}/1split_25h_26h/train"
val_path="${ODFSDIR}/${data}/1split_25h_26h/val"
train_path_0_5="${ODFSDIR}/${data}/0.5split_25h_26h/train"
val_path_0_5="${ODFSDIR}/${data}/0.5split_25h_26h/val"
train_path_0_2="${ODFSDIR}/${data}/0.2split_25h_26h/train"
val_path_0_2="${ODFSDIR}/${data}/0.2split_25h_26h/val"
train_path_0_1="${ODFSDIR}/${data}/0.1split_25h_26h/train"
val_path_0_1="${ODFSDIR}/${data}/0.1split_25h_26h/val"
train_path_0_05="${ODFSDIR}/${data}/0.05split_25h_26h/train"
val_path_0_05="${ODFSDIR}/${data}/0.05split_25h_26h/val"
test_path="${ODFSDIR}/${data}/26_test"
mkdir -p ${train_path}
mkdir ${val_path}
mkdir -p ${train_path_0_5}
mkdir ${val_path_0_5}
mkdir -p ${train_path_0_2}
mkdir ${val_path_0_2}
mkdir -p ${train_path_0_1}
mkdir ${val_path_0_1}
mkdir -p ${train_path_0_05}
mkdir ${val_path_0_05}
mkdir ${test_path}

cd ${data}/1split_25h_26h/train 
ls | xargs -P10 -I% rsync -a % ${train_path}
cd ../../1split_25h_26h/val
ls | xargs -P10 -I% rsync -a % ${val_path}
cd ../../0.5split_25h_26h/train
ls | xargs -P10 -I% rsync -a % ${train_path_0_5}
cd ../../0.5split_25h_26h/val
ls | xargs -P10 -I% rsync -a % ${val_path_0_5}
cd ../../0.2split_25h_26h/train
ls | xargs -P10 -I% rsync -a % ${train_path_0_2}
cd ../../0.2split_25h_26h/val
ls | xargs -P10 -I% rsync -a % ${val_path_0_2}
cd ../../0.1split_25h_26h/train
ls | xargs -P10 -I% rsync -a % ${train_path_0_1}
cd ../../0.1split_25h_26h/val
ls | xargs -P10 -I% rsync -a % ${val_path_0_1}
cd ../../0.05split_25h_26h/train
ls | xargs -P10 -I% rsync -a % ${train_path_0_05}
cd ../../0.05split_25h_26h/val
ls | xargs -P10 -I% rsync -a % ${val_path_0_05}
cd ../../26_test
ls | xargs -P10 -I% rsync -a % ${test_path}
date
cd ../..

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/${config_name}.py --launcher="slurm" "${command[@]}"

srun python utils/get_backbone.py -m "work_dirs/${config_name}/epoch_800.pth"

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path val_dataloader.dataset.data_root=$val_path test_dataloader.dataset.data_root=$test_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/lincls_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/lincls_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/lincls_${config_name}.py work_dirs/lincls_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/mlp_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/mlp_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/mlp_${config_name}.py work_dirs/mlp_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"

srun python utils/convert_mmpretrain_${arch}_to_torchvision_backbone.py -m work_dirs/${config_name}_backbone.pth

srun python third_party/eval_knn.py --pretrained_weights work_dirs/${config_name}_backbone_torchvision.pth --arch ${arch} --train_data_path ${train_path} --test_data_path ${test_path}

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path_0_05 val_dataloader.dataset.data_root=$val_path_0_05 test_dataloader.dataset.data_root=$test_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/ft0.05_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/ft0.05_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/ft0.05_${config_name}.py work_dirs/ft0.05_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path_0_1 val_dataloader.dataset.data_root=$val_path_0_1 test_dataloader.dataset.data_root=$test_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/ft0.1_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/ft0.1_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/ft0.1_${config_name}.py work_dirs/ft0.1_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path_0_2 val_dataloader.dataset.data_root=$val_path_0_2 test_dataloader.dataset.data_root=$test_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/ft0.2_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/ft0.2_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/ft0.2_${config_name}.py work_dirs/ft0.2_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path_0_5 val_dataloader.dataset.data_root=$val_path_0_5 test_dataloader.dataset.data_root=$test_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/ft0.5_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/ft0.5_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/ft0.5_${config_name}.py work_dirs/ft0.5_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path val_dataloader.dataset.data_root=$val_path test_dataloader.dataset.data_root=$test_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/ft1.0_${config_name}.py --launcher="slurm" "${command[@]}"

cd work_dirs/ft1.0_${config_name}
checkpoint=$(find . -maxdepth 1 -name "best_accuracy*")
cd ../..

srun python mmpretrain/tools/test.py mmpretrain/configs/${folder_name}/ft1.0_${config_name}.py work_dirs/ft1.0_${config_name}/${checkpoint} --launcher="slurm" "${command[@]}"





