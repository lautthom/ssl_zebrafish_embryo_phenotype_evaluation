#!/bin/bash
#SBATCH --partition="accelerated-h200"
#SBATCH --time=2-00:00:00
#SBATCH --nodes=2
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

folder_name="embryonet_testing/self_supervised"
config_name="swav_convnext-v2-pico_8xb512-mcrop-coslr-200e_embryonet-224px-96px"
arch="convnext-v2-pico"

workspace="$(pwd)"

data="data"
date
ODFSDIR=/mnt/odfs/$SLURM_JOBID/stripe_1
train_path="${ODFSDIR}/${data}/1split_25h_26h/train"
val_path="${ODFSDIR}/${data}/1split_25h_26h/val"
test_path="${ODFSDIR}/${data}/26_test"
mkdir -p ${train_path}
mkdir ${val_path}
mkdir ${test_path}

cd ${data}/1split_25h_26h/train 
ls | xargs -P10 -I% rsync -a % ${train_path}
cd ../../1split_25h_26h/val
ls | xargs -P10 -I% rsync -a % ${val_path}
cd ../../26_test
ls | xargs -P10 -I% rsync -a % ${test_path}
date
cd ../..

command=(--amp --cfg-options train_dataloader.dataset.data_root=$train_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/${config_name}.py --launcher="slurm" "${command[@]}"

srun python utils/get_backbone.py -m "work_dirs/${config_name}/epoch_200.pth"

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

srun python utils/convert_mmpretrain_convnext-v2-pico_to_timm.py -m work_dirs/${config_name}_backbone.pth

srun python third_party/eval_knn.py --pretrained_weights work_dirs/${config_name}_timm_backbone.pth --arch ${arch} --train_data_path ${train_path} --test_data_path ${test_path}


