#!/bin/bash
#SBATCH --partition="accelerated"
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=19
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --constraint=BEEOND

module load devel/cuda/12.4
source embryonet_edit/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8

export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

config_name="swav_resnet50_4xb1024-mcrop-coslr-800e_in1k_200e_embryonet-224px-96px"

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

for i in {1..200}
do
    srun python utils/get_backbone.py -m "work_dirs/${config_name}/epoch_${i}.pth" -d True
    srun python utils/convert_mmpretrain_resnet50_to_torchvision_backbone.py -m work_dirs/${config_name}/epoch_${i}_backbone.pth
done

srun python knn_sweep.py --path work_dirs/${config_name} --train_data_path ${train_path} --test_data_path ${val_path}


