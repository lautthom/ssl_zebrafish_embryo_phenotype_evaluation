#!/bin/bash
#SBATCH --partition="accelerated-h200"
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=19
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4

module load devel/cuda/12.4
source embryonet_edit/bin/activate
export CUBLAS_WORKSPACE_CONFIG=:4096:8

export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

folder_name="embryonet_testing/pretraining"
config_name="swav_resnet50_4xb1024-mcrop-coslr-800e_in1k-224px-96px"

rsync -a $DATASETS/imagenet-2012/original/imagenet-raw/imagenet_object_localization_patched2019.tar.gz $TMPDIR
echo "In1k copied"
mkdir $TMPDIR/imagenet-val
rsync -a imagenet-val.zip $TMPDIR/imagenet-val
echo "val copied"
workspace="$(pwd)"
cd $TMPDIR
tar -xf imagenet_object_localization_patched2019.tar.gz
echo "In1k unzipped"
cd imagenet-val
unzip -o -q imagenet-val.zip
echo "val unzipped"
cd ${workspace}

data_path="${TMPDIR}/ILSVRC/Data/CLS-LOC"
val_path="${TMPDIR}/imagenet-val"

command=(--resume --amp --cfg-options train_dataloader.dataset.data_root=$data_path)

srun python mmpretrain/tools/train.py mmpretrain/configs/${folder_name}/${config_name}.py --launcher="slurm" "${command[@]}"
