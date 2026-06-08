#!/bin/bash
#SBATCH --job-name=align_pretrain_7B
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=8
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --partition=a100_cluster

echo "Initializing Enterprise Distributed Alignment Pre-training..."
echo "Nodes allocated: $SLURM_JOB_NUM_NODES"

# High-Performance NCCL Environment Tuning
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0

# Master Node Discovery
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=12345
export MASTER_ADDR
export MASTER_PORT

echo "Master node is $MASTER_ADDR"

# Launch DeepSpeed ZeRO-3 Engine
# Note: In production, deepspeed requires a JSON config file for ZeRO stage 3 parameters.
srun deepspeed --num_nodes=$SLURM_JOB_NUM_NODES --num_gpus=8 \
    --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
    src/distributed_alignment/main.py \
    --deepspeed_config config/ds_zero3_config.json \
    --model_name custom_7B \
    --apply_activation_steering True \
    --log_mechanistic_interpretability True
