#!/bin/bash
# HPC Shell script for multi-node distributed training
# Optimized for Custom 7B parameter models on A100/H100 clusters

export NUM_NODES=4
export GPUS_PER_NODE=8
export MASTER_ADDR="10.0.0.1"
export MASTER_PORT=29500

echo "Starting distributed pre-training and continuous alignment protocol..."

torchrun \
    --nproc_per_node=$GPUS_PER_NODE \
    --nnodes=$NUM_NODES \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    train_7b_domain.py \
    --batch_size 32 \
    --gradient_accumulation_steps 4 \
    --use_memory_efficient_attention True \
    --checkpoint_dir /fsx/checkpoints/

echo "Training iteration launched across $NUM_NODES nodes."
