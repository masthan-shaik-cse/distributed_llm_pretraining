# Distributed LLM Pre-training & Alignment

This repository contains the multi-node pre-training protocols for a custom 7B parameter text model optimized for structured reasoning workloads.

## Features
- **Custom Attention Modifications (`models/custom_attention.py`)**: Implements memory-efficient attention patterns capable of processing significantly extended context boundaries without OOM errors.
- **Dynamic Memory Orchestration (`utils/memory_monitor.py`)**: A failsafe layer to prevent saturation faults during extreme context scaling.
- **HPC Launch Protocols (`scripts/multi_node_train.sh`)**: Slurm-compatible torchrun configurations for distributed multi-GPU clusters.

## Usage
Ensure you have Slurm and PyTorch installed on your A100/H100 cluster.
Execute the job script:
```bash
sbatch scripts/multi_node_train.sh
```
