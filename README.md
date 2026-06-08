# Enterprise Distributed Pre-Training Orchestrator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Alignment: Representation Engineering](https://img.shields.io/badge/Alignment-Activation_Steering-green.svg)](#)

An enterprise-grade, highly containerized High-Performance Computing (HPC) framework for the distributed pre-training of Large Language Models. This architecture implements foundational **Mechanistic Alignment** at the representation layer, orchestrated across distributed compute nodes.

Traditional alignment methodologies (e.g., RLHF, DPO) rely on post-hoc probabilistic tuning. This architecture introduces **Representation Engineering**, leveraging dynamic forward-hook injections directly into the Transformer's residual stream to mathematically enforce honest and safe latent representations during the pre-training phase.

## Distributed Architectural Modules

### 1. Activation Steering (`src/distributed_alignment/alignment/activation_steerer.py`)
Intercepts the hidden states within the custom attention mechanism. By dynamically projecting calculated "steering vectors" into the residual stream, the model is mathematically pushed away from deceptive or misaligned regions of the latent space during both pre-training and inference.

### 2. Mechanistic Interpretability Analyzer (`src/distributed_alignment/interpretability/attention_analyzer.py`)
A real-time diagnostic framework that continuously computes the Shannon entropy of attention distributions across the computing cluster. This identifies the emergence of induction heads and maps potential deceptive alignment circuits before they crystallize in the weights.

### 3. Constitutional Data Filtering (`src/distributed_alignment/data/constitutional_filter.py`)
A highly parallelized preprocessing pipeline. Prior to ingestion, a proxy reward model evaluates the token distribution of the corpus, mathematically dropping subsets that violate the alignment constraints defined by the enterprise constitution.

## System Topology

```mermaid
graph TD
    A[Unfiltered Corpus] --> B(Constitutional Data Filter)
    B -->|Scrubbed Data| C[Distributed HPC DataLoader]
    C --> D{Custom Attention Block}
    
    D --> E(Hidden States)
    E --> F{Activation Steerer}
    F -->|Injected Steering Vector| G[Aligned Residual Stream]
    G --> H[Next Layer / Output]
    
    D -.->|Attention Probabilities| I[Mechanistic Analyzer]
    I -.->|Entropy Diagnostics| J(Interpretability Audit Log)
```

## Enterprise Build and Deployment

This package adheres to strict enterprise Python standards and is fully Dockerized for massive HPC Slurm cluster deployment (DeepSpeed/FSDP ready).

### Containerized HPC Orchestration
```bash
docker-compose build
docker-compose up -d
```

### Local Module Orchestration
The primary entrypoint facilitates the execution of individual alignment verification modules:
```bash
python src/distributed_alignment/main.py --run_all
```

**Individual Execution Modules:**
- `--launch_constitutional_filter`: Execute the HPC Data Scrubbing Pipeline.
- `--run_activation_steering`: Execute the Representation Engineering Latent Injection.
- `--execute_mechanistic_analysis`: Audit the Attention Entropy for Deceptive Circuits.

## Alignment Philosophy
The next frontier of AI Safety is not behavioral fine-tuning, but mechanistic guarantees. By integrating Activation Steering and Interpretability diagnostics directly into a distributed, containerized pre-training orchestrator, this framework provides a verifiable foundation for inherently aligned artificial intelligence.
