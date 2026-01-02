# Crane

**Crane: A Hierarchical Neural Sketch for Graph Stream Summarization**

This repository contains the official PyTorch implementation of Crane.

<p align="center">
  <img src="figs/design.png" width="700"/>
</p>

## Overview

Graph streams are rapidly evolving sequences of edges that convey continuously changing relationships among entities, playing a crucial role in domains such as networking, finance, and cybersecurity. Their massive scale and high dynamism make obtaining accurate statistics challenging with limited memory constraints.

Crane is a hierarchical neural sketch architecture for graph stream summarization that addresses the interference problem between frequent and infrequent items. Key features include:

- **Hierarchical Carry Mechanism**: Automatically elevates frequent items to higher memory layers, reducing interference between frequent and infrequent items within the same layer
- **Adaptive Memory Expansion**: Dynamically adds new layers once the occupancy of the top layer exceeds a threshold, enabling scalability across diverse data magnitudes
- **~10x Error Reduction**: Extensive experiments demonstrate that Crane reduces estimation error by roughly 10x compared to state-of-the-art methods

### Hierarchical Memory Architecture

<p align="center">
  <img src="figs/hierarchical-memory.png" width="600"/>
</p>

### Carry and Expansion Mechanism

<p align="center">
  <img src="figs/carry-expansion.png" width="100%"/>
</p>

## Installation

```bash
# Clone the repository
git clone https://github.com/MaxQ545/Crane.git
cd Crane

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- PyTorch 1.10+
- NumPy
- OmegaConf
- tqdm

## Project Structure

```
Crane/
├── crane/
│   ├── configs/          # Configuration files
│   ├── data/             # Dataset utilities
│   ├── eval/             # Evaluation scripts
│   ├── generators/       # Synthetic data generators
│   ├── loggging/         # Logging utilities
│   ├── loss/             # Loss functions
│   ├── models/           # Model implementations
│   ├── run/              # Training and evaluation runners
│   ├── train/            # Training utilities
│   └── utils/            # General utilities
├── scripts/              # Experiment scripts
├── figs/                 # Paper figures
└── Crane_Appendix.pdf    # Paper appendix
```

## Usage

### Training

Train Crane on edge frequency estimation task:

```bash
PYTHONPATH=${PWD} python -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir
```

Train on node degree estimation task:

```bash
PYTHONPATH=${PWD} python -m crane.run.run_train \
    --config crane/configs/degree_config.yaml \
    --workdir ./workdir
```

### Evaluation

Evaluate a trained model:

```bash
PYTHONPATH=${PWD} python -m crane.run.run_eval \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    --load-model-path /path/to/checkpoint/best_model.pth
```

### Configuration

Key hyperparameters can be overridden via command line:

```bash
PYTHONPATH=${PWD} python -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.carry_threshold=4 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64
```

## Experiments

Reproduce paper experiments using the provided scripts:

```bash
# Main accuracy experiment
bash scripts/accuracy.sh

# Robustness experiment (uniform distribution)
bash scripts/robustness.sh

# Case study: Degree query task
bash scripts/cases_studies.sh

# Hyperparameter sensitivity
bash scripts/param_memory_layer.sh
bash scripts/param_carry_threshold.sh
bash scripts/param_mini_batch.sh

# Throughput evaluation
bash scripts/throughput.sh
```

## Data Preparation

Crane expects datasets in the following format:
- Each dataset is a directory containing task subdirectories
- Each task subdirectory contains a `0.npz` file with:
  - `support_x`: Edge features (binary encoding)
  - `support_y`: Edge weights
  - `query_edge_x`, `query_edge_y`: For edge frequency queries
  - `query_node_x`, `query_node_y`: For node degree queries

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{crane2025,
  title={Crane: A Hierarchical Neural Sketch for Graph Stream Summarization},
  author={},
  journal={},
  year={2025}
}
```

## License

All rights reserved. This code is provided for review purposes only and will be released under an open-source license upon paper publication.
