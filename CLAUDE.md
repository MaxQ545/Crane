# Crane - Project Conventions for AI Agents

This document defines **binding conventions** for any AI agent modifying this codebase. All changes must conform to these rules. Do not create standalone one-off scripts or bypass the established architecture.

## Project Overview

Crane is a hierarchical neural sketch for graph stream summarization, built on PyTorch. It uses a carry-and-expansion mechanism to separate frequent from infrequent items across memory layers.

- **Core package**: `crane/` (all source code lives here)
- **Experiment scripts**: `scripts/` (bash wrappers only)
- **Config files**: `crane/configs/` (OmegaConf YAML)

## Directory Structure & Module Responsibilities

```
crane/
├── models/        # Model classes (Crane, CraneForDegree) and build_model() factory
├── train/         # Training loop, optimizer/scheduler/dataset builders
├── eval/          # Evaluation on real datasets (evaluate_on_real_data)
├── data/          # Dataset classes (SketchDataset, MiniDataset)
├── generators/    # Synthetic data generators (DenseGenerator, SparseGenerator) and build_generator() factory
├── loss/          # Loss functions (static + dynamic) and build_loss_fn() factory
├── loggging/      # MetricLogger for metric tracking (note: triple 'g' in directory name)
├── utils/         # setup_logger, make_time_directories, load_merged_cfg, set_seed
├── run/           # Entry points: run_train.py, run_eval.py
├── configs/       # YAML config files (basic_config.yaml, degree_config.yaml)
scripts/           # Bash experiment scripts (accuracy.sh, robustness.sh, etc.)
```

**Rule**: All new functionality MUST go into the appropriate module above. Never create standalone Python scripts in the project root or elsewhere.

## Core Architecture Patterns

### Factory Pattern

New components are instantiated via factory functions, not directly. When adding a new model, generator, or loss function, register it in the appropriate factory:

| Factory | Location | Dispatches on |
|---------|----------|---------------|
| `build_model(cfg)` | `crane/models/__init__.py` | `cfg.name` |
| `build_generator(cfg, task_type)` | `crane/generators/__init__.py` | `cfg.name` |
| `build_loss_fn(loss_fn)` | `crane/loss/__init__.py` | string name |
| `build_optimizer(optimizer, lr, model)` | `crane/train/train.py` | string name |
| `build_scheduler(scheduler, cfg, optimizer)` | `crane/train/train.py` | string name |

To add a new component:
1. Implement the class in the appropriate submodule
2. Import it in the submodule's `__init__.py`
3. Add a branch to the corresponding `build_*()` factory function

### Config-Driven Design

All hyperparameters are managed through OmegaConf YAML configs in `crane/configs/`. The merge order is:

1. Base YAML file (`--config`)
2. Known CLI args (`--workdir`, `--load-model-path`)
3. Dotlist overrides (after `--` separator, e.g., `model.memory_layer=4`)

**Rule**: Never hardcode hyperparameters in source code. Add them to the config YAML and reference via `cfg`.

### Entry Points

The only entry points are in `crane/run/`:

- **Training**: `python -m crane.run.run_train --config <yaml> --workdir <dir> -- <overrides>`
- **Evaluation**: `python -m crane.run.run_eval --config <yaml> --workdir <dir> --load-model-path <path> -- <overrides>`

**Rule**: Always invoke via `python -m crane.run.<script>`, never as standalone scripts.

## Coding Conventions

- **Classes**: `CamelCase` (e.g., `Crane`, `DenseGenerator`, `MetricLogger`)
- **Functions/variables/config keys**: `snake_case` (e.g., `build_model`, `carry_threshold`)
- **Imports**: Absolute imports from the package root (e.g., `from crane.models import build_model`)
- **Public API exposure**: Each submodule's `__init__.py` re-exports its public symbols
- **Logging**: Always use `logging.getLogger("crane")` — never `print()` for operational output
- **Comments**: Minimize comments in code. When a comment is truly necessary, write it in English. Let the code be self-explanatory through clear naming and structure.
- **No try blocks**: Never use `try`/`except` blocks or other error-swallowing patterns that can hide bugs. Let exceptions propagate naturally so issues are immediately visible.
- **CUDA first**: Always default to running on CUDA. Use `device: cuda` in configs and only fall back to CPU when explicitly requested.

## Configuration Management

Config structure (see `crane/configs/basic_config.yaml` for reference):

```yaml
workdir: "./workdir"
device: cuda
loss_fn: MAELoss
task_type: Basic
seed: 42
model:
  name: Crane
  # ... model hyperparameters
generator:
  name: DenseGenerator
  # ... generator hyperparameters
train:
  lr: 1e-3
  num_epoch: 50
  optimizer: AdamW
  scheduler: CosineAnnealingLR
  # ... training hyperparameters
eval:
  dataset_path_list: [...]
  # ... evaluation hyperparameters
output:
  log_dir: "logs"
  source_code_dir: "./crane"
```

**Rule**: When adding new hyperparameters, add them to the YAML config with sensible defaults.

## Experiment & Script Conventions

Experiment scripts in `scripts/` are **bash wrappers only**. They must follow this pattern:

```bash
#!/bin/bash
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    <additional overrides>
```

Key elements:
- `PYTHONPATH=${PWD}` to ensure package resolution
- `python -u -m crane.run.<entry_point>` for module invocation
- `--` separator before dotlist overrides
- Override format: `section.key=value`

**Rule**: New experiments = new bash scripts in `scripts/`. Never create one-off Python scripts.

## Output & Logging

- **Timestamped output dirs**: Use `make_time_directories()` which creates `<base>/<YYYY-MM-DD>/<HH-MM-SS>/` structure
- **Metric tracking**: Use `MetricLogger` — writes `train_metric.csv` and `final_metric.csv`
- **Checkpoints**: Saved to `checkpoint/` subdirectory within the log dir
  - `best_model.pth` — best validation loss
  - `checkpoint_<epoch>.pth` — periodic saves
- **Config snapshot**: `config.yaml` saved alongside logs for reproducibility
- **Source code snapshot**: Source code copied into log dir via `MetricLogger`

## Common Commands

```bash
# Train on edge frequency estimation (default task)
PYTHONPATH=${PWD} python -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir

# Train on node degree estimation
PYTHONPATH=${PWD} python -m crane.run.run_train \
    --config crane/configs/degree_config.yaml \
    --workdir ./workdir

# Evaluate a trained model
PYTHONPATH=${PWD} python -m crane.run.run_eval \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    --load-model-path ./workdir/logs/<date>/<time>/checkpoint/best_model.pth

# Run paper experiments
bash scripts/accuracy.sh
bash scripts/robustness.sh
bash scripts/cases_studies.sh
bash scripts/param_memory_layer.sh
bash scripts/param_carry_threshold.sh
bash scripts/param_mini_batch.sh
bash scripts/throughput.sh
```
