#!/bin/bash
# Carry Threshold Hyperparameter Experiment
# Test different carry_threshold values with fixed embedding_dim=64 and memory_layer=4

# carry_threshold=2
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.carry_threshold=2 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    eval.model_device=cuda:0

# carry_threshold=4
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.carry_threshold=4 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    eval.model_device=cuda:0

# carry_threshold=8
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.carry_threshold=8 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    eval.model_device=cuda:0

# carry_threshold=16
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.carry_threshold=16 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    eval.model_device=cuda:0

# carry_threshold=32
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.carry_threshold=32 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    eval.model_device=cuda:0

echo "All carry threshold experiments completed."
