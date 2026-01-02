#!/bin/bash
# Micro Batch Size Hyperparameter Experiment
# Test different micro_batch_size values with fixed embedding_dim=64, memory_layer=4, carry_threshold=4

# micro_batch_size=1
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
    train.micro_batch_size=1 \
    eval.micro_batch_size=1 \
    eval.model_device=cuda:0

# micro_batch_size=2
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
    train.micro_batch_size=2 \
    eval.micro_batch_size=2 \
    eval.model_device=cuda:0

# micro_batch_size=4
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
    train.micro_batch_size=4 \
    eval.micro_batch_size=4 \
    eval.model_device=cuda:0

# micro_batch_size=8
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
    train.micro_batch_size=8 \
    eval.micro_batch_size=8 \
    eval.model_device=cuda:0

# micro_batch_size=16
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
    train.micro_batch_size=16 \
    eval.micro_batch_size=16 \
    eval.model_device=cuda:0

echo "All micro batch size experiments completed."
