#!/bin/bash
# Memory Layer Hyperparameter Experiment
# Test different memory_layer configurations with fixed total memory budget
# Memory budget is kept constant by adjusting embedding_dim accordingly

# memory_layer=1, embedding_dim=128 (128*128*1 = 16384)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=1 \
    model.source_embedding_dim=128 \
    model.dest_embedding_dim=128 \
    model.source_hidden_dim=64 \
    model.dest_hidden_dim=64 \
    eval.model_device=cuda:0

# memory_layer=2, embedding_dim=90 (90*90*2 = 16200)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=2 \
    model.source_embedding_dim=90 \
    model.dest_embedding_dim=90 \
    model.source_hidden_dim=45 \
    model.dest_hidden_dim=45 \
    eval.model_device=cuda:0

# memory_layer=4, embedding_dim=64 (64*64*4 = 16384)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=4 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    eval.model_device=cuda:0

# memory_layer=8, embedding_dim=45 (45*45*8 = 16200)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=8 \
    model.source_embedding_dim=45 \
    model.dest_embedding_dim=45 \
    model.source_hidden_dim=22 \
    model.dest_hidden_dim=22 \
    eval.model_device=cuda:0

# memory_layer=16, embedding_dim=32 (32*32*16 = 16384)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=16 \
    model.source_embedding_dim=32 \
    model.dest_embedding_dim=32 \
    model.source_hidden_dim=16 \
    model.dest_hidden_dim=16 \
    eval.model_device=cuda:0

# memory_layer=32, embedding_dim=22 (22*22*32 = 15488)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=32 \
    model.source_embedding_dim=22 \
    model.dest_embedding_dim=22 \
    model.source_hidden_dim=11 \
    model.dest_hidden_dim=11 \
    eval.model_device=cuda:0

# memory_layer=64, embedding_dim=16 (16*16*64 = 16384)
PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.memory_layer=64 \
    model.source_embedding_dim=16 \
    model.dest_embedding_dim=16 \
    model.source_hidden_dim=8 \
    model.dest_hidden_dim=8 \
    eval.model_device=cuda:0

echo "All memory layer experiments completed."
