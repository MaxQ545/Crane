#!/bin/bash
# Case Studies: Degree Query Task
# Train and evaluate Crane on node degree estimation task

PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/degree_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.memory_layer=4 \
    model.carry_threshold=4 \
    eval.model_device=cuda:0
