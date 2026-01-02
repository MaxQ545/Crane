#!/bin/bash
# Robustness Experiment
# Train with uniform frequency distribution (zipf_param=0) to test robustness

PYTHONPATH=${PWD} python -u -m crane.run.run_train \
    --config crane/configs/basic_config.yaml \
    --workdir ./workdir \
    -- \
    device=cuda:0 \
    model.source_hidden_dim=32 \
    model.dest_hidden_dim=32 \
    model.source_embedding_dim=64 \
    model.dest_embedding_dim=64 \
    model.memory_layer=4 \
    model.carry_threshold=4 \
    generator.zipf_param_lower=0 \
    generator.zipf_param_upper=0 \
    generator.item_lower=200 \
    generator.item_upper=600000 \
    eval.model_device=cuda:0
