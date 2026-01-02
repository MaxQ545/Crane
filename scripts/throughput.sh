#!/bin/bash
# Throughput Experiment
# Evaluate model throughput with different micro_batch_size settings on GPU and CPU
# Usage: Set MODEL_PATH to your trained model checkpoint before running

MODEL_PATH="${MODEL_PATH:-./workdir/logs/best_model.pth}"
DATASET_PATH="${DATASET_PATH:-../Datasets/ForCrane/Lkml}"

echo "Using model: ${MODEL_PATH}"
echo "Using dataset: ${DATASET_PATH}"

# GPU Throughput Tests
echo "=== GPU Throughput Tests ==="

for BATCH_SIZE in 1 4 16 64 256 1024 4096; do
    echo "Testing micro_batch_size=${BATCH_SIZE} on GPU..."
    PYTHONPATH=${PWD} python -u -m crane.run.run_eval \
        --config crane/configs/basic_config.yaml \
        --workdir ./workdir \
        --load-model-path "${MODEL_PATH}" \
        -- \
        model.memory_layer=4 \
        model.carry_threshold=4 \
        model.source_embedding_dim=64 \
        model.dest_embedding_dim=64 \
        eval.micro_batch_size=${BATCH_SIZE} \
        "eval.dataset_path_list=[\"${DATASET_PATH}\"]" \
        eval.model_device=cuda:0
done

# CPU Throughput Tests
echo "=== CPU Throughput Tests ==="

for BATCH_SIZE in 1 4 16 64 256 1024 4096; do
    echo "Testing micro_batch_size=${BATCH_SIZE} on CPU..."
    PYTHONPATH=${PWD} python -u -m crane.run.run_eval \
        --config crane/configs/basic_config.yaml \
        --workdir ./workdir \
        --load-model-path "${MODEL_PATH}" \
        -- \
        model.memory_layer=4 \
        model.carry_threshold=4 \
        model.source_embedding_dim=64 \
        model.dest_embedding_dim=64 \
        eval.micro_batch_size=${BATCH_SIZE} \
        "eval.dataset_path_list=[\"${DATASET_PATH}\"]" \
        eval.model_device=cpu
done

echo "All throughput experiments completed."
