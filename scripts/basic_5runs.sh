#!/bin/bash
# Run Basic (Edge Frequency) task 5 times with different seeds

SEEDS=(42 123 456 789 1024)

for i in "${!SEEDS[@]}"; do
    seed=${SEEDS[$i]}
    echo "====== Run $((i+1))/5, seed=${seed} ======"
    PYTHONPATH=${PWD} python3 -u -m crane.run.run_train \
        --config crane/configs/basic_config.yaml \
        --workdir ./workdir \
        -- \
        device=cuda:0 \
        seed=${seed}
    echo "====== Run $((i+1))/5 done ======"
done
