"""
One-off script: split query data in each task directory into
finetune_train.npz (10% queries) and finetune_test.npz (90% queries).

Support data and query_edge data are copied unchanged to both files.
Run once, then delete this script.

Usage:
    python scripts/split_query_data.py
"""

import os
import numpy as np


DATASET_ROOT = "../Datasets/ForCrane"
TRAIN_RATIO = 0.1
SEED = 42

QUERY_KEY_PAIRS = [
    ("query_node_x", "query_node_y"),
    ("query_exist_x", "query_exist_y"),
]

COPY_KEYS = [
    "support_x",
    "support_y",
    "query_edge_x",
    "query_edge_y",
]


def split_task(npz_path, rng):
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}

    train_arrays = {}
    test_arrays = {}

    for key in COPY_KEYS:
        if key in arrays:
            train_arrays[key] = arrays[key]
            test_arrays[key] = arrays[key]

    for x_key, y_key in QUERY_KEY_PAIRS:
        if x_key not in arrays:
            continue
        x = arrays[x_key]
        y = arrays[y_key]
        n = len(x)
        indices = rng.permutation(n)
        split = max(1, int(n * TRAIN_RATIO))
        train_idx = indices[:split]
        test_idx = indices[split:]

        train_arrays[x_key] = x[train_idx]
        train_arrays[y_key] = y[train_idx]
        test_arrays[x_key] = x[test_idx]
        test_arrays[y_key] = y[test_idx]

    task_dir = os.path.dirname(npz_path)
    train_path = os.path.join(task_dir, "finetune_train.npz")
    test_path = os.path.join(task_dir, "finetune_test.npz")
    np.savez(train_path, **train_arrays)
    np.savez(test_path, **test_arrays)
    return train_path, test_path


def main():
    rng = np.random.default_rng(SEED)

    datasets = sorted(
        d for d in os.listdir(DATASET_ROOT)
        if os.path.isdir(os.path.join(DATASET_ROOT, d))
    )
    print(f"Found {len(datasets)} datasets under {DATASET_ROOT}")

    for ds_name in datasets:
        ds_path = os.path.join(DATASET_ROOT, ds_name)
        task_dirs = sorted(
            d for d in os.listdir(ds_path)
            if os.path.isdir(os.path.join(ds_path, d))
        )
        count = 0
        for task_dir in task_dirs:
            npz_path = os.path.join(ds_path, task_dir, "0.npz")
            if not os.path.isfile(npz_path):
                continue
            split_task(npz_path, rng)
            count += 1
        print(f"  {ds_name}: split {count} tasks")

    print("Done.")


if __name__ == "__main__":
    main()
