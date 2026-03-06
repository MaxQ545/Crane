import os
import csv
import sys
from collections import defaultdict

import numpy as np


def find_basic_run_dirs(base_dir):
    """Find all Basic task run directories sorted by time."""
    run_dirs = []
    for date_dir in sorted(os.listdir(base_dir)):
        date_path = os.path.join(base_dir, date_dir)
        if not os.path.isdir(date_path):
            continue
        for time_dir in sorted(os.listdir(date_path)):
            time_path = os.path.join(date_path, time_dir)
            config_path = os.path.join(time_path, "config.yaml")
            final_path = os.path.join(time_path, "final_metric.csv")
            if not os.path.isfile(config_path) or not os.path.isfile(final_path):
                continue
            with open(config_path) as f:
                content = f.read()
            if "task_type: Basic" in content and "loss_fn: MAELoss" in content:
                if os.path.getsize(final_path) > 100:
                    run_dirs.append(time_path)
    return run_dirs


def parse_final_metric(csv_path):
    """Parse final_metric.csv, return dict of (dataset, task) -> mape."""
    results = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["dataset"], row["task"])
            results[key] = float(row["mape"])
    return results


def main():
    base_dir = sys.argv[1] if len(sys.argv) > 1 else "./workdir/logs"

    run_dirs = find_basic_run_dirs(base_dir)
    print(f"Found {len(run_dirs)} Basic task runs:")
    for d in run_dirs:
        print(f"  {d}")

    if len(run_dirs) < 2:
        print("Need at least 2 runs to compute mean/std.")
        return

    all_results = []
    for run_dir in run_dirs:
        final_path = os.path.join(run_dir, "final_metric.csv")
        results = parse_final_metric(final_path)
        all_results.append(results)

    all_keys = set()
    for r in all_results:
        all_keys.update(r.keys())

    grouped = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        for (dataset, task), mape in r.items():
            grouped[dataset][task].append(mape)

    print(f"\n{'='*80}")
    print(f"ARE (Average Relative Error / MAPE) across {len(run_dirs)} runs")
    print(f"{'='*80}")

    datasets = sorted(grouped.keys())
    for dataset in datasets:
        print(f"\n--- {dataset} ---")
        tasks = sorted(grouped[dataset].keys())
        dataset_all_values = []
        for task in tasks:
            values = grouped[dataset][task]
            mean = np.mean(values)
            std = np.std(values, ddof=1) if len(values) > 1 else 0.0
            print(f"  {task:40s}  ARE = {mean:.6f} ± {std:.6f}  (n={len(values)}, values={[f'{v:.6f}' for v in values]})")
            dataset_all_values.extend(values)
        if dataset_all_values:
            print(f"  {'[Dataset Average]':40s}  ARE = {np.mean(dataset_all_values):.6f} ± {np.std(dataset_all_values, ddof=1):.6f}")

    print(f"\n{'='*80}")
    print("Overall summary per dataset:")
    print(f"{'='*80}")
    print(f"  {'Dataset':20s} {'Mean ARE':>12s} {'Std ARE':>12s} {'n_runs':>8s}")
    print(f"  {'-'*52}")
    all_values = []
    for dataset in datasets:
        tasks = grouped[dataset]
        per_run_avg = []
        for i in range(len(run_dirs)):
            run_values = [tasks[t][i] for t in tasks if i < len(tasks[t])]
            if run_values:
                per_run_avg.append(np.mean(run_values))
        mean = np.mean(per_run_avg)
        std = np.std(per_run_avg, ddof=1) if len(per_run_avg) > 1 else 0.0
        print(f"  {dataset:20s} {mean:12.6f} {std:12.6f} {len(per_run_avg):8d}")
        all_values.extend(per_run_avg)
    if all_values:
        print(f"  {'-'*52}")
        print(f"  {'Overall':20s} {np.mean(all_values):12.6f} {np.std(all_values, ddof=1):12.6f} {len(all_values):8d}")


if __name__ == "__main__":
    main()
