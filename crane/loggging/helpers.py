import os
import time
import json
import logging
import datetime
from collections import defaultdict, deque

import torch
import shutil


logger = logging.getLogger("crane")


class MetricLogger(object):
    def __init__(self, root_path, source_code_dir=None, task_type="Basic"):
        self.root_path = root_path
        os.makedirs(self.root_path, exist_ok=True)
        self.metirc_path = os.path.join(root_path, "train_metric.csv")
        self.final_path = os.path.join(root_path, "final_metric.csv")
        self.write_head(task_type)
        if source_code_dir is not None:
            shutil.copytree(source_code_dir, str(os.path.join(root_path, os.path.basename(source_code_dir))),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    def write_head(self, task_type="Basic"):
        self.task_type = task_type
        with open(self.metirc_path, "w") as f:
            if task_type == "Exist":
                f.write("epoch,text,f1,precision,recall,accuracy\n")
            else:
                f.write("epoch,text,mae,mape,mse,mean_pred,mean_target,std_preds,std_targets,r2\n")
        with open(self.final_path, "w") as f:
            if task_type == "Exist":
                f.write("dataset,task,f1,precision,recall,accuracy,activated_memory_dim\n")
            else:
                f.write("dataset,task,mape,mae,mean_pred,mean_target,activated_memory_dim\n")

    @staticmethod
    def _compute_f1(pred, target):
        pred_binary = (pred >= 0.5).float()
        tp = ((pred_binary == 1) & (target == 1)).sum().float()
        fp = ((pred_binary == 1) & (target == 0)).sum().float()
        fn = ((pred_binary == 0) & (target == 1)).sum().float()
        precision = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else torch.tensor(0.0)
        accuracy = (pred_binary == target).float().mean()
        return f1, precision, recall, accuracy

    def log_metric(self, epoch, text, pred, target):
        pred = torch.cat([torch.cat(p, dim=0) for p in pred])
        target = torch.cat([torch.cat(p, dim=0) for p in target]).float()
        with torch.no_grad():
            if self.task_type == "Exist":
                f1, precision, recall, accuracy = self._compute_f1(pred, target)
                with open(self.metirc_path, "a") as f:
                    f.write(f"{epoch},{text},{f1},{precision},{recall},{accuracy}\n")
            else:
                mae = torch.mean(torch.abs(pred - target))
                mape = torch.mean(torch.abs(pred - target) / target)
                mse = torch.mean(torch.square(pred - target))
                mean_pred = torch.mean(pred)
                mean_target = torch.mean(target)
                var_pred = torch.var(pred)
                var_target = torch.var(target)
                std_pred = torch.std(pred)
                std_target = torch.std(target)
                r2 = 1 - mse / var_target
                with open(self.metirc_path, "a") as f:
                    f.write(f"{epoch},{text},{mae},{mape},{mse},{mean_pred},{mean_target},{std_pred},{std_target},{r2}\n")

    def log_final(self, dataset_name, task_names, preds, targets, activated_memory_dim_list):
        assert len(task_names) == len(preds) == len(targets)
        for idx in range(len(task_names)):
            with torch.no_grad():
                task_name = task_names[idx]
                pred = torch.cat(preds[idx], dim=0)
                target = torch.cat(targets[idx], dim=0).float()

                if self.task_type == "Exist":
                    f1, precision, recall, accuracy = self._compute_f1(pred, target)
                    with open(self.final_path, "a") as f:
                        f.write(f"{dataset_name},{task_name},{f1},{precision},{recall},{accuracy},{activated_memory_dim_list[idx]}\n")
                else:
                    mae = torch.mean(torch.abs(pred - target))
                    mape = torch.mean(torch.abs(pred - target) / target)
                    mean_pred = torch.mean(pred)
                    mean_target = torch.mean(target)
                    with open(self.final_path, "a") as f:
                        f.write(f"{dataset_name},{task_name},{mape},{mae},{mean_pred},{mean_target},{activated_memory_dim_list[idx]}\n")