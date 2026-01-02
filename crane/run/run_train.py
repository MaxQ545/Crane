import os
import argparse

import torch
from omegaconf import OmegaConf, DictConfig


from crane.models import build_model
from crane.generators import build_generator
from crane.train import train
from crane.loss import build_loss_fn
from crane.loggging import MetricLogger
from crane.utils import setup_logger, make_time_directories, load_merged_cfg, set_seed
from crane.eval import evaluate_on_real_data


def main(cfg: DictConfig):
    # Set random seed for reproducibility
    if hasattr(cfg, 'seed'):
        set_seed(cfg.seed)

    model = build_model(cfg.model).to(cfg.device)
    generator = build_generator(cfg.generator, task_type=cfg.task_type)
    loss_fn = build_loss_fn(cfg.loss_fn)
    log_dir = make_time_directories(os.path.join(cfg.workdir, cfg.output.log_dir))
    OmegaConf.save(cfg, os.path.join(log_dir, "config.yaml"))
    setup_logger(
        os.path.join(log_dir, "output.log")
    )
    metric_logger = MetricLogger(log_dir, cfg.output.source_code_dir)
    checkpoint_dir = os.path.join(log_dir, "checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)
    train(
        cfg.train,
        model,
        generator,
        loss_fn,
        metric_logger,
        checkpoint_dir,
    )
    model.load_state_dict(torch.load(os.path.join(checkpoint_dir, "best_model.pth"), map_location=cfg.eval.model_device))
    evaluate_on_real_data(
        cfg.eval,
        model,
        cfg.task_type,
        metric_logger,
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crane runner")
    parser.add_argument("--config", type=str, help="path to yaml config")
    parser.add_argument("--workdir", type=str, dest="working_dictionary")
    args, unknown = parser.parse_known_args()

    config = load_merged_cfg(args, unknown_cli=unknown)
    main(config)
