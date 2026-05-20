"""
Smart trainer selection based on config
"""
import argparse

from src.training.ddm_trainer import DDMTrainer
from src.training.mse_trainer import MSETrainer
from src.utils.io import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    if cfg.experiment_name == "mse":
        trainer = MSETrainer(cfg)
    else:
        trainer = DDMTrainer(cfg)

    trainer.train()


if __name__ == "__main__":
    main()
