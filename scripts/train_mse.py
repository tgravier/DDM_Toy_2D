import argparse

from src.training.mse_trainer import (
    MSETrainer,
)

from src.utils.io import (
    load_config,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config,
    )

    trainer = MSETrainer(cfg)

    trainer.train()


if __name__ == "__main__":
    main()