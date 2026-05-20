import copy

import matplotlib.pyplot as plt
import torch

from configs.ddm import get_config

from src.evaluation.sweeps import (
    run_ddm_experiment,
)

from src.evaluation.visualization import (
    setup_figure,
    save_figure,
    COLORS,
)

from src.utils.logger import (
    CSVLogger,
)


def main():

    setup_figure()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    base_cfg = get_config()

    lambda_values = [
        0.0,
        0.1,
        0.3,
        0.5,
        1.0,
    ]

    logger = CSVLogger(
        "outputs/logs/lambda_sweep.csv"
    )

    results = []

    for lambda_value in lambda_values:

        cfg = copy.deepcopy(base_cfg)

        cfg.loss.lambda_ = lambda_value

        cfg.experiment_name = (
            f"lambda_{lambda_value}"
        )

        print(
            f"\nLambda={lambda_value}"
        )

        experiment = run_ddm_experiment(
            cfg,
            device,
        )

        mmd = experiment["mmd"]

        logger.log(
            {
                "lambda": lambda_value,
                "mmd": mmd,
            }
        )

        results.append(
            (lambda_value, mmd)
        )

    lambdas = [r[0] for r in results]

    mmds = [r[1] for r in results]

    plt.figure(figsize=(7, 5))

    plt.plot(
        lambdas,
        mmds,
        marker="o",
        linewidth=3,
        color=COLORS["ddm"],
    )

    plt.xlabel(r"$\lambda$")

    plt.ylabel("MMD²")

    plt.title(
        "Effect of diversity weight"
    )

    plt.tight_layout()

    save_figure(
        base_cfg,
        "lambda_sweep",
    )

    plt.show()


if __name__ == "__main__":
    main()