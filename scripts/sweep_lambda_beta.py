import copy

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

from configs.ddm import get_config

from src.evaluation.sweeps import (
    run_ddm_experiment,
)

from src.evaluation.visualization import (
    setup_heatmap,
    save_figure,
)

from src.utils.logger import (
    CSVLogger,
)


def main():

    setup_heatmap()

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

    beta_values = [
        0.1,
        0.3,
        0.5,
        1.0,
        2.0,
    ]

    logger = CSVLogger(
        "outputs/logs/lambda_beta_sweep.csv"
    )

    results = []

    for beta_value in beta_values:

        for lambda_value in lambda_values:

            cfg = copy.deepcopy(base_cfg)

            cfg.loss.beta = beta_value

            cfg.loss.lambda_ = lambda_value

            cfg.experiment_name = (
                f"beta_{beta_value}"
                f"_lambda_{lambda_value}"
            )

            print(
                "\n"
                f"beta={beta_value} "
                f"lambda={lambda_value}"
            )

            experiment = run_ddm_experiment(
                cfg,
                device,
            )

            mmd = experiment["mmd"]

            row = {
                "beta": beta_value,
                "lambda": lambda_value,
                "mmd": mmd,
            }

            logger.log(row)

            results.append(row)

            print(
                f"MMD={mmd:.6f}"
            )

    df = pd.DataFrame(results)

    pivot_table = df.pivot(
        index="beta",
        columns="lambda",
        values="mmd",
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        pivot_table,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        linewidths=0.5,
        cbar_kws={
            "label": "MMD²"
        },
    )

    plt.xlabel(r"$\lambda$")

    plt.ylabel(r"$\beta$")

    plt.title(
        "Joint sweep over "
        r"$\lambda$ and $\beta$"
    )

    plt.tight_layout()

    save_figure(
        base_cfg,
        "lambda_beta_heatmap",
    )

    plt.show()


if __name__ == "__main__":
    main()