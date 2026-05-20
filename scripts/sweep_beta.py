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

    beta_values = [
        0.1,
        0.3,
        0.5,
        1.0,
        2.0,
    ]

    logger = CSVLogger(
        "outputs/logs/beta_sweep.csv"
    )

    results = []

    for beta_value in beta_values:

        cfg = copy.deepcopy(base_cfg)

        cfg.loss.beta = beta_value

        cfg.experiment_name = (
            f"beta_{beta_value}"
        )

        print(
            f"\nBeta={beta_value}"
        )

        experiment = run_ddm_experiment(
            cfg,
            device,
        )

        mmd = experiment["mmd"]

        logger.log(
            {
                "beta": beta_value,
                "mmd": mmd,
            }
        )

        results.append(
            (beta_value, mmd)
        )

    betas = [r[0] for r in results]

    mmds = [r[1] for r in results]

    plt.figure(figsize=(7, 5))

    plt.plot(
        betas,
        mmds,
        marker="o",
        linewidth=3,
        color=COLORS["ddm"],
    )

    plt.xlabel(r"$\beta$")

    plt.ylabel("MMD²")

    plt.title(
        "Effect of energy exponent"
    )

    plt.tight_layout()

    save_figure(
        base_cfg,
        "beta_sweep",
    )

    plt.show()


if __name__ == "__main__":
    main()