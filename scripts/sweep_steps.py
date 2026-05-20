import copy

import matplotlib.pyplot as plt
import torch
from pathlib import Path

from configs.ddm import get_config as get_ddm_config
from configs.mse import get_config as get_mse_config
from configs.ddm_mse import get_config as get_ddm_mse_config

from src.models.distributional_mlp import (
    DistributionalMLP,
)

from src.models.mlp import (
    MLP,
)

from src.data.gaussian_mixture import (
    GaussianMixture,
)

from src.utils.normalizer import (
    DataNormalizer,
)

from src.evaluation.evaluate import (
    evaluate_model,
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

    ddm_cfg = get_ddm_config()
    mse_cfg = get_mse_config()
    ddm_mse_cfg = get_ddm_mse_config()

    logger = CSVLogger(
        "outputs/logs/steps_sweep.csv"
    )

    dataset = GaussianMixture(
        ddm_cfg.dataset
    )

    target_samples = dataset.sample(
        ddm_cfg.sampling.num_samples
    )

    mse_model = MLP(
        hidden_dim=mse_cfg.model.hidden_dim,
        time_dim=mse_cfg.model.time_dim,
    ).to(device)

    mse_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/mse.pt",
            map_location=device,
        )
    )

    mse_model.eval()

    ddm_mse_model = DistributionalMLP(
        hidden_dim=ddm_mse_cfg.model.hidden_dim,
        time_dim=ddm_mse_cfg.model.time_dim,
        xi_dim=ddm_mse_cfg.model.xi_dim,
    ).to(device)

    ddm_mse_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/ddm_mse.pt",
            map_location=device,
        )
    )

    ddm_mse_model.eval()

    ddm_model = DistributionalMLP(
        hidden_dim=ddm_cfg.model.hidden_dim,
        time_dim=ddm_cfg.model.time_dim,
        xi_dim=ddm_cfg.model.xi_dim,
    ).to(device)

    ddm_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/ddm.pt",
            map_location=device,
        )
    )

    ddm_model.eval()

    mse_normalizer = DataNormalizer.load(
        "outputs/checkpoints/mse_normalizer.pt"
    )
    ddm_mse_normalizer = DataNormalizer.load(
        "outputs/checkpoints/ddm_mse_normalizer.pt"
    )
    ddm_normalizer = DataNormalizer.load(
        "outputs/checkpoints/ddm_normalizer.pt"
    )

    step_values = [
        2,
        5,
        10,
        20,
        50,
        100,
    ]

    mse_results = []
    ddm_mse_results = []
    ddm_results = []

    for steps in step_values:

        mse_cfg.sampling.reverse_steps = steps
        ddm_mse_cfg.sampling.reverse_steps = steps
        ddm_cfg.sampling.reverse_steps = steps

        print(
            f"\nReverse steps={steps}"
        )

        mse_experiment = evaluate_model(
            model=mse_model,
            target_samples=target_samples,
            cfg=mse_cfg,
            device=device,
            distributional=False,
            normalizer=mse_normalizer,
        )

        mse_mmd = mse_experiment["mmd"]

        ddm_mse_experiment = evaluate_model(
            model=ddm_mse_model,
            target_samples=target_samples,
            cfg=ddm_mse_cfg,
            device=device,
            distributional=True,
            normalizer=ddm_mse_normalizer,
        )

        ddm_mse_mmd = ddm_mse_experiment["mmd"]

        ddm_experiment = evaluate_model(
            model=ddm_model,
            target_samples=target_samples,
            cfg=ddm_cfg,
            device=device,
            distributional=True,
            normalizer=ddm_normalizer,
        )

        ddm_mmd = ddm_experiment["mmd"]

        logger.log(
            {
                "steps": steps,
                "mse_mmd": mse_mmd,
                "ddm_mse_mmd": ddm_mse_mmd,
                "ddm_mmd": ddm_mmd,
            }
        )

        mse_results.append(
            (steps, mse_mmd)
        )

        ddm_mse_results.append(
            (steps, ddm_mse_mmd)
        )

        ddm_results.append(
            (steps, ddm_mmd)
        )

        print(
            f"MSE={mse_mmd:.6f} "
            f"DDM_MSE={ddm_mse_mmd:.6f} "
            f"DDM={ddm_mmd:.6f}"
        )

    mse_steps = [r[0] for r in mse_results]
    mse_mmds = [r[1] for r in mse_results]

    ddm_mse_steps = [r[0] for r in ddm_mse_results]
    ddm_mse_mmds = [r[1] for r in ddm_mse_results]

    ddm_steps = [r[0] for r in ddm_results]
    ddm_mmds = [r[1] for r in ddm_results]

    plt.figure(figsize=(7, 5))

    plt.plot(
        mse_steps,
        mse_mmds,
        marker="o",
        linewidth=3,
        label="Diffusion model (DDIM)",
        color=COLORS["mse"],
    )

    plt.plot(
        ddm_mse_steps,
        ddm_mse_mmds,
        marker="s",
        linewidth=3,
        label="Distributional model (β=2, λ=0)",
        color="orange",
    )

    plt.plot(
        ddm_steps,
        ddm_mmds,
        marker="o",
        linewidth=3,
        label="DDM (β=0.1, λ=1)",
        color=COLORS["ddm"],
    )

    plt.xlabel("Reverse steps")

    plt.ylabel("MMD²")

    plt.title(
        "Sampling quality vs reverse steps"
    )

    plt.xscale("log")

    plt.legend()

    plt.tight_layout()

    save_figure(
        base_cfg,
        "steps_sweep",
    )

    plt.show()


if __name__ == "__main__":
    main()