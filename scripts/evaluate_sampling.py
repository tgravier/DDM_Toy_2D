import argparse

import matplotlib.pyplot as plt
import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
    GaussianMixtureConfig,
)

from src.models.mlp import MLP

from src.models.distributional_mlp import (
    DistributionalMLP,
)

from src.diffusion.sampler import (
    sample_reverse_process,
)

from src.evaluation.metrics import (
    compute_mmd,
)

from src.evaluation.visualization import (
    setup_figure,
    save_figure,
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

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    setup_figure()

    torch.manual_seed(
        cfg.training.seed
    )

    dataset = GaussianMixture(
        GaussianMixtureConfig()
    )

    target_samples = dataset.sample(
        cfg.sampling.num_samples
    )

    mse_model = MLP().to(device)

    mse_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/mse.pt",
            map_location=device,
        )
    )

    mse_model.eval()

    ddm_model = DistributionalMLP().to(device)

    ddm_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/ddm.pt",
            map_location=device,
        )
    )

    ddm_model.eval()

    step_list = [
        2,
        5,
        10,
        20,
        50,
        100,
    ]

    mse_mmds = []

    ddm_mmds = []

    for num_steps in step_list:

        mse_samples = sample_reverse_process(
            mse_model,
            num_steps=num_steps,
            num_samples=(
                cfg.sampling.num_samples
            ),
            device=device,
            distributional=False,
            num_particles=1,
        )

        ddm_samples = sample_reverse_process(
            ddm_model,
            num_steps=num_steps,
            num_samples=(
                cfg.sampling.num_samples
            ),
            device=device,
            distributional=True,
            num_particles=cfg.loss.num_particles,
        )

        mse_mmd = compute_mmd(
            mse_samples,
            target_samples,
            sigma=cfg.evaluation.mmd_sigma,
        )

        ddm_mmd = compute_mmd(
            ddm_samples,
            target_samples,
            sigma=cfg.evaluation.mmd_sigma,
        )

        mse_mmds.append(mse_mmd)

        ddm_mmds.append(ddm_mmd)

        print(
            f"steps={num_steps} "
            f"MSE={mse_mmd:.6f} "
            f"DDM={ddm_mmd:.6f}"
        )

    plt.figure(figsize=(7, 5))

    plt.plot(
        step_list,
        mse_mmds,
        marker="o",
        label="MSE diffusion",
    )

    plt.plot(
        step_list,
        ddm_mmds,
        marker="o",
        label="DDM",
    )

    plt.xlabel(
        "Number of reverse steps"
    )

    plt.ylabel("MMD²")

    plt.title(
        "Sampling quality vs steps"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    save_figure(
        cfg,
        "sampling_vs_steps",
    )

    plt.show()


if __name__ == "__main__":
    main()