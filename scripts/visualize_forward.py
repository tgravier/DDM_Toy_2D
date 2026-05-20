import matplotlib.pyplot as plt
import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
    GaussianMixtureConfig,
)

from src.diffusion.forward import sample_xt


def main():

    torch.manual_seed(0)

    dataset = GaussianMixture(
        GaussianMixtureConfig()
    )

    x0 = dataset.sample(3000)

    timesteps = [0.0, 0.25, 0.5, 0.75, 1.0]

    fig, axes = plt.subplots(
        1,
        len(timesteps),
        figsize=(18, 4),
    )

    for ax, t_value in zip(axes, timesteps):

        t = torch.full(
            (x0.shape[0],),
            t_value,
        )

        xt, _ = sample_xt(x0, t)

        ax.scatter(
            xt[:, 0],
            xt[:, 1],
            s=3,
            alpha=0.4,
        )

        ax.set_title(f"t = {t_value}")

        ax.set_xlim(-6, 6)
        ax.set_ylim(-6, 6)

        ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()