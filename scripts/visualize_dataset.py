import matplotlib.pyplot as plt
import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
    GaussianMixtureConfig,
)


def main():

    torch.manual_seed(0)

    config = GaussianMixtureConfig()

    dataset = GaussianMixture(config)

    x = dataset.sample(5000)

    plt.figure(figsize=(6, 6))

    plt.scatter(
        x[:, 0],
        x[:, 1],
        s=5,
        alpha=0.5,
    )

    mu1, mu2 = dataset.component_means()

    plt.scatter(
        mu1[0],
        mu1[1],
        c="red",
        s=100,
        marker="x",
        label="mu1",
    )

    plt.scatter(
        mu2[0],
        mu2[1],
        c="red",
        s=100,
        marker="x",
        label="mu2",
    )

    plt.xlim(-6, 6)
    plt.ylim(-2, 6)

    plt.gca().set_aspect("equal")

    plt.title("2D Gaussian Mixture")
    plt.legend()

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()