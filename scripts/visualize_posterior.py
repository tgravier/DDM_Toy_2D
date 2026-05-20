import matplotlib.pyplot as plt
import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
    GaussianMixtureConfig,
)

from src.diffusion.forward import sample_xt

from src.diffusion.posterior import ExactPosterior


def main():

    torch.manual_seed(0)

    dataset = GaussianMixture(
        GaussianMixtureConfig()
    )

    posterior = ExactPosterior(
        mu1=dataset.mu1,
        mu2=dataset.mu2,
        sigma=dataset.sigma,
    )

    x0 = dataset.mu1.unsqueeze(0)

    t = torch.tensor([0.5])

    xt, _ = sample_xt(x0, t)

    xt = xt.squeeze(0)

    posterior_samples = posterior.sample(
        xt=xt,
        t=t,
        n_samples=2000,
    )

    plt.figure(figsize=(6, 6))

    plt.scatter(
        posterior_samples[:, 0],
        posterior_samples[:, 1],
        s=5,
        alpha=0.3,
        label="posterior samples",
    )

    plt.scatter(
        x0[:, 0],
        x0[:, 1],
        c="orange",
        s=200,
        marker="x",
        label="true x0",
    )

    plt.scatter(
        xt[0],
        xt[1],
        c="black",
        s=200,
        marker="+",
        label="xt",
    )

    plt.xlim(-6, 6)
    plt.ylim(-2, 6)

    plt.gca().set_aspect("equal")

    plt.legend()

    plt.title("Exact posterior samples")

    plt.show()


if __name__ == "__main__":
    main()