import matplotlib.pyplot as plt
import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
    GaussianMixtureConfig,
)

from src.diffusion.forward import sample_xt

from src.diffusion.posterior import ExactPosterior

from src.models.mlp import MLP


def main():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    torch.manual_seed(0)

    dataset = GaussianMixture(
        GaussianMixtureConfig()
    )

    posterior = ExactPosterior(
        mu1=dataset.mu1,
        mu2=dataset.mu2,
        sigma=dataset.sigma,
    )

    model = MLP().to(device)

    model.load_state_dict(
        torch.load(
            "outputs/mse_model.pt",
            map_location=device,
        )
    )

    model.eval()

    # -------------------------------------------------
    # Choose one point from left Gaussian
    # -------------------------------------------------

    x0 = dataset.mu1.unsqueeze(0)

    # corruption level
    t = torch.tensor([0.9])

    xt, _ = sample_xt(
        x0,
        t,
    )

    xt = xt.to(device)

    # -------------------------------------------------
    # Exact posterior samples
    # -------------------------------------------------

    posterior_samples = posterior.sample(
        xt=xt.squeeze(0).cpu(),
        t=t,
        n_samples=2000,
    )

    # -------------------------------------------------
    # MSE prediction
    # -------------------------------------------------

    with torch.no_grad():

        prediction = model(
            xt,
            t.to(device),
        )

    prediction = prediction.cpu()

    # -------------------------------------------------
    # Plot
    # -------------------------------------------------

    plt.figure(figsize=(7, 7))

    plt.scatter(
        posterior_samples[:, 0],
        posterior_samples[:, 1],
        s=5,
        alpha=0.3,
        label="exact posterior",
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
        xt[:, 0].cpu(),
        xt[:, 1].cpu(),
        c="black",
        s=200,
        marker="+",
        label="xt",
    )

    plt.scatter(
        prediction[:, 0],
        prediction[:, 1],
        c="red",
        s=250,
        marker="*",
        label="MSE prediction",
    )

    plt.xlim(-6, 6)
    plt.ylim(-2, 6)

    plt.gca().set_aspect("equal")

    plt.legend()

    plt.title(
        "Conditional mean collapse"
    )

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()