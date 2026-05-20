import matplotlib.pyplot as plt
import torch

from configs.ddm import get_config

from src.data.gaussian_mixture import (
    GaussianMixture,
)

from src.diffusion.posterior import (
    ExactPosterior,
)

from src.diffusion.schedule import (
    alpha_t,
    sigma_t,
)

from src.models.mlp import (
    MLP,
)

from src.models.distributional_mlp import (
    DistributionalMLP,
)

torch.set_float32_matmul_precision(
    "high"
)


def main():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    torch.manual_seed(0)

    cfg = get_config()

    dataset = GaussianMixture(
        cfg.dataset
    )

    posterior = ExactPosterior(
        mu1=dataset.mu1,
        mu2=dataset.mu2,
        sigma=dataset.sigma,
    )

    mse_model = MLP(
        hidden_dim=cfg.model.hidden_dim,
        time_dim=cfg.model.time_dim,
    ).to(device)

    mse_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/mse.pt",
            map_location=device,
        )
    )

    mse_model.eval()

    ddm_model = DistributionalMLP(
        hidden_dim=cfg.model.hidden_dim,
        time_dim=(
            cfg.model.time_dim
        ),
        xi_dim=cfg.model.xi_dim,
    ).to(device)

    ddm_model.load_state_dict(
        torch.load(
            "outputs/checkpoints/ddm.pt",
            map_location=device,
        )
    )

    ddm_model.eval()

    t_values = [
        0.99,
        0.88,
        0.45,
        0.23,
        0.01,
    ]

    x0_values = [
        dataset.mu1,
        dataset.mu2,
    ]

    n_samples = 4096

    fig, axes = plt.subplots(
        2,
        len(t_values),
        figsize=(18, 7),
    )

    for row, x0 in enumerate(x0_values):

        x0 = x0.to(device)

        for col, t_scalar in enumerate(
            t_values
        ):

            t = torch.tensor(
                [t_scalar],
                dtype=torch.float32,
                device=device,
            )

            eps = torch.randn(
                1,
                2,
                device=device,
            )

            alpha = alpha_t(t)

            sigma = sigma_t(t)

            xt = (
                alpha * x0.unsqueeze(0)
                +
                sigma * eps
            )

            posterior_samples = (
                posterior.sample(
                    xt=xt.squeeze(0).cpu(),
                    t=t.cpu(),
                    n_samples=n_samples,
                )
            )

            xt_population = xt.repeat(
                n_samples,
                1,
            )

            t_population = t.repeat(
                n_samples
            )

            xi = torch.randn(
                n_samples,
                cfg.model.xi_dim,
                device=device,
            )

            with torch.no_grad():

                ddm_samples = ddm_model(
                    xt_population,
                    t_population,
                    xi,
                ).cpu()

                mse_prediction = mse_model(
                    xt,
                    t,
                ).cpu()

            ax = axes[row, col]

            ax.scatter(
                posterior_samples[:, 0],
                posterior_samples[:, 1],
                s=4,
                alpha=0.25,
                color="skyblue",
                label="Posterior",
            )

            ax.scatter(
                ddm_samples[:, 0],
                ddm_samples[:, 1],
                s=4,
                alpha=0.25,
                color="green",
                label="DDM",
            )

            ax.scatter(
                xt[:, 0].cpu(),
                xt[:, 1].cpu(),
                c="black",
                s=120,
                marker="+",
                linewidths=2,
                label="xt",
            )

            ax.scatter(
                x0[0].cpu(),
                x0[1].cpu(),
                c="orange",
                s=120,
                marker="x",
                linewidths=2,
                label="x0",
            )

            ax.scatter(
                mse_prediction[:, 0],
                mse_prediction[:, 1],
                c="red",
                s=160,
                marker="*",
                label="MSE",
            )

            ax.set_title(
                f"Noise level t = {t_scalar:.2f}"
            )

            ax.set_xlim(-6, 6)

            ax.set_ylim(-2, 6)

            ax.set_aspect("equal")

    handles, labels = (
        axes[0, 0]
        .get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        fontsize=11,
    )

    plt.tight_layout(
        rect=[0, 0.06, 1, 1]
    )

    plt.show()


if __name__ == "__main__":
    main()