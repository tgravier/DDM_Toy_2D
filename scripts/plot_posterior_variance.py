import matplotlib.pyplot as plt
import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
    GaussianMixtureConfig,
)

from src.diffusion.forward import (
    sample_xt,
)

from src.diffusion.posterior import (
    ExactPosterior,
)

from src.models.mlp import MLP

from src.models.distributional_mlp import (
    DistributionalMLP,
)


def compute_std(samples):

    return samples.std(
        dim=0
    ).mean().item()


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

    mse_model = MLP().to(device)

    mse_model.load_state_dict(
        torch.load(
            "outputs/mse_model.pt",
            map_location=device,
        )
    )

    mse_model.eval()

    ddm_model = DistributionalMLP().to(device)

    ddm_model.load_state_dict(
        torch.load(
            "outputs/ddm_model.pt",
            map_location=device,
        )
    )

    ddm_model.eval()

    t_values = torch.linspace(
        0.05,
        0.95,
        20,
    )

    posterior_stds = []

    ddm_stds = []

    mse_stds = []

    for t_value in t_values:

        t = torch.tensor([t_value])

        x0 = dataset.sample(1)

        xt, _ = sample_xt(
            x0,
            t,
        )

        posterior_samples = posterior.sample(
            xt=xt.squeeze(0),
            t=t,
            n_samples=512,
        )

        posterior_std = compute_std(
            posterior_samples
        )

        posterior_stds.append(
            posterior_std
        )

        ddm_samples = []

        with torch.no_grad():

            for _ in range(512):

                xi = torch.randn(
                    1,
                    2,
                    device=device,
                )

                sample = ddm_model(
                    xt.to(device),
                    t.to(device),
                    xi,
                )

                ddm_samples.append(
                    sample.squeeze(0).cpu()
                )

        ddm_samples = torch.stack(
            ddm_samples
        )

        ddm_std = compute_std(
            ddm_samples
        )

        ddm_stds.append(
            ddm_std
        )

        with torch.no_grad():

            prediction = mse_model(
                xt.to(device),
                t.to(device),
            )

        mse_samples = prediction.cpu().repeat(
            512,
            1,
        )

        mse_std = compute_std(
            mse_samples
        )

        mse_stds.append(
            mse_std
        )

    plt.figure(figsize=(7, 5))

    plt.plot(
        t_values,
        posterior_stds,
        label="True posterior",
        linewidth=3,
    )

    plt.plot(
        t_values,
        ddm_stds,
        label="DDM",
        linewidth=3,
    )

    plt.plot(
        t_values,
        mse_stds,
        label="MSE",
        linewidth=3,
    )

    plt.xlabel("t")

    plt.ylabel("Average posterior std")

    plt.title(
        "Posterior uncertainty preservation"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()