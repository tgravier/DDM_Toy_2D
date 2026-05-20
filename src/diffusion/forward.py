import torch

from src.diffusion.schedule import (
    alpha_t,
    sigma_t,
)


def sample_xt(
    x0: torch.Tensor,
    t: torch.Tensor,
):
    """
    Sample x_t from the forward process.

    x_t = alpha_t * x_0 + sigma_t * eps

    where:
        eps ~ N(0, I)

    Args:
        x0:
            shape (B, D)

        t:
            shape (B,)

    Returns:
        xt:
            noisy samples

        eps:
            sampled Gaussian noise
    """

    eps = torch.randn_like(x0)

    alpha = alpha_t(t).unsqueeze(-1)
    sigma = sigma_t(t).unsqueeze(-1)

    xt = alpha * x0 + sigma * eps

    return xt, eps