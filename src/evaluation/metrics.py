import torch


def rbf_kernel(
    x,
    y,
    sigma=1.0,
):

    diff = x[:, None, :] - y[None, :, :]

    dist_sq = torch.sum(
        diff ** 2,
        dim=-1,
    )

    kernel = torch.exp(
        -dist_sq / (2 * sigma ** 2)
    )

    return kernel


def compute_mmd(
    x,
    y,
    sigma=1.0,
):

    k_xx = rbf_kernel(
        x,
        x,
        sigma,
    )

    k_yy = rbf_kernel(
        y,
        y,
        sigma,
    )

    k_xy = rbf_kernel(
        x,
        y,
        sigma,
    )

    mmd = (
        k_xx.mean()
        +
        k_yy.mean()
        -
        2 * k_xy.mean()
    )

    return mmd.item()