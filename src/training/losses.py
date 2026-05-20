import torch

from src.diffusion.schedule import (
    alpha_t,
    sigma_t,
)

def mse_loss(
    prediction,
    target,
):
    return torch.mean(
        (prediction - target) ** 2
    )

def generalized_energy_score(
    predictions,
    target,
    beta=1.0,
    lambda_=1.0,
):

    B, M, D = predictions.shape

    recon_dist = torch.norm(
        predictions
        - target.unsqueeze(1),
        dim=-1,
    )
    
    recon_dist = torch.clamp(
        recon_dist,
        min=1e-6,
        max=1e3,
    )
    
    reconstruction = (
        recon_dist ** beta
    ).mean()

    if M == 1:

        return reconstruction

    pairwise_dist = torch.cdist(
        predictions,
        predictions,
        p=2,
    )
    
    pairwise_dist = torch.clamp(
        pairwise_dist,
        min=1e-6,
        max=1e3,
    )
    
    pairwise_dist = pairwise_dist ** beta

    mask = (
        1
        - torch.eye(
            M,
            device=predictions.device,
        )
    )

    pairwise_dist = (
        pairwise_dist * mask
    )

    diversity = (
        pairwise_dist.sum(dim=(-1, -2))
        /
        (
            M
            * (M - 1)
        )
    ).mean()

    loss = (
        reconstruction
        -
        lambda_ * diversity
    )
    
    if torch.isnan(loss):
        return torch.tensor(
            0.0,
            device=predictions.device,
            requires_grad=True,
        )

    return loss

def sigmoid_loss_weight(
    t,
    bias=2.0,
    eps=1e-8,
):

    alpha = alpha_t(t)

    sigma = sigma_t(t)

    log_snr = torch.log(
        (
            alpha**2
            /
            (sigma**2 + eps)
        )
        + eps
    )

    weight = torch.sigmoid(
        bias - log_snr
    )

    return weight