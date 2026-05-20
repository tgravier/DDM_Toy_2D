import torch

from src.diffusion.schedule import (
    alpha_t,
    sigma_t,
)


def transition_mean(
    x0_hat,
    xt,
    s,
    t,
    churn=0.0,
):

    alpha_s = alpha_t(s)
    alpha_t_val = alpha_t(t)
    sigma_s = sigma_t(s)
    sigma_t_val = sigma_t(t)

    eps_sq = churn ** 2
    
    # Denominators for r_{i,j}
    denom_t = alpha_t_val ** 2 + sigma_t_val ** 2  # = 1 always for flow matching
    denom_s = alpha_s ** 2 + sigma_s ** 2  # = 1 always
    
    # r_{1,2}(s,t) = σ_s σ_t / denom_t
    r_12 = sigma_s * sigma_t_val / denom_t
    
    # r_{0,1}(s,t) = α_s α_t / denom_t  
    r_01 = alpha_s * alpha_t_val / denom_t
    
    coeff_xt = eps_sq * r_12 + (1 - eps_sq) * r_01
    
    # r_{2,2}(s,t) = σ_s² σ_t² / denom_s denom_t
    r_22 = (sigma_s ** 2) * (sigma_t_val ** 2) / (denom_s * denom_t)
    
    # r_{1,1}(s,t) = α_s² α_t² / denom_s denom_t
    r_11 = (alpha_s ** 2) * (alpha_t_val ** 2) / (denom_s * denom_t)
    
    coeff_x0 = alpha_s * (1 - eps_sq * r_22 - (1 - eps_sq) * r_11)

    mean = coeff_xt * xt + coeff_x0 * x0_hat

    return mean


def transition_std(
    s,
    t,
    churn=0.0,
):

    alpha_s = alpha_t(s)
    alpha_t_val = alpha_t(t)
    sigma_s = sigma_t(s)
    sigma_t_val = sigma_t(t)

    eps_sq = churn ** 2

    denom_s = alpha_s ** 2 + sigma_s ** 2  # = 1 for flow matching
    denom_t = alpha_t_val ** 2 + sigma_t_val ** 2  # = 1 for flow matching
    
    # r_{1,1}(s,t) = α_s² α_t² / (denom_s denom_t)
    r_11 = (alpha_s ** 2) * (alpha_t_val ** 2) / (denom_s * denom_t)
    
    var_coeff = eps_sq * r_11 + (1 - eps_sq)
    
    variance = sigma_s ** 2 * (1 - var_coeff ** 2)

    variance = torch.clamp(
        variance,
        min=1e-6,
    )

    return torch.sqrt(variance)


@torch.no_grad()
def sample_reverse_process(
    model,
    num_steps=10,
    num_samples=5000,
    device="cpu",
    distributional=False,
    num_particles=32,
    churn=0.0,
    normalizer=None,
):

    model.eval()

    x = torch.randn(
        num_samples,
        2,
        device=device,
    )

    timesteps = torch.linspace(
        1.0,
        0.0,
        num_steps + 1,
        device=device,
    )

    for i in range(num_steps):

        t = timesteps[i]

        s = timesteps[i + 1]

        t_batch = torch.full(
            (num_samples,),
            t,
            device=device,
        )

        if distributional:

            xi = torch.randn(
                num_samples,
                num_particles,
                2,
                device=device,
            )

            x0_predictions = model(
                x,
                t_batch,
                xi,
            )
            
            x0_hat = x0_predictions.mean(
                dim=1
            )

        else:

            x0_hat = model(
                x,
                t_batch,
            )

        mean = transition_mean(
            x0_hat,
            x,
            s,
            t,
            churn=churn,
        )

        std = transition_std(
            s,
            t,
            churn=churn,
        )

        noise = torch.randn_like(x)

        x = mean + std * noise

    
    return x.cpu()