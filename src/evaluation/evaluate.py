import torch

from src.diffusion.sampler import (
    sample_reverse_process,
)

from src.evaluation.metrics import (
    compute_mmd,
)


def evaluate_model(
    model,
    target_samples,
    cfg,
    device,
    distributional=False,
    churn=0.0,
    normalizer=None,
):

    num_particles = (
        cfg.loss.num_particles
        if distributional
        else 1
    )

    samples = sample_reverse_process(
        model,
        num_steps=cfg.sampling.reverse_steps,
        num_samples=cfg.sampling.num_samples,
        device=device,
        distributional=distributional,
        num_particles=num_particles,
        churn=churn,
        normalizer=normalizer,
    )

    if normalizer is not None:
        target_normalized = normalizer.normalize(target_samples)
    else:
        target_normalized = target_samples

    mmd = compute_mmd(
        samples,
        target_normalized,
        sigma=cfg.evaluation.mmd_sigma,
    )

    return {
        "samples": samples,
        "mmd": mmd,
    }