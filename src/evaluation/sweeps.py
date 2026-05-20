import torch

from src.data.gaussian_mixture import (
    GaussianMixture,
)

from src.models.distributional_mlp import (
    DistributionalMLP,
)

from src.evaluation.evaluate import (
    evaluate_model,
)

from src.training.ddm_trainer import (
    DDMTrainer,
)


def run_ddm_experiment(
    cfg,
    device,
):

    trainer = DDMTrainer(cfg)

    trainer.train()

    model = DistributionalMLP(
        hidden_dim=cfg.model.hidden_dim,
        time_dim=(
            cfg.model.time_dim
        ),
        xi_dim=cfg.model.xi_dim,
    ).to(device)

    checkpoint_path = (
        f"outputs/checkpoints/"
        f"{cfg.experiment_name}.pt"
    )

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
        )
    )

    model.eval()

    dataset = GaussianMixture(
        cfg.dataset
    )

    target_samples = dataset.sample(
        cfg.sampling.num_samples
    )

    results = evaluate_model(
        model=model,
        target_samples=target_samples,
        cfg=cfg,
        device=device,
        distributional=True,
    )

    return results