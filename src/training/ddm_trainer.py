from pathlib import Path

from tqdm import tqdm

import torch

from src.training.ema import EMA

from src.training.scheduler import (
    get_cosine_warmup_scheduler,
)

from src.data.loader import (
    load_fixed_dataset,
    FixedDatasetIterator,
)

from src.models.distributional_mlp import (
    DistributionalMLP,
)


from src.training.losses import (
    generalized_energy_score,
)

from src.diffusion.forward import (
    sample_xt,
)


class DDMTrainer:

    def __init__(
        self,
        cfg,
    ):

        self.cfg = cfg

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        torch.manual_seed(
            cfg.training.seed
        )

        self.data, self.normalizer = load_fixed_dataset(cfg)

        self.model = DistributionalMLP(
            hidden_dim=cfg.model.hidden_dim,
            time_dim=cfg.model.time_dim,
            xi_dim=cfg.model.xi_dim,
        ).to(self.device)

        self.ema = EMA(
            self.model,
            decay=self.cfg.training.ema_decay,
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.cfg.training.lr,
            betas=(self.cfg.training.adam_b1, self.cfg.training.adam_b2),
            eps=self.cfg.training.adam_eps,
        )

        self.scheduler = (
            get_cosine_warmup_scheduler(
                self.optimizer,
                warmup_steps=cfg.training.warmup_steps,
                total_steps=cfg.training.num_steps,
            )
        )

        self.checkpoint_dir = (
            Path(cfg.output_dir)
            / "checkpoints"
        )

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def train(self):

        self.model.train()

        pbar = tqdm(
            range(
                self.cfg.training.num_steps
            )
        )

        for step in pbar:

            indices = torch.randint(
                0,
                len(self.data),
                (self.cfg.training.batch_size,),
            )
            x0 = self.data[indices].to(
                self.device
            )

            t = torch.rand(
                self.cfg.training.batch_size,
                device=self.device,
            )

            xt, _ = sample_xt(
                x0,
                t,
            )

            xi = torch.randn(
                self.cfg.training.batch_size,
                self.cfg.loss.num_particles,
                2,
                device=self.device,
            )

            predictions = self.model(
                xt,
                t,
                xi,
            )

            loss = generalized_energy_score(
                predictions,
                x0,
                beta=self.cfg.loss.beta,
                lambda_=self.cfg.loss.lambda_,
            )

            self.optimizer.zero_grad()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.cfg.training.grad_clip_norm,
            )

            self.optimizer.step()
            self.ema.update(
                self.model
            )

            self.scheduler.step()

            pbar.set_description(
                f"loss={loss.item():.4f}"
            )

        checkpoint_path = (
            self.checkpoint_dir
            / f"{self.cfg.experiment_name}.pt"
        )


        torch.save(
            self.ema.shadow.state_dict(),
            checkpoint_path,
        )

        normalizer_path = Path(
            "outputs/checkpoints"
        ) / f"{self.cfg.experiment_name}_normalizer.pt"
        self.normalizer.save(normalizer_path)

        print(
            f"\nSaved checkpoint to:"
            f" {checkpoint_path}"
        )