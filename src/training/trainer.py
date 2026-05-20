from tqdm import tqdm

import torch

from src.diffusion.forward import sample_xt


class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        dataset,
        loss_fn,
        device="cpu",
    ):

        self.model = model
        self.optimizer = optimizer
        self.dataset = dataset
        self.loss_fn = loss_fn

        self.device = device

    def train(
        self,
        num_steps=10000,
        batch_size=256,
    ):

        self.model.train()

        pbar = tqdm(range(num_steps))

        for step in pbar:

            x0 = self.dataset.sample(
                batch_size
            ).to(self.device)

            t = torch.rand(
                batch_size,
                device=self.device,
            )

            xt, _ = sample_xt(
                x0,
                t,
            )

            prediction = self.model(
                xt,
                t,
            )

            loss = self.loss_fn(
                prediction,
                x0,
            )

            self.optimizer.zero_grad()

            loss.backward()

            self.optimizer.step()

            pbar.set_description(
                f"loss: {loss.item():.4f}"
            )