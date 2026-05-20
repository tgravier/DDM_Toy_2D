import copy

import torch


class EMA:

    def __init__(
        self,
        model,
        decay=0.99,
    ):

        self.decay = decay

        self.shadow = copy.deepcopy(
            model
        )

        self.shadow.eval()

    @torch.no_grad()
    def update(
        self,
        model,
    ):

        for ema_param, param in zip(
            self.shadow.parameters(),
            model.parameters(),
        ):

            ema_param.data.mul_(
                self.decay
            ).add_(
                param.data,
                alpha=1 - self.decay,
            )