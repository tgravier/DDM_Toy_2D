import math

import torch

import torch.nn as nn


class SinusoidalEmbedding(nn.Module):

    def __init__(
        self,
        dim=2048,
    ):

        super().__init__()

        self.dim = dim

    def forward(
        self,
        t,
    ):

        half_dim = self.dim // 2

        emb_scale = math.log(10000) / (
            half_dim - 1
        )

        emb_scale = torch.exp(
            torch.arange(
                half_dim,
                device=t.device,
            )
            * -emb_scale
        )

        emb = (
            t[:, None]
            * emb_scale[None, :]
        )

        emb = torch.cat(
            [
                torch.sin(emb),
                torch.cos(emb),
            ],
            dim=-1,
        )

        return emb