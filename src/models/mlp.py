import torch

import torch.nn as nn

from src.models.embeddings import (
    SinusoidalEmbedding,
)


class MLP(nn.Module):

    def __init__(
        self,
        hidden_dim=64,
        time_dim=2048,
    ):

        super().__init__()

        self.time_embedding = (
            SinusoidalEmbedding(
                time_dim
            )
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(
                time_dim,
                2048,
            ),
            nn.GELU(),
            nn.Linear(
                2048,
                2048,
            ),
            nn.GELU(),
        )

        self.time_pre = nn.Sequential(
            nn.Linear(
                2048,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),
        )

        self.x_pre = nn.Sequential(
            nn.Linear(
                2,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),
        )

        self.backbone = nn.Sequential(

            nn.Linear(
                hidden_dim * 2,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),

            nn.Linear(
                hidden_dim,
                2,
            ),
        )

    def forward(
        self,
        x,
        t,
    ):

        t_emb = self.time_embedding(
            t
        )

        t_emb = self.time_mlp(
            t_emb
        )

        t_emb = self.time_pre(
            t_emb
        )

        x_emb = self.x_pre(
            x
        )

        h = torch.cat(
            [
                x_emb,
                t_emb,
            ],
            dim=-1,
        )

        out = self.backbone(h)

        return out