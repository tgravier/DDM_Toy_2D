import torch

import torch.nn as nn

from src.models.embeddings import (
    SinusoidalEmbedding,
)


class DistributionalMLP(nn.Module):

    def __init__(
        self,
        hidden_dim=64,
        time_dim=2048,
        xi_dim=2,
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
                2 + xi_dim,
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
                4,
            ),
        )

    def forward(
        self,
        x,
        t,
        xi,
    ):
        is_vectorized = xi.dim() == 3
        if is_vectorized:
            B, M, xi_dim = xi.shape
            xi_flat = xi.reshape(B * M, xi_dim)
            x_flat = x.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
            t_flat = t.unsqueeze(1).expand(B, M).reshape(B * M)
        else:
            B = x.shape[0]
            M = 1
            xi_flat = xi
            x_flat = x
            t_flat = t

        t_emb = self.time_embedding(
            t_flat
        )

        t_emb = self.time_mlp(
            t_emb
        )

        t_emb = self.time_pre(
            t_emb
        )

        x_input = torch.cat(
            [
                x_flat,
                xi_flat,
            ],
            dim=-1,
        )

        x_emb = self.x_pre(
            x_input
        )

        h = torch.cat(
            [
                x_emb,
                t_emb,
            ],
            dim=-1,
        )

        out = self.backbone(h)[:, 2:]

        if is_vectorized:
            out = out.reshape(B, M, -1)

        return out