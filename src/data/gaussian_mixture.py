from dataclasses import dataclass

import torch


@dataclass
class GaussianMixtureConfig:
    mu1: tuple = (3.0, 3.0)
    mu2: tuple = (-3.0, 3.0)
    sigma: float = 0.5
    dim: int = 2


class GaussianMixture:
    """
    Simple symmetric 2D Gaussian mixture.

    p(x) =
        0.5 N(mu1, sigma^2 I)
      + 0.5 N(mu2, sigma^2 I)
    """

    def __init__(self, config: GaussianMixtureConfig):

        self.config = config

        self.mu1 = torch.tensor(config.mu1, dtype=torch.float32)
        self.mu2 = torch.tensor(config.mu2, dtype=torch.float32)

        self.sigma = config.sigma
        self.dim = config.dim

    @property
    def device(self):
        return self.mu1.device

    def sample(self, n: int) -> torch.Tensor:
        """
        Sample points from the Gaussian mixture.

        Args:
            n: number of samples

        Returns:
            x: tensor of shape (n, 2)
        """

        mixture_idx = torch.randint(
            low=0,
            high=2,
            size=(n,),
        )

        means = torch.where(
            mixture_idx[:, None] == 0,
            self.mu1,
            self.mu2,
        )

        noise = torch.randn(n, self.dim)

        samples = means + self.sigma * noise

        return samples

    def component_means(self):
        return self.mu1, self.mu2