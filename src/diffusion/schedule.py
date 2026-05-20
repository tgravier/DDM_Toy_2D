import torch


def alpha_t(t: torch.Tensor) -> torch.Tensor:
    """
    Flow matching schedule:
        alpha_t = 1 - t
    """
    return 1.0 - t


def sigma_t(t: torch.Tensor) -> torch.Tensor:
    """
    Flow matching schedule:
        sigma_t = t
    """
    return t