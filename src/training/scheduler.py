import math
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_warmup_scheduler(
    optimizer,
    warmup_steps,
    total_steps,
):
    """
    Cosine warmup scheduler:
    - Warmup: linearly increase lr from 0 to 1 over warmup_steps
    - After: keep lr constant at 1.0
    """

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(
                max(1, warmup_steps)
            )
        else:
            return 1.0

    return LambdaLR(optimizer, lr_lambda)
