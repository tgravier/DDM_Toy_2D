from dataclasses import (
    dataclass,
    field,
)

from pathlib import Path


@dataclass
class DatasetConfig:

    mu1: tuple = (3.0, 3.0)

    mu2: tuple = (-3.0, 3.0)

    sigma: float = 0.5

    dim: int = 2
    
    # Fixed dataset size (102400 as in the paper)
    size: int = 102400


@dataclass
class ModelConfig:

    hidden_dim: int = 64
    
    # Paper: "sinusoidal embedding into the dimension 2048"
    time_dim: int = 2048

    xi_dim: int = 2


@dataclass
class LossConfig:

    beta: float = 2.0

    lambda_: float = 0.0
    

    num_particles: int = 1


@dataclass
class TrainingConfig:

    batch_size: int = 128

    num_steps: int = 100000

    lr: float = 1e-3

    seed: int = 0
    
    # Cosine warmup schedule (100 iterations as in paper)
    warmup_steps: int = 100
    
    # Adam optimizer params (paper: b1=0.9, b2=0.999, eps=1e-8)
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    
    # Gradient clipping norm (paper: 1.0)
    grad_clip_norm: float = 1.0
    
    # EMA decay (paper: 0.99)
    ema_decay: float = 0.99


@dataclass
class SamplingConfig:

    reverse_steps: int = 10

    num_samples: int = 4096


@dataclass
class EvalConfig:

    posterior_samples: int = 4096

    mmd_sigma: float = 1.0


@dataclass
class Config:

    experiment_name: str = "base"

    dataset: DatasetConfig = field(
        default_factory=DatasetConfig
    )

    model: ModelConfig = field(
        default_factory=ModelConfig
    )

    loss: LossConfig = field(
        default_factory=LossConfig
    )

    training: TrainingConfig = field(
        default_factory=TrainingConfig
    )

    sampling: SamplingConfig = field(
        default_factory=SamplingConfig
    )

    evaluation: EvalConfig = field(
        default_factory=EvalConfig
    )

    output_dir: Path = Path("outputs")