"""
Training script for all 3 models needed for sweep_steps
"""
import torch
from src.training.mse_trainer import MSETrainer
from src.training.ddm_trainer import DDMTrainer

from configs.mse import get_config as get_mse_config
from configs.ddm_mse import get_config as get_ddm_mse_config
from configs.ddm import get_config as get_ddm_config


def main():
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    
    print("=" * 70)
    print("Training 3 models for sweep_steps")
    print("=" * 70)
    
    # 1. Train MSE baseline (classical DDIM)
    print("\n[1/3] Training MSE baseline (classical DDIM)...")
    mse_cfg = get_mse_config()
    mse_trainer = MSETrainer(mse_cfg)
    mse_trainer.train()
    
    # 2. Train Distributional MSE (β=2, λ=0)
    print("\n[2/3] Training Distributional MSE (β=2, λ=0)...")
    ddm_mse_cfg = get_ddm_mse_config()
    ddm_mse_trainer = DDMTrainer(ddm_mse_cfg)
    ddm_mse_trainer.train()
    
    # 3. Train DDM (β=0.1, λ=1)
    print("\n[3/3] Training DDM (β=0.1, λ=1)...")
    ddm_cfg = get_ddm_config()
    ddm_trainer = DDMTrainer(ddm_cfg)
    ddm_trainer.train()
    
    print("\n" + "=" * 70)
    print("All models trained!")
    print("Checkpoints saved to: outputs/checkpoints/")
    print("=" * 70)


if __name__ == "__main__":
    main()
