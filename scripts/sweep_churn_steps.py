"""
2D Sweep: reverse_steps vs churn parameter
Tests MMD across both dimensions for all 3 models
"""
import copy
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from configs.mse import get_config as get_mse_config
from configs.ddm_mse import get_config as get_ddm_mse_config
from configs.ddm import get_config as get_ddm_config

from src.models.mlp import MLP
from src.models.distributional_mlp import DistributionalMLP
from src.data.gaussian_mixture import GaussianMixture
from src.utils.normalizer import DataNormalizer
from src.diffusion.sampler import sample_reverse_process
from src.evaluation.metrics import compute_mmd
from src.utils.logger import CSVLogger


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    mse_cfg = get_mse_config()
    ddm_mse_cfg = get_ddm_mse_config()
    ddm_cfg = get_ddm_config()
    
    step_values = [2, 5, 10, 20, 50, 100]
    churn_values = np.arange(0, 1.1, 0.2)
    
    print("=" * 80)
    print("2D SWEEP: Reverse Steps × Churn Parameter (3 Models)")
    print("=" * 80)
    print(f"Steps:  {step_values}")
    print(f"Churn:  {churn_values}")
    print()
    
    mse_model = MLP(
        hidden_dim=mse_cfg.model.hidden_dim,
        time_dim=mse_cfg.model.time_dim,
    ).to(device)
    mse_model.load_state_dict(
        torch.load("outputs/checkpoints/mse.pt", map_location=device)
    )
    mse_model.eval()
    
    ddm_mse_model = DistributionalMLP(
        hidden_dim=ddm_mse_cfg.model.hidden_dim,
        time_dim=ddm_mse_cfg.model.time_dim,
        xi_dim=ddm_mse_cfg.model.xi_dim,
    ).to(device)
    ddm_mse_model.load_state_dict(
        torch.load("outputs/checkpoints/ddm_mse.pt", map_location=device)
    )
    ddm_mse_model.eval()
    
    ddm_model = DistributionalMLP(
        hidden_dim=ddm_cfg.model.hidden_dim,
        time_dim=ddm_cfg.model.time_dim,
        xi_dim=ddm_cfg.model.xi_dim,
    ).to(device)
    ddm_model.load_state_dict(
        torch.load("outputs/checkpoints/ddm.pt", map_location=device)
    )
    ddm_model.eval()
    
    mse_normalizer = DataNormalizer.load(
        "outputs/checkpoints/mse_normalizer.pt"
    )
    ddm_mse_normalizer = DataNormalizer.load(
        "outputs/checkpoints/ddm_mse_normalizer.pt"
    )
    ddm_normalizer = DataNormalizer.load(
        "outputs/checkpoints/ddm_normalizer.pt"
    )
    
    dataset = GaussianMixture(mse_cfg.dataset)
    target_samples = dataset.sample(mse_cfg.sampling.num_samples)
    
    # Results storage - 3 models
    results = {
        'mse': {},
        'ddm_mse': {},
        'ddm': {},
    }
    
    # Sweep
    for steps in step_values:
        print(f"\nSteps={steps}")
        print("-" * 70)
        
        for model_name in ['mse', 'ddm_mse', 'ddm']:
            results[model_name][steps] = {}
        
        for churn in churn_values:
            # MSE (classical)
            mse_samples = sample_reverse_process(
                mse_model,
                num_steps=steps,
                num_samples=mse_cfg.sampling.num_samples,
                device=device,
                distributional=False,
                churn=float(churn),
                normalizer=mse_normalizer,
            )
            target_normalized = mse_normalizer.normalize(target_samples)
            mse_mmd = compute_mmd(mse_samples, target_normalized, sigma=1.0)
            results['mse'][steps][churn] = mse_mmd
            
            # DDM_MSE (distributional β=2, λ=0)
            ddm_mse_samples = sample_reverse_process(
                ddm_mse_model,
                num_steps=steps,
                num_samples=ddm_mse_cfg.sampling.num_samples,
                device=device,
                distributional=True,
                num_particles=ddm_mse_cfg.loss.num_particles,
                churn=float(churn),
                normalizer=ddm_mse_normalizer,
            )
            target_normalized = ddm_mse_normalizer.normalize(target_samples)
            ddm_mse_mmd = compute_mmd(ddm_mse_samples, target_normalized, sigma=1.0)
            results['ddm_mse'][steps][churn] = ddm_mse_mmd
            
            # DDM (distributional β=0.1, λ=1)
            ddm_samples = sample_reverse_process(
                ddm_model,
                num_steps=steps,
                num_samples=ddm_cfg.sampling.num_samples,
                device=device,
                distributional=True,
                num_particles=ddm_cfg.loss.num_particles,
                churn=float(churn),
                normalizer=ddm_normalizer,
            )
            target_normalized = ddm_normalizer.normalize(target_samples)
            ddm_mmd = compute_mmd(ddm_samples, target_normalized, sigma=1.0)
            results['ddm'][steps][churn] = ddm_mmd
            
            print(f"  churn={churn:.1f} → MSE:{mse_mmd:.6f} | DDM_MSE:{ddm_mse_mmd:.6f} | DDM:{ddm_mmd:.6f}")
    
    # Print as table for each model
    print("\n" + "=" * 80)
    
    for model_name, model_label in [('mse', 'CLASSICAL MSE'), ('ddm_mse', 'DDM_MSE (β=2)'), ('ddm', 'DDM (β=0.1)')]:
        print(f"\n{model_label} - RESULTS TABLE (MMD values)")
        print("-" * (8 + len(churn_values) * 15))
        
        # Header
        print(f"{'Steps':>8}", end="")
        for churn in churn_values:
            print(f" | churn={churn:.1f}", end="")
        print()
        print("-" * (8 + len(churn_values) * 15))
        
        # Rows
        for steps in step_values:
            print(f"{steps:>8}", end="")
            for churn in churn_values:
                mmd = results[model_name][steps][churn]
                print(f" | {mmd:.6f}  ", end="")
            print()
    
    # Save results
    output_dir = Path("outputs/logs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as CSV for each model
    for model_name in ['mse', 'ddm_mse', 'ddm']:
        csv_path = output_dir / f"churn_steps_sweep_{model_name}.csv"
        with open(csv_path, "w") as f:
            f.write("steps," + ",".join([f"churn_{c:.1f}" for c in churn_values]) + "\n")
            for steps in step_values:
                f.write(f"{steps}")
                for churn in churn_values:
                    f.write(f",{results[model_name][steps][churn]:.6f}")
                f.write("\n")
        print(f"\n✓ Results saved to {csv_path}")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    model_info = [
        ('mse', 'Classical DDIM', 0),
        ('ddm_mse', 'DDM_MSE (β=2, λ=0)', 1),
        ('ddm', 'DDM (β=0.1, λ=1)', 2),
    ]
    
    for model_name, title, idx in model_info:
        mmd_matrix = np.array([
            [results[model_name][steps][churn] for churn in churn_values]
            for steps in step_values
        ])
        
        im = axes[idx].imshow(mmd_matrix, aspect='auto', cmap='viridis', origin='lower')
        axes[idx].set_title(title)
        axes[idx].set_xlabel('Churn Parameter')
        axes[idx].set_ylabel('Reverse Steps')
        axes[idx].set_xticks(range(len(churn_values)))
        axes[idx].set_xticklabels([f"{c:.1f}" for c in churn_values])
        axes[idx].set_yticks(range(len(step_values)))
        axes[idx].set_yticklabels(step_values)
        plt.colorbar(im, ax=axes[idx], label='MMD')
    
    plt.tight_layout()
    heatmap_path = output_dir / "churn_steps_heatmap_3models.png"
    plt.savefig(heatmap_path, dpi=150)
    print(f"✓ Heatmap saved to {heatmap_path}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
