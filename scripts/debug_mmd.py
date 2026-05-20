"""
Test different churn parameters and MMD calculation
"""
import torch
import matplotlib.pyplot as plt
from src.data.gaussian_mixture import GaussianMixture
from src.diffusion.sampler import sample_reverse_process
from src.evaluation.metrics import compute_mmd
from src.models.mlp import MLP
from configs.mse import get_config


def main():
    cfg = get_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    dataset = GaussianMixture(cfg.dataset)
    target_samples = dataset.sample(4096)
    
    print("Target distribution statistics:")
    print(f"  Mean: {target_samples.mean(dim=0)}")
    print(f"  Std:  {target_samples.std(dim=0)}")
    print(f"  Min:  {target_samples.min(dim=0).values}")
    print(f"  Max:  {target_samples.max(dim=0).values}")
    print()
    
    model = MLP(
        hidden_dim=cfg.model.hidden_dim,
        time_dim=cfg.model.time_dim,
    ).to(device)
    
    state_dict = torch.load(
        "outputs/checkpoints/mse.pt",
        map_location=device
    )
    model.load_state_dict(state_dict)
    model.eval()
    
    print("Testing different reverse steps and sampling...")
    print("=" * 60)
    
    for steps in [10, 50, 100]:
        samples = sample_reverse_process(
            model,
            num_steps=steps,
            num_samples=4096,
            device=device,
            distributional=False,
        )
        
        mmd = compute_mmd(
            samples,
            target_samples,
            sigma=1.0,
        )
        
        print(f"\nSteps: {steps:3d} | MMD: {mmd:.6f} | Order: 1e{torch.tensor(mmd).log10().item():.1f}")
        
        print(f"  Sample mean: {samples.mean(dim=0)}")
        print(f"  Sample std:  {samples.std(dim=0)}")


if __name__ == "__main__":
    main()
