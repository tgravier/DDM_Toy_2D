"""
Generate and save fixed dataset (102400 points) with normalization stats
"""
import torch
from pathlib import Path
from src.data.gaussian_mixture import GaussianMixture
from src.utils.normalizer import DataNormalizer
from configs.base import Config

def main():
    cfg = Config()
    
    print(f"Generating dataset with {cfg.dataset.size} points...")
    
    dataset = GaussianMixture(cfg.dataset)
    
    data = dataset.sample(cfg.dataset.size)
    
    output_dir = Path("outputs/dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_path = output_dir / "train_data.pt"
    torch.save(data, dataset_path)
    
    print(f"✓ Dataset saved to {dataset_path}")
    print(f"  Shape: {data.shape}")
    print(f"  Mean: {data.mean(dim=0)}")
    print(f"  Std: {data.std(dim=0)}")
    
    normalizer = DataNormalizer.from_data(data)
    normalizer_path = output_dir / "normalizer.pt"
    normalizer.save(normalizer_path)
    
    print(f"✓ Normalizer saved to {normalizer_path}")
    print(f"  Data mean: {normalizer.mean.squeeze()}")
    print(f"  Data std: {normalizer.std.squeeze()}")

if __name__ == "__main__":
    main()
