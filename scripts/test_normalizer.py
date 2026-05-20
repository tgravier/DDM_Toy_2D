"""
Test data normalization pipeline
"""
import torch
from src.data.loader import load_fixed_dataset
from src.utils.normalizer import DataNormalizer
from configs.base import Config

def main():
    print("Testing normalization pipeline...")
    print("=" * 60)
    
    try:
        cfg = Config()
        data_normalized, normalizer = load_fixed_dataset(cfg)
        
        print(f"✓ Loaded normalized data: {data_normalized.shape}")
        print(f"  Mean: {data_normalized.mean(dim=0)}")
        print(f"  Std:  {data_normalized.std(dim=0)}")
        print(f"  Min:  {data_normalized.min(dim=0).values}")
        print(f"  Max:  {data_normalized.max(dim=0).values}")
        
        print("\n✓ Denormalization test:")
        denorm_data = normalizer.denormalize(data_normalized)
        print(f"  Denormalized shape: {denorm_data.shape}")
        print(f"  Mean: {denorm_data.mean(dim=0)}")
        print(f"  Std:  {denorm_data.std(dim=0)}")
        
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print(f"\nRun generate_dataset first:")
        print(f"  uv run python -m scripts.generate_dataset")

if __name__ == "__main__":
    main()
