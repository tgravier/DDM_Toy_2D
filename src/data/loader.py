import torch
from pathlib import Path
from src.utils.normalizer import DataNormalizer


def load_fixed_dataset(cfg):
    """Load fixed dataset from disk and normalize"""
    dataset_path = Path("outputs/dataset/train_data.pt")
    normalizer_path = Path("outputs/dataset/normalizer.pt")
    
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}\n"
            f"Run: uv run python -m scripts.generate_dataset"
        )
    
    data = torch.load(dataset_path)
    
    if not normalizer_path.exists():
        raise FileNotFoundError(
            f"Normalizer not found at {normalizer_path}\n"
            f"Run: uv run python -m scripts.generate_dataset"
        )
    
    normalizer = DataNormalizer.load(normalizer_path)
    data_normalized = normalizer.normalize(data)
    
    return data_normalized, normalizer


class FixedDatasetIterator:
    """Iterator that samples from fixed dataset with replacement"""
    
    def __init__(self, data, batch_size):
        self.data = data
        self.batch_size = batch_size
        self.n_samples = len(data)
    
    def __iter__(self):
        """Reset iterator"""
        return self
    
    def __next__(self):
        """Sample random batch from dataset"""
        indices = torch.randint(
            0,
            self.n_samples,
            (self.batch_size,)
        )
        return self.data[indices]
