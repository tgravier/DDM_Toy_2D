import torch
from pathlib import Path


class DataNormalizer:
    """Standardize data to mean=0, std=1"""
    
    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std
    
    @staticmethod
    def from_data(data):
        """Compute and store normalization stats from data"""
        mean = data.mean(dim=0, keepdim=True)
        std = data.std(dim=0, keepdim=True)
        std = torch.clamp(std, min=1e-6)
        return DataNormalizer(mean=mean, std=std)
    
    def normalize(self, x):
        """Normalize x to mean=0, std=1"""
        if self.mean is None or self.std is None:
            raise ValueError("Normalizer not fitted. Use from_data() first.")
        return (x - self.mean) / self.std
    
    def denormalize(self, x):
        """Reverse normalization"""
        if self.mean is None or self.std is None:
            raise ValueError("Normalizer not fitted. Use from_data() first.")
        return x * self.std + self.mean
    
    def save(self, path):
        """Save normalization stats"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'mean': self.mean,
            'std': self.std,
        }, path)
    
    @staticmethod
    def load(path):
        """Load normalization stats"""
        data = torch.load(path)
        return DataNormalizer(
            mean=data['mean'],
            std=data['std'],
        )
