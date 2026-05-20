"""
Quick test to verify MMD implementation and sweep_steps
"""
import torch
from src.data.gaussian_mixture import GaussianMixture, GaussianMixtureConfig
from src.evaluation.metrics import compute_mmd

# Generate exact mixture
cfg = GaussianMixtureConfig()
dataset = GaussianMixture(cfg)

# Sample from posterior at different timesteps
print("=" * 60)
print("Testing MMD Implementation")
print("=" * 60)

# Generate two sets of samples
samples_1 = dataset.sample(1000)
samples_2 = dataset.sample(1000)

# Test 1: Same distribution should have MMD ≈ 0
mmd_same = compute_mmd(samples_1, samples_1, sigma=1.0)
print(f"\nTest 1 - Same distribution: MMD² = {mmd_same:.6f}")
print(f"  ✓ PASS" if mmd_same < 0.001 else f"  ✗ FAIL (expected << 0.001)")

# Test 2: Different distributions should have MMD > 0
mmd_diff = compute_mmd(samples_1, samples_2, sigma=1.0)
print(f"\nTest 2 - Different samples: MMD² = {mmd_diff:.6f}")
print(f"  ✓ PASS" if 0.001 < mmd_diff < 0.1 else f"  ✗ FAIL (expected 0.001 < MMD < 0.1)")

# Test 3: Shifted distribution
mu1_orig = dataset.mu1.clone()
mu2_orig = dataset.mu2.clone()

dataset.mu1 = torch.tensor([4.0, 4.0])  # Shift first mode
dataset.mu2 = torch.tensor([-4.0, 4.0])  # Keep second mode

samples_shifted = dataset.sample(1000)
mmd_shifted = compute_mmd(samples_1, samples_shifted, sigma=1.0)
print(f"\nTest 3 - Shifted distribution: MMD² = {mmd_shifted:.6f}")
print(f"  ✓ PASS" if mmd_shifted > mmd_diff else f"  ✗ FAIL (expected > random MMD)")

# Restore original
dataset.mu1 = mu1_orig
dataset.mu2 = mu2_orig

print("\n" + "=" * 60)
print("Testing Model Predictions")
print("=" * 60)

# Test that distributional model outputs correct shapes
from src.models.distributional_mlp import DistributionalMLP

model = DistributionalMLP(hidden_dim=32)
B, M = 64, 32

x = torch.randn(B, 2)
t = torch.rand(B)
xi = torch.randn(B, M, 2)

predictions = model(x, t, xi)
print(f"\nDistributionalMLP output shape: {predictions.shape}")
print(f"  Expected: ({B}, {M}, 2)")
print(f"  ✓ PASS" if predictions.shape == (B, M, 2) else f"  ✗ FAIL")

# Test averaging for sampling
x0_hat = predictions.mean(dim=1)
print(f"\nAveraged predictions shape: {x0_hat.shape}")
print(f"  Expected: ({B}, 2)")
print(f"  ✓ PASS" if x0_hat.shape == (B, 2) else f"  ✗ FAIL")

print("\n" + "=" * 60)
print("All tests completed!")
print("=" * 60)
