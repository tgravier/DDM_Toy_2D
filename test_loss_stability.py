"""
Test loss balance and numerical stability
"""
import torch
from src.training.losses import generalized_energy_score

print("=" * 70)
print("Testing Generalized Energy Score with different betas and lambdas")
print("=" * 70)

B, M, D = 64, 32, 2

# Create test data
predictions = torch.randn(B, M, D)
target = torch.randn(B, D)

# Test 1: beta=0.1, lambda=1.0 (your config)
print("\n[Config 1] beta=0.1, lambda=1.0 (DDM config)")
loss1 = generalized_energy_score(predictions, target, beta=0.1, lambda_=1.0)
print(f"  Loss value: {loss1.item():.6f}")
print(f"  Has NaN: {torch.isnan(loss1).item()}")

# Test 2: beta=2.0, lambda=0.0 (MSE config)
print("\n[Config 2] beta=2.0, lambda=0.0 (MSE config)")
loss2 = generalized_energy_score(predictions, target, beta=2.0, lambda_=0.0)
print(f"  Loss value: {loss2.item():.6f}")
print(f"  Has NaN: {torch.isnan(loss2).item()}")

# Test 3: Analyze loss components for beta=0.1
print("\n[Analysis] Breaking down loss components for beta=0.1, lambda=1.0:")
predictions_test = torch.randn(B, M, D)
target_test = torch.randn(B, D)

# Manual computation
recon_dist = torch.norm(predictions_test - target_test.unsqueeze(1), dim=-1)
recon_dist_clamped = torch.clamp(recon_dist, min=1e-6, max=1e3)
reconstruction_raw = (recon_dist_clamped ** 0.1).mean()

pairwise_dist = torch.cdist(predictions_test, predictions_test, p=2)
pairwise_dist_clamped = torch.clamp(pairwise_dist, min=1e-6, max=1e3)
pairwise_powered = pairwise_dist_clamped ** 0.1

mask = 1 - torch.eye(M, device=predictions_test.device)
pairwise_masked = pairwise_powered * mask
diversity_raw = (pairwise_masked.sum(dim=(-1, -2)) / (M * (M - 1))).mean()

loss_computed = reconstruction_raw - 1.0 * diversity_raw

print(f"  Reconstruction term (β=0.1): {reconstruction_raw.item():.6f}")
print(f"  Diversity term (λ=1.0):     {diversity_raw.item():.6f}")
print(f"  Loss (recon - λ*div):       {loss_computed.item():.6f}")
print(f"  Ratio (div/recon):          {(diversity_raw / reconstruction_raw).item():.6f}")

# Test 4: Loss gradient stability
print("\n[Gradient Test] Checking gradient stability:")
pred_grad = torch.randn(B, M, D, requires_grad=True)
targ_grad = torch.randn(B, D)

loss_grad = generalized_energy_score(pred_grad, targ_grad, beta=0.1, lambda_=1.0)
loss_grad.backward()

print(f"  Mean |gradient|:   {pred_grad.grad.abs().mean().item():.6f}")
print(f"  Max |gradient|:    {pred_grad.grad.abs().max().item():.6f}")
print(f"  Has NaN gradients: {torch.isnan(pred_grad.grad).any().item()}")
print(f"  Has Inf gradients: {torch.isinf(pred_grad.grad).any().item()}")

# Test 5: Case with very close particles (should give high diversity reward)
print("\n[Test 5] Close particles (low diversity - should be penalized):")
pred_close = target_test.unsqueeze(1).expand(B, M, D) + 1e-5 * torch.randn(B, M, D)
loss_close = generalized_energy_score(pred_close, target_test, beta=0.1, lambda_=1.0)
print(f"  Loss (close particles): {loss_close.item():.6f}")

# Test 6: Case with far particles (should give low diversity reward)
print("\n[Test 6] Far particles (high diversity - should be rewarded):")
pred_far = target_test.unsqueeze(1).expand(B, M, D) + 100.0 * torch.randn(B, M, D)
loss_far = generalized_energy_score(pred_far, target_test, beta=0.1, lambda_=1.0)
print(f"  Loss (far particles): {loss_far.item():.6f}")

print("\n" + "=" * 70)
