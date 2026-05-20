"""
Test checkpoint loading - verify models and shapes match
"""
import torch
from pathlib import Path

from configs.mse import get_config as get_mse_config
from configs.ddm_mse import get_config as get_ddm_mse_config
from configs.ddm import get_config as get_ddm_config

from src.models.distributional_mlp import DistributionalMLP
from src.models.mlp import MLP


def test_checkpoint(name, config_func, model_class):
    """Test loading a checkpoint"""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print('='*60)
    
    cfg = config_func()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if name == "mse":
        model = model_class(
            hidden_dim=cfg.model.hidden_dim,
            time_dim=cfg.model.time_dim,
        ).to(device)
    else:
        model = model_class(
            hidden_dim=cfg.model.hidden_dim,
            time_dim=cfg.model.time_dim,
            xi_dim=cfg.model.xi_dim,
        ).to(device)
    
    checkpoint_path = Path(f"outputs/checkpoints/{name}.pt")
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return False
    
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"✅ Checkpoint loaded successfully")
        
        # Print model info
        print(f"   - hidden_dim: {cfg.model.hidden_dim}")
        print(f"   - time_dim: {cfg.model.time_dim}")
        if name != "mse":
            print(f"   - xi_dim: {cfg.model.xi_dim}")
            print(f"   - num_particles: {cfg.loss.num_particles}")
            print(f"   - beta: {cfg.loss.beta}, lambda: {cfg.loss.lambda_}")
        
        # Print some layer shapes
        print(f"\n   Layer shapes:")
        for name_layer, param in list(model.named_parameters())[:8]:
            print(f"     {name_layer}: {param.shape}")
        
        return True
    
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        return False


def main():
    print("╔" + "="*58 + "╗")
    print("║" + " "*10 + "CHECKPOINT VALIDATION TEST" + " "*20 + "║")
    print("╚" + "="*58 + "╝")
    
    tests = [
        ("mse", get_mse_config, MLP),
        ("ddm_mse", get_ddm_mse_config, DistributionalMLP),
        ("ddm", get_ddm_config, DistributionalMLP),
    ]
    
    results = {}
    for name, cfg_func, model_cls in tests:
        results[name] = test_checkpoint(name, cfg_func, model_cls)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    for name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"  {name:15} {status}")
    
    if all(results.values()):
        print("\n🎉 All checkpoints valid! Ready to run sweep_steps.")
    else:
        print("\n⚠️  Some checkpoints failed. Retrain with: uv run python -m scripts.train_parallel")


if __name__ == "__main__":
    main()
