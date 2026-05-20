# Distributional Diffusion Models (2D Toy Experiment)

This repository implements the **2D toy experiment** from the ICML 2025 paper:

> **"Distributional Diffusion Models with Scoring Rules"**  
> Google DeepMind Paris Research
> Valentin De Bortoli et al

## Paper Overview

### Core Idea

Traditional diffusion models learn **point estimates** $\hat{x}_0(t, x_t)$ - predicting a single most likely x₀. This creates:
- **Mode collapse** on multimodal posteriors
- **Poor uncertainty quantification**
- **Failure under coarse discretization** (few denoising steps)

**Distributional Diffusion Models** instead learn entire posterior distributions:
- Output M particles $\{\hat{x}_{0,i}(t, x_t, \xi_i)\}_{i=1}^M$ from stochastic predictions
- Use **Generalized Energy Score (GES)** loss to optimize distributional quality
- Enable proper uncertainty estimates and coverage across multimodal targets

### The Generalized Energy Score Loss

$$L_{GES}(\hat{x}, x_0) = \frac{1}{M}\sum_{i=1}^M |\hat{x}_{0,i} - x_0|^\beta - \lambda \frac{1}{M(M-1)}\sum_{i \neq j} |\hat{x}_{0,i} - \hat{x}_{0,j}|^\beta$$

- **First term** (Reconstruction): Particles close to true x₀
- **Second term** (Diversity): Particles spread across posterior, controlled by λ
- **β parameter**: Controls sensitivity to distance (β=2 for L2; β=0.1 compresses range)

---

## 2D Toy Experiment

### Setup

**Target Distribution** (Bimodal Gaussian Mixture):
$$p_0 = 0.5 \mathcal{N}(\mu_1, \sigma^2 I) + 0.5 \mathcal{N}(\mu_2, \sigma^2 I)$$

where:
- $\mu_1 = (3, 3)$, $\mu_2 = (-3, 3)$
- $\sigma = 0.5$ (narrow modes)
- Dataset: 102,400 samples (standardized to N(0,1))

### Three Models (Figure 3 Comparison)

| Model | Type | Loss | M (particles) | β | λ | Purpose |
|-------|------|------|---------------|---|---|---------|
| **DDIM** | Point estimate | MSE | 1 | - | - | Baseline |
| **DDM-β=2** | Distributional | GES | 32 | 2.0 | 0.0 | Hybrid (no diversity) |
| **DDM-β=0.1** | Distributional | GES | 32 | 0.1 | 1.0 | Proposed (with diversity) |

### Evaluation: Maximum Mean Discrepancy (MMD)

Quantifies distance between generated and target distributions:

$$\text{MMD}^2(S_{\text{gen}}, S_{\text{target}}) = \mathbb{E}[K(X,X')] - 2\mathbb{E}[K(X,Y)] + \mathbb{E}[K(Y,Y')]$$

where $K(x,y) = \exp\left(-\frac{\|x-y\|^2}{2\sigma^2}\right)$ (RBF kernel with σ=1)

**Interpretation:**
- MMD ≈ 0: Perfect match to target
- Lower MMD = Better sample quality and mode coverage
- MMD across reverse_steps shows robustness to discretization
- MMD across churn parameter (ε) shows robustness to stochasticity

---

## Experiments: Which Figures We Reproduce

| Figure | Experiment | Script | Tests |
|--------|-----------|--------|-------|
| **Figure 3** | Reverse discretization steps | `sweep_steps.py` | steps ∈ {2, 5, 10, 20, 50, 100} across all 3 models |
| **Figure 4** | Stochasticity (churn) sweep | `sweep_churn_steps.py` | steps × churn: 6 step levels × 6 churn values |

Both measure **MMD (Maximum Mean Discrepancy)** to quantify sample quality vs target distribution.

---

## Engineering Challenges & Solutions

Faithfully reproducing this paper required solving several non-trivial implementation challenges that the paper's mathematical formulation doesn't address:

### 1. **β=0.1 Numerical Instability**
- **Problem:** For d^0.1, tiny d→1 (no signal), large d→explodes
- **Solution:** Clamp distances to [1e-6, 1e3] BEFORE exponentiation, add NaN safeguard
- **File:** [src/training/losses.py](src/training/losses.py#L42-L68)

### 2. **Particle Vectorization**
- **Problem:** Training and sampling handled particles differently (1 vs M particles)
- **Solution:** Always vectorize as (B,M,2)→(B*M,2) for batch processing, unvectorize output
- **Files:** [src/training/ddm_trainer.py](src/training/ddm_trainer.py), [src/models/distributional_mlp.py](src/models/distributional_mlp.py)

### 3. **Data Normalization**
- **Problem:** Raw data (3,3)±0.5 mismatches diffusion schedule's N(0,1) assumption
- **Solution:** Compute normalizer from data, standardize everywhere (training, sampling, MMD)
- **File:** [src/utils/normalizer.py](src/utils/normalizer.py)

### 4. **Architecture Precision**
- **Problem:** Paper says "hidden_dim = 64" but initial code used 32
- **Solution:** Match exactly: time_embedding=2048D, hidden=64, 9-layer structure
- **Files:** All configs in [configs/](configs/)

### 5. **Hyperparameter Fidelity**
- **Problem:** Adam (β₁=0.9, β₂=0.999, ε=1e-8), warmup=100 steps linear (not cosine)
- **Solution:** Use exact parameters specified in paper
- **File:** [src/training/scheduler.py](src/training/scheduler.py)

### 6. **Equation (4) Posterior**
- **Problem:** Complex coefficient formulas r_{i,j}(s,t) with churn ε
- **Solution:** Implement exactly with all r-coefficients
- **File:** [src/diffusion/sampler.py](src/diffusion/sampler.py#L50-L100)

---

## What the Paper Leaves to Implementation

Key details specified mathematically but requiring engineering:

### Generalized Energy Score Loss
```python
# GES requires: (1) clamping [1e-6, 1e3], (2) NaN safeguard, (3) correct particle vectorization
def generalized_energy_score(predictions, target, beta, lambda_):
    # predictions: (B, M, D)
    recon_dist = torch.clamp(torch.norm(predictions - target, p=2, dim=2), 1e-6, 1e3)
    pairwise_dist = torch.clamp(..., 1e-6, 1e3)  # pairwise distances
    loss = (recon_dist ** beta).mean() - (lambda_ / M(M-1)) * (pairwise_dist ** beta).mean()
    return torch.tensor(0.0) if torch.isnan(loss) else loss
```
**See:** [src/training/losses.py](src/training/losses.py)

### Exponential Moving Average (EMA)
- Paper: "We use EMA with decay 0.99" (no implementation details!)
- We implement: Shadow parameters, update after each optimizer step, swap for evaluation
- **See:** [src/training/ema.py](src/training/ema.py)

### RBF Kernel for MMD
- Paper specifies σ=1 but not bandwidth selection rationale
- Typical in 2D: scales with data spread (~2 units in [-5,5] range)
- **See:** [src/evaluation/metrics.py](src/evaluation/metrics.py)

---

## Usage

### 1. Generate Normalized Dataset

```bash
uv run python -m scripts.generate_dataset
```

**Creates:**
- `outputs/dataset/train_data.pt` (102,400 samples, standardized)
- `outputs/dataset/normalizer.pt` (mean/std statistics)

**Output:**
```
Generating dataset with 102400 points...
✓ Dataset saved to outputs/dataset/train_data.pt
  Shape: torch.Size([102400, 2])
  Mean: tensor([...])
  Std: tensor([...])
✓ Normalizer saved to outputs/dataset/normalizer.pt
```

### 2. Train All Three Models (Parallel)

```bash
uv run python -m scripts.train_parallel
```

**Features:**
- Launches MSE, DDM_MSE, DDM training in parallel
- Live progress bars for each model
- Logs to `outputs/logs/train_{mse,ddm_mse,ddm}.log`
- Saves checkpoints + normalizers every 100k steps

**Training will take ~1-2 hours per model on GPU**

### 3. Evaluate Models (Sweep over Reverse Steps)

```bash
uv run python -m scripts.sweep_steps
```

**Tests:** steps ∈ {2, 5, 10, 20, 50, 100}  
**Output:**
- `outputs/logs/steps_sweep.csv` (MMD values)
- Plots comparing all 3 models

### 4. 2D Parameter Sweep (Steps × Churn)

```bash
uv run python -m scripts.sweep_churn_steps
```

**Tests:** 
- steps ∈ {2, 5, 10, 20, 50, 100}
- churn ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}
- **36 combinations × 3 models = 108 evaluations**

**Output:**
- `outputs/logs/churn_steps_sweep_{mse,ddm_mse,ddm}.csv`
- Heatmaps showing MMD across both dimensions

---

## Key Files

```
configs/
  ├── base.py           # Master config (all shared hyperparams)
  ├── mse.py           # Classical DDIM config
  ├── ddm_mse.py       # Distributional β=2, λ=0
  └── ddm.py           # Distributional β=0.1, λ=1

src/
  ├── training/
  │   ├── ddm_trainer.py      # Distributional diffusion training
  │   ├── mse_trainer.py      # Classical MSE training
  │   ├── losses.py           # GES and MSE loss functions
  │   ├── scheduler.py        # Linear warmup scheduler
  │   └── ema.py              # Exponential moving average
  ├── diffusion/
  │   ├── sampler.py          # Equation (4) posterior sampling
  │   ├── forward.py          # Forward process x_t = α_t x_0 + σ_t ε
  │   └── schedule.py         # α_t, σ_t functions
  ├── models/
  │   ├── mlp.py              # Classical architecture
  │   ├── distributional_mlp.py  # Distributional variant
  │   └── embeddings.py       # Sinusoidal time embedding
  ├── data/
  │   ├── gaussian_mixture.py # Target distribution
  │   └── loader.py           # Load + normalize dataset
  ├── evaluation/
  │   ├── evaluate.py         # Model evaluation wrapper
  │   ├── metrics.py          # MMD computation
  │   └── visualization.py    # Plot utilities
  └── utils/
      ├── normalizer.py       # Data standardization
      ├── logger.py           # CSV logging
      └── device.py           # Device management

scripts/
  ├── generate_dataset.py         # Create + normalize dataset
  ├── train.py                    # Single model training entry point
  ├── train_parallel.py           # Parallel 3-model training
  ├── sweep_steps.py              # Figure 3: Reverse steps sweep
  ├── sweep_churn_steps.py        # 2D churn × steps sweep
  └── test_normalizer.py          # Verify normalization
```

---

## Key Hyperparameters (All Paper-Specified)

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Training** | |
| num_steps | 100,000 | Total training iterations |
| batch_size | 128 | Per model |
| learning_rate | 1e-3 | Adam lr |
| Adam β₁ | 0.9 | Not default! |
| Adam β₂ | 0.999 | Critical for convergence |
| Adam ε | 1e-8 | Standard, but must be exact |
| warmup_steps | 100 | Linear ramp (not cosine) |
| grad_clip_norm | 1.0 | Clip by global norm |
| EMA_decay | 0.99 | For checkpoint smoothing |
| **Architecture** | |
| time_embedding_dim | 2048 | Sinusoidal encoding |
| hidden_dim | 64 | Backbone layers |
| num_particles | 32 | M in paper (distributional only) |
| **Loss** | |
| β (DDM) | 0.1 | Distance exponent |
| λ (DDM) | 1.0 | Diversity weight |
| β (DDM_MSE) | 2.0 | Hybrid variant |
| λ (DDM_MSE) | 0.0 | No diversity |
| **Evaluation** | |
| reverse_steps | {2, 5, ..., 100} | Discretization levels |
| num_samples | 4,096 | For MMD computation |
| mmd_sigma | 1.0 | RBF kernel bandwidth |
| churn | {0, 0.2, ..., 1.0} | Stochasticity level |

---

## References & Scope

### Scope: 2D Toy Experiment Only

This repository implements **only the 2D toy experiment (Figures 3 & 4)** from the paper. It does **NOT** include:
- Higher-dimensional experiments
- Image generation tasks
- Implementation of other paper components

The 2D toy is the most self-contained, reproducible part of the paper, serving as proof-of-concept for DDM core ideas.

### Citation

If you use this code or refer to the paper, cite:

```bibtex
@inproceedings{ddm2025,
  title={Distributional Diffusion Models with Scoring Rules},
  author={De Bortoli, Valentin and Galashov, Alexandre and Guntupalli, J. Swaroop and Zhou, Guangyao and Murphy, Kevin and Gretton, Arthur and Doucet, Arnaud},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025},
  organization={PMLR},
  note={2D toy experiment implementation: https://github.com/tgravier/DDM_Toy_2D/}
}
```

Or acknowledge as: *"Implementation of the 2D toy experiment from 'Distributional Diffusion Models with Scoring Rules' (ICML 2025, Google DeepMind)"*

### Related Work

- **Energy Scores:** Gneiting & Raftery (2007) "Strictly Proper Scoring Rules, Prediction, and Estimation"
- **Kernel MMD:** Gretton et al. (2012) "Kernel Two-Sample Test and its Extensions"
- **Diffusion Models:** Ho et al. (2020), Song et al. (2021) - foundational work
- **Flow Matching:** Liphardt et al. (2024), Albergo & Vanden-Eijnden (2024)

---

## Lessons for Reproducibility Research

1. **Details matter immensely:** Small hyperparameter changes (hidden_dim, warmup schedule, Adam params) can make training fail completely
2. **Numerical stability requires engineering:** Small β values need explicit clamping - not a theoretical issue, a practical one
3. **Test each component:** Vectorization bugs, normalization, posterior equations - debug piece by piece
4. **Paper specifications are sparse:** Architecture details scattered across text; must read very carefully
5. **Distributional training is tricky:** Particle handling must be consistent across training and sampling
