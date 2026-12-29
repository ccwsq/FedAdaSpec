# MT-FedSPA: Module-wise Tucker FedSPA for ResNet and Transformer under Heterogeneous Privacy and Non-IID Data

MT-FedSPA is an architecture-generalized extension of **FedSPA** (KDD 2026, *Learning in the Right Subspace: Personalized Differential Private Federated Learning with Noise Filtering*).

> Personalized in FedSPA refers to **personalized differential privacy budgets** \(\varepsilon_k\) per client, not personalized client models. MT-FedSPA trains one **shared global model**.

## Motivation

FedSPA treats an entire local model as one matrix \(\tilde\theta_k\in\mathbb{R}^{M\times N}\), performs a whole-model SVD, clusters clients with GMM on singular values, and projects cluster models onto one global consensus subspace. That design is natural for shallow SimpleDNN/SimpleCNN models but does not transfer directly to ResNet or Transformer models:

- deep models contain heterogeneous 4D convolution tensors and 2D attention/MLP matrices;
- whole-model SVD is expensive and has no layer-wise physical meaning;
- Non-IID data shifts singular spectra, so raw spectra may cluster clients by data distribution rather than privacy noise;
- naive residual weighting can over-suppress high-noise clients that carry unique global data coverage.

MT-FedSPA addresses these points by transforming FedSPA into a **module-level spectral-tensor consensus framework**.

## Method Overview

### 1. Architecture-agnostic module adapter

- ResNet Conv2d weight \((C_{out},C_{in},k_h,k_w)\) is reshaped to \((C_{out},C_{in}k_hk_w)\);
- Transformer Q/K/V/O and MLP fc1/fc2 projections are already 2-D matrices;
- BN/LN/bias/embedding/positional encodings and residual identity paths are outside the spectral projection;
- ResNet-18 validation uses GroupNorm because Opacus does not support BatchNorm in training mode and BN running statistics would depend on private data.

### 2. Client side

Each client trains locally with Opacus DP-SGD (Poisson sampling + flat clipping, RDP accounting). For every spectral module \(l\), it computes the local update

\[
\Delta W_{k,l} = W_{k,l}^{\text{local}} - W_l^{\text{global}}
\]

and performs SVD \(\Delta W_{k,l}\approx U_{k,l}\Sigma_{k,l}V_{k,l}^\top\). Only low-rank factors and a compact spectral descriptor are uploaded. Using local updates (instead of full weights) prevents shared global/pretrained weights from dominating the spectrum on deep models; `--svd-target model` is also supported for a faithful full-model variant.

From the singular values, each module produces normalized spectral features:

- noise-floor proxy \(\hat\eta_{k,l}=\mathrm{median}(\sigma_{\text{tail half}})/(\sigma_1+\epsilon)\);
- normalized effective rank;
- normalized spectral entropy;
- top-1 energy ratio and tail energy ratio.

### 3. Server aggregation

1. **GMM clustering**: standardized weighted spectral descriptors are clustered by a regularized diagonal GMM. Layer importance \(\omega_l\) is computed from DP-protected aggregate update energy (or uniform).
2. **Within-cluster weighting**:
   \[
   a_{k,l}=\frac{n_k(1+\kappa\hat\eta_{k,l})^{-\delta}}{\sum_{j\in\mathcal C_g}n_j(1+\kappa\hat\eta_{j,l})^{-\delta}},\qquad
   \bar W_{g,l}=\sum_{k\in\mathcal C_g}a_{k,l}\Delta W_{k,l}.
   \]
3. **Per-module Tucker two-sided consensus projection**: stack cluster means into \(\mathcal T_l\in\mathbb R^{G\times m_l\times n_l}\), compute HOSVD/Tucker output/input bases \(U_l,V_l\) by energy threshold, and project
   \[
   \widehat W_{g,l}=U_lU_l^\top\bar W_{g,l}V_lV_l^\top.
   \]
4. **Structural and noise factors**: normalized projection residual gives \(s_g=1/(1+r_g^{\text{norm}})\); GMM/spectral noise score gives \(n_g=1/(1+\eta_g^{\text{norm}})\).
5. **Sample-prior trust-region cluster weights**:
   \[
   \tilde w_g=\frac{p_g s_g^{\beta} n_g^{\gamma}}{\sum_h p_h s_h^{\beta} n_h^{\gamma}},\qquad
   w_g=(1-\lambda)p_g+\lambda\tilde w_g.
   \]
   Default: \(\beta=\gamma=0.5,\ \lambda=0.5\).
6. **Broadcast**: spectral modules are updated by \(W_l^{t+1}=W_l^t+\sum_g w_g\widehat W_{g,l}\) in update mode; non-matrix parameters are aggregated separately with cluster and within-cluster sample/noise weights.

All server operations are post-processing of differentially private client outputs and consume no extra privacy budget.

## Relation to Other CCF-A Work

| Work | Venue | Borrowed idea in MT-FedSPA |
|---|---|---|
| FedSPA (Liao et al.) | KDD 2026 | Spectral descriptors, GMM clustering, consensus subspace projection, residual/noise-aware weighting, DP post-processing |
| PFA: Projected Federated Averaging with Heterogeneous DP | PVLDB 2021 | Low-noise reliability can anchor/weight consensus subspace construction (optional extension) |
| FedCEO: Clients Collaborate | ICML 2025 | Tensor low-rank proximal collaboration; per-module Tucker decomposition |
| FedDPA: Dynamic Personalized FL with Adaptive DP | NeurIPS 2023 | Layer-wise importance/Fisher-style weighting for descriptors, rank budget and residuals |
| Differentially Private FL with Local Regularization and Sparsification | CVPR 2022 | Motivation for optional local spectral regularization/sparsification |
| DP-FedSAM | CVPR 2023 | Motivation for optional flatness-aware local training in future work |

MT-FedSPA preserves the FedSPA skeleton (about 7/10 conceptual similarity) and is explicitly positioned as an architecture-generalized extension rather than a completely unrelated paradigm.

## Repository Layout

```text
mt_fedspa/
  datasets.py      # MNIST/CIFAR-10 loaders and Dirichlet Non-IID partition
  models.py        # ResNet-18 (GroupNorm), generic Conv2d/Linear matrix adapter
  aggregation.py   # client SVD payload + MT-FedSPA server aggregation + FedAvg baseline
  runner.py        # Opacus DP-SGD federated runner / CLI
scripts/
  run_local_validation.py  # local ResNet-18 MNIST + CIFAR-10 validation preset
tests/
  test_aggregation.py      # CPU unit tests for spectral features and aggregation
results/local_validation/  # local validation JSONs, logs, summary and curve
```

## Environment

Validated with the `dp` conda environment:

- Python 3.8.20
- torch 2.4.0+cu124, torchvision 0.19.0+cu124
- opacus 1.5.4
- scikit-learn 1.3.2, numpy 1.24.4
- Local GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB)

Install requirements:

```bash
pip install -r requirements.txt
```

## Running

Unit tests (CPU):

```bash
python -m unittest discover -s tests -v
```

Local ResNet-18 validation on MNIST and CIFAR-10:

```bash
python -u scripts/run_local_validation.py
```

Single run example:

```bash
python -m mt_fedspa.runner \
  --dataset mnist --model resnet18 --norm group --method mt_fedspa \
  --svd-target update --clients 4 --alpha 0.5 \
  --noise-multipliers 0.001,0.003,0.01,0.03 \
  --rounds 6 --local-steps 16 --batch-size 32 --eval-batch-size 256 \
  --lr 0.1 --clusters 2 --beta 0.5 --gamma 0.5 --lam 0.5 \
  --svd-energy 0.999 --tucker-energy 0.98 --eval-every 1 --eval-initial
```

Options include `--method fedavg` for a sample-weighted FedAvg baseline on reconstructed SVD factors, and `--svd-target model` for full-model spectral extraction. For 4 GB local GPU experiments, `--grad-sample-mode ew` is used because Opacus requires expanded-weights mode for GroupNorm.

## Local ResNet-18 Validation Results

Configuration: ResNet-18 with GroupNorm, scratch initialization, K=4, Dirichlet \(\alpha=0.5\), local DP-SGD with heterogeneous noise multipliers `[0.001, 0.003, 0.01, 0.03]`, T=6, local_steps=16, batch=32, update-mode SVD (\(E_{\text{SVD}}=0.999\), \(E_{\text{Tucker}}=0.98\)), β=γ=0.5, λ=0.5, seed 42.

| Dataset | Initial acc | R1 | R2 | R3 | R4 | R5 | R6 (final) | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 12.25% | 50.64% | 74.20% | 80.95% | 87.52% | 87.87% | **89.20%** | 193.1 s |
| CIFAR-10 | 10.04% | 14.63% | 20.52% | 22.75% | 19.35% | 26.64% | **27.67%** | 169.7 s |

![Local validation curves](results/local_validation/training_curves.png)

At the final round, the estimated per-client noise scores \(\hat\eta_k\) were:

- MNIST: `[0.0687, 0.1782, 0.4594, 0.5554]`, matching the noise ordering `[0.001, 0.003, 0.01, 0.03]`; GMM split low-noise `{0,1}` vs high-noise `{2,3}`; cluster sample shares `[0.435,0.565]` and final weights `[0.409,0.591]`.
- CIFAR-10: `[0.0581, 0.1233, 0.2967, 0.5038]`; same low/high-noise split; sample shares `[0.789,0.211]` and final weights `[0.774,0.226]`.

### Important validation caveat

This is a **functional and learning validation**, not a privacy–utility benchmark. On the 4 GB RTX 3050 Ti, full ResNet-18 (11.7M parameters) can only use batch size 32. At realistic DP noise multipliers \(\sigma\sim 0.3\text{--}2.0\), Opacus DP-SGD noise dominates the huge parameter space and test accuracy stays near chance; therefore the validation runs used deliberately small heterogeneous noise multipliers to exercise the full pipeline and verify that the spectral noise estimator recovers their ordering. The resulting RDP \(\varepsilon\) values are very large (about 5.3e7 / 5.9e6 / 5.2e5 / 5.2e4 for the four clients). Formal privacy–utility experiments require much larger batches/memory or smaller models/adapters.

## Multi-seed / Multi-alpha / Baseline Grid (CIFAR-10, ResNet-18)

After the single-seed validation, a 3-method × 3-seed × 3-alpha grid was run locally on CIFAR-10 with ResNet-18 (GroupNorm, scratch):

- Methods: `fedavg` (sample-weighted baseline), `fedspa` (module-wise FedSPA-style baseline: one-sided left subspace projection + residual/noise-dispersion weights without sample-prior trust region), `mt_fedspa` (ours);
- Seeds: 42, 43, 44;
- Dirichlet Non-IID alphas: 1.0, 0.5, 0.1 (smaller = more Non-IID);
- K=4, T=3, local_steps=16, batch=32, lr=0.1;
- Heterogeneous noise multipliers `[0.001, 0.003, 0.01, 0.03]`; update-mode SVD, `svd_energy=0.999`, `tucker_energy=0.98`, β=γ=0.5, λ=0.5;
- All 27 runs finished with rc=0; total wall time 2315 s (~38.6 min).

### Final test accuracy (%, mean ± std over 3 seeds)

| Dirichlet α | FedAvg | FedSPA-style baseline | MT-FedSPA (ours) |
|---:|---:|---:|---:|
| 1.0 (weak Non-IID) | **25.15 ± 3.79** | 23.60 ± 3.09 | 23.55 ± 2.52 |
| 0.5 (medium Non-IID) | **21.85 ± 2.25** | 16.68 ± 2.45 | 21.17 ± 0.51 |
| 0.1 (strong Non-IID) | **15.90 ± 2.47** | 15.39 ± 3.32 | 15.48 ± 1.72 |

Per-seed final accuracy (seed 42 / 43 / 44):

- α=1.0: FedAvg 21.19 / 28.75 / 25.50; FedSPA-style 22.52 / 21.20 / 27.09; MT-FedSPA 20.66 / 24.69 / 25.31;
- α=0.5: FedAvg 20.61 / 20.49 / 24.45; FedSPA-style 13.97 / 18.72 / 17.36; MT-FedSPA 20.60 / 21.59 / 21.33;
- α=0.1: FedAvg 13.31 / 16.15 / 18.24; FedSPA-style 16.80 / 11.60 / 17.77; MT-FedSPA 13.80 / 15.42 / 17.23.

![Accuracy by alpha](results/grid_cifar10_resnet18/accuracy_by_alpha.png)

### Grid observations

1. All methods degrade as Non-IID becomes stronger (α=1.0 → 0.5 → 0.1), consistent with the expected Non-IID difficulty;
2. **FedAvg remains the strongest mean baseline overall** in this short-run validation regime; MT-FedSPA is essentially tied at α=0.5 (21.17 vs 21.85, and with much lower variance 0.51 vs 2.25), but does not beat FedAvg at α=1.0 or α=0.1;
3. The module-wise FedSPA-style baseline is substantially worse at α=0.5/1.0, but comparable at α=0.1; this ablation suggests that simply replacing whole-model SVD with module SVD and one-sided projection is not sufficient—sample-prior trust region/Tucker/noise handling matter, though they still do not produce a win over FedAvg in these short runs;
4. The spectral noise score \(\hat\eta_k\) was strictly increasing with the true noise multiplier ordering in **27/27 runs**, confirming that the noise-measurement mechanism works;
5. The actual RDP \(\varepsilon\) values of this grid are about 2.6e4–2.6e7 because of the small noise multipliers used for functional learning; these results are mechanism/baseline validation, not a privacy–utility benchmark.

Raw data: `results/grid_cifar10_resnet18/` (`summary_grid.csv`, `aggregate_grid.csv`, per-run JSONs and logs, `accuracy_by_alpha.png`).

## From-Scratch CIFAR-10 Target-50% Local Run (No Pretraining)

Under the local RTX 3050 Ti 4 GB constraint, several training/efficiency improvements were added:

1. **Out-of-place ResNet BasicBlocks + non-inplace ReLU**, enabling Opacus `grad_sample_mode="hooks"` with GroupNorm (much faster than expanded-weights mode);
2. CIFAR-10 augmentation (RandomCrop + RandomHorizontalFlip);
3. Nesterov momentum and FedAvgM-style **server momentum** (`--server-momentum 0.5`);
4. Slower LR decay (`0.995`) and checkpoint/resume support (`--checkpoint-every`, `--resume-from`);
5. Step-1 cosine structure factor + residual re-injection (`0.1`);
6. Periodic CUDA cache cleanup for the 4 GB GPU.

All runs are from scratch (no pretrained weights), ResNet-18 + GroupNorm, K=4, α=0.5, update-mode SVD, heterogeneous noise multipliers `[0.001, 0.003, 0.01, 0.03]`.

| Stage | Rounds | Local steps | Server momentum | Final acc |
|---|---:|---:|---:|---:|
| Standard stem, aug, cosine/reinject, hooks | 40 | 32 | 0.0 | 44.64% |
| + Nesterov, server momentum 0.5, lr decay 0.995 | 45 | 32 | 0.5 | 48.09% |
| Resume from round-45 checkpoint | 60 | 32 | 0.5 | 49.80% |
| Resume from round-60 checkpoint | 70 | 32 | 0.5 | **50.07%** |

Selected test accuracy curve for the final resumed run:

- R5 30.37%, R10 34.74%, R15 38.38%, R20 41.77%, R25 45.07%, R30 44.36%, R35 45.45%, R40 47.84%, R45 48.09%, R50 48.45%, R55 47.89%, R60 49.80%, R65 49.81%, R70 **50.07%**.

At round 70, the spectral noise scores remained correctly ordered: `[0.1551, 0.2036, 0.4157, 0.5499]` for noise multipliers `[0.001, 0.003, 0.01, 0.03]`.

**Important caveat:** the local 4 GB GPU requires batch=32 for full ResNet-18; with realistic DP noise multipliers the full model is noise-dominated. These target-50% runs therefore use tiny noise multipliers `[0.001,0.003,0.01,0.03]` (RDP ε ~1e6–1e9) and are a **from-scratch learning/architecture validation**, not a privacy–utility benchmark. The result is also single-seed and only slightly above 50%; formal privacy–utility claims still require larger batches/GPUs and multi-seed evaluation.

Raw data: `results/target50/` (`summary.csv`, per-run JSONs and logs; `.pt` checkpoints are local-only and gitignored).

### Validation diagnostics notes

- In update mode, client noise scores correctly tracked the noise multipliers;
- with β=γ=0.5 and λ=0.5, the structural residual factor and the noise factor partially cancel, so final cluster weights remain close to sample shares;
- we observed that low-noise clusters can have larger relative Tucker residual because their genuine updates are higher-rank; tuning β, γ, λ and rank thresholds is an important next step.

## Step-1 Local Ablation: Cosine Structure Factor and Residual Re-injection

To address the observed anti-correlation between the Tucker projection residual and true noise level, two local modifications were implemented:

1. `--structure-mode cosine`: replace self-projection residual with cosine alignment between each projected cluster model and the projected consensus mean;
2. `--residual-reinject ρ`: re-inject a fraction ρ of the pre-projection cluster update into the projected update.

Local CIFAR-10 / ResNet-18 ablation at α=0.5, seeds 42/43/44 (same T=3, local_steps=16, batch=32, noise multipliers `[0.001,0.003,0.01,0.03]`):

| Variant | seed 42 | seed 43 | seed 44 | Mean ± std |
|---|---:|---:|---:|---:|
| FedAvg (from main grid) | 20.61 | 20.49 | 24.45 | 21.85 ± 2.25 |
| MT-FedSPA residual (existing) | 20.60 | 21.59 | 21.33 | 21.17 ± 0.51 |
| Cosine structure only | 20.53 | 20.40 | 19.61 | 20.18 ± 0.50 |
| Cosine + residual re-injection ρ=0.1 | 21.14 | 21.11 | 21.51 | **21.25 ± 0.22** |

Observations:

- cosine alignment alone did not fix the asymmetry: the low-noise cluster still had lower structural alignment in some seeds, reducing mean accuracy;
- residual re-injection ρ=0.1 recovered most of the loss and gave the lowest variance, but the mean (21.25) remains below FedAvg (21.85);
- therefore the structural-factor design is not solved yet; control-variate/drift correction or a redefined consensus-consistency measure remains necessary.

Raw data: `results/ablation_step1/` (`summary.csv`, per-run JSON/logs).

## Next Steps

1. Run larger-batch/multi-GPU privacy–utility experiments with realistic \(\sigma\) budgets;
2. Extend the current 3-method grid to PFA, FedCEO and FedDPA baselines with realistic large-batch privacy accounting;
3. Add Transformer/ViT validation using the same matrix-module adapter;
4. Tune structural/noise exponents and trust-region \(\lambda\), plus optional PFA low-noise anchoring and local spectral regularization;
5. Revisit per-module residual definition to avoid penalizing high-rank genuine updates.

## Citation

Base paper: Tianchi Liao et al., *Learning in the Right Subspace: Personalized Differential Private Federated Learning with Noise Filtering*, KDD 2026.
