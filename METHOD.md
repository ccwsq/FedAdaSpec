# MT-FedSPA Method

## 0. Positioning

MT-FedSPA is an architecture-generalized version of FedSPA for **heterogeneous personalized differential privacy (PDP) + Non-IID federated learning** on ResNet and Transformer models. The final output is one **shared global model**; “personalized” refers to per-client privacy budgets \(\varepsilon_k\), not per-client models.

Core changes from FedSPA:

1. whole-model SVD → module-level SVD (Conv2d reshaped to 2-D; Transformer linear projections stay 2-D);
2. raw singular values → normalized module spectral descriptors with layer importance;
3. single global left subspace → per-module Tucker two-sided consensus projection;
4. global residual weight → normalized module residual + explicit noise score + sample-prior trust region.

## 1. Problem Setup

- \(K\) clients; client \(k\) has local dataset \(\mathcal D_k\) of \(n_k\) samples drawn from a Non-IID distribution.
- Client \(k\) has its own privacy budget \((\varepsilon_k,\delta)\), giving a potentially different DP noise multiplier \(\sigma_k\).
- Goal: learn one shared global model \(\theta=\{\theta_l\}\) for the union of client data:
  \[\min_\theta \sum_{k=1}^K p_k \mathcal L_k(\theta),\qquad p_k=\frac{n_k}{\sum_h n_h}.\]
- The server does not need to receive \(\varepsilon_k\).

## 2. Architecture-agnostic Module Adapter

Every spectral module \(l\) is represented by a 2-D matrix \(W_l\in\mathbb R^{m_l\times n_l}\).

- **ResNet**: Conv2d kernel \((C_{out},C_{in},k_h,k_w)\) is reshaped to \((C_{out},C_{in}k_hk_w)\); linear layers are already 2-D; identity shortcuts are untouched; GroupNorm is recommended over BatchNorm for Opacus DP training.
- **Transformer/ViT**: Q/K/V/O and MLP fc1/fc2 are 2-D matrix modules; LayerNorm, bias, embedding and positional encoding are excluded from the spectral projection; the residual stream is untouched.

The classification head is excluded from the consensus projection and aggregated separately with the non-matrix parameters.

## 3. Client-side Update SVD and Spectral Descriptor

Each client trains its copy of the global model with Opacus DP-SGD (Poisson sampling, flat clipping, RDP accountant). For each spectral module \(l\), the client computes the local update

\[\Delta W_{k,l}=W_{k,l}^{\text{local}}-W_l^{\text{global}}.\]

Using local updates instead of full local weights avoids shared global/pretrained weights dominating the spectrum of deep models. (`--svd-target model` keeps a full-model variant for ablation.)

### 3.1 SVD compression

\[\Delta W_{k,l}\approx U_{k,l}\Sigma_{k,l}V_{k,l}^\top,\qquad \hat\theta_{k,l}\approx U_{k,l}\Sigma_{k,l}V_{k,l}^T.\]

Only top-\(r_l\) factors are uploaded; \(r_l\) is chosen by retaining a target fraction of singular-value energy (default validation uses 0.999 to avoid repeated truncation collapse).

### 3.2 Spectral features of a module

For sorted singular values \(\sigma_1\ge\cdots\ge\sigma_s\), define:

- noise-floor proxy: \[\hat\eta_{k,l}=\frac{\operatorname{median}(\sigma_{\lfloor s/2\rfloor:s})}{\sigma_1+\epsilon};\]
- energy probabilities \(q_i=\sigma_i^2/\sum_j\sigma_j^2\);
- normalized effective rank: \(r_{eff}/s\) with \(r_{eff}=\exp(-\sum_i q_i\log q_i)\) (+ \(\epsilon\) inside log);
- normalized spectral entropy;
- top-1 energy ratio \(q_1\);
- tail-half energy fraction.

The server aggregates these features across modules with layer importance \(\omega_l\) to form a compact client descriptor
\[s_k = \sum_l \omega_l f_{k,l} \quad(\text{plus weighted std of }\eta).\]

## 4. Server Aggregation

### 4.1 GMM clustering

Standardize descriptors and fit a regularized diagonal GMM with \(G\) components (default 2–3):
\[p(s_k)=\sum_{g=1}^G\pi_g\mathcal N(s_k\mid\mu_g,X_g),\quad \gamma_{kg}=\frac{\pi_g\mathcal N(s_k\mid\mu_g,X_g)}{\sum_i\pi_i\mathcal N(s_k\mid\mu_i,X_i)}.\]
Assign \(k\) to \(\arg\max_g\gamma_{kg}\). GMM noise dispersion \(D_g\) and confidence \(c_g\) are recorded as diagnostics; fallback sorted assignment is used if GMM produces empty clusters.

### 4.2 Within-cluster client weighting

For cluster \(\mathcal C_g\), module \(l\):
\[a_{k,l}=\frac{n_k(1+\kappa\hat\eta_{k,l})^{-\delta}}{\sum_{j\in\mathcal C_g}n_j(1+\kappa\hat\eta_{j,l})^{-\delta}},\qquad \bar W_{g,l}=\sum_{k\in\mathcal C_g}a_{k,l}\Delta W_{k,l}.\]
Default \(\delta=0.5,\kappa=1.0\). \(\delta=0\) reduces to sample-count weighting.

### 4.3 Per-module Tucker two-sided consensus projection

Form tensor \(\mathcal T_l\in\mathbb R^{G\times m_l\times n_l}\) with slices \(\bar W_{g,l}\). Compute mode-2 and mode-3 unfoldings:
\[T_l^{(2)}\in\mathbb R^{m_l\times Gn_l},\quad T_l^{(3)}\in\mathbb R^{n_l\times Gm_l}.\]
Take top left singular bases \(U_l\in\mathbb R^{m_l\times R_l^{out}}\), \(V_l\in\mathbb R^{n_l\times R_l^{in}}\) by energy threshold (or fixed max rank). Project:
\[\widehat W_{g,l}=U_lU_l^\top\bar W_{g,l}V_lV_l^\top.\]

### 4.4 Residual and noise factors

Normalized relative residual:
\[r_{g,l}=\frac{\|\widehat W_{g,l}-\bar W_{g,l}\|_F^2}{\|\bar W_{g,l}\|_F^2+\epsilon},\qquad R_g=\sum_l\omega_l r_{g,l}.\]
Noise score per cluster/module (sample-weighted average of client \(\hat\eta_{k,l}\)), then layer-aggregated:
\[\bar\eta_{g,l}=\sum_{k\in\mathcal C_g}\frac{n_k}{\sum_{j\in\mathcal C_g}n_j}\hat\eta_{k,l},\qquad \eta_g=\sum_l\omega_l\bar\eta_{g,l}.\]
Median-normalize across clusters: \(r_g^{norm}=R_g/(\mathrm{median}(R)+\epsilon)\), \(\eta_g^{norm}=\eta_g/(\mathrm{median}(\eta)+\epsilon)\), then
\[s_g=\frac1{1+r_g^{norm}},\qquad n_g=\frac1{1+\eta_g^{norm}}.\]

### 4.5 Sample-prior trust-region cluster weights

Cluster sample prior \(p_g=\sum_{k\in\mathcal C_g}n_k/\sum_h n_h\). Reliability reallocation:
\[\tilde w_g=\frac{p_g s_g^{\beta} n_g^{\gamma}}{\sum_h p_h s_h^{\beta} n_h^{\gamma}},\qquad w_g=(1-\lambda)p_g+\lambda\tilde w_g.\]
Default \(\beta=\gamma=0.5,\lambda=0.5\). In log space, \(\beta:\gamma\) controls the relative influence of structural Non-IID alignment vs privacy-noise reliability; \(\lambda\) limits how far weights may deviate from sample shares.

### 4.6 Global update and non-matrix parameters

For update-mode SVD:
\[W_l^{t+1}=W_l^t+\sum_{g=1}^G w_g\widehat W_{g,l}.\]
For model-mode SVD: \(W_l^{t+1}=\sum_g w_g\widehat W_{g,l}\).

Non-matrix parameters (GroupNorm/LayerNorm affine, biases, embedding, classifier head) use effective client weight
\[\alpha_k=w_{g(k)}\cdot\frac{n_k(1+\kappa\bar\eta_k)^{-\delta}}{\sum_{j\in\mathcal C_{g(k)}}n_j(1+\kappa\bar\eta_j)^{-\delta}},\]
and are aggregated as \(\sum_k\alpha_k\theta_k^{\text{nonmatrix}}\).

## 5. Privacy

- Local training uses Opacus DP-SGD with per-client noise multiplier \(\sigma_k\) and RDP accounting;
- Reconstruction, spectral features, GMM, Tucker projection, weighting and global aggregation operate only on post-DP client outputs; they are DP post-processing;
- BatchNorm is replaced by GroupNorm in the ResNet validation so no private running statistics are released;
- No raw local \(\varepsilon_k\) is required by the server.

## 6. Current Implementation Notes

- `mt_fedspa/aggregation.py` implements the full server algorithm and a sample-weighted FedAvg baseline.
- `mt_fedspa/runner.py` implements sequential federated Opacus DP-SGD training and evaluation.
- `scripts/run_local_validation.py` reproduces the local ResNet-18 MNIST/CIFAR-10 validation.
- On the 4 GB RTX 3050 Ti, full ResNet-18 can only use batch 32; realistic DP noise multipliers around 0.3–2.0 are noise-dominated and near chance. The local validation therefore uses small heterogeneous multipliers `[0.001,0.003,0.01,0.03]` to validate learning and spectral noise identification; this is not a privacy–utility benchmark. See README for the exact caveat and RDP \(\varepsilon\) values.

## 7. Baselines and Multi-alpha Validation

`mt_fedspa/aggregation.py` also implements two baselines using the same client spectral payloads:

- `fedavg`: sample-weighted average of reconstructed local update modules;
- `fedspa`: module-wise FedSPA-style baseline using sample-weighted cluster means, one-sided left consensus projection \(U U^\top\bar W\), and inverse residual + GMM noise-dispersion cluster weights without the sample-prior trust region.

A 3-method × 3-seed × 3-alpha ResNet-18 CIFAR-10 grid (\(\alpha\in\{1.0,0.5,0.1\}\), noise multipliers `[0.001,0.003,0.01,0.03]`, T=3, local_steps=16, batch=32) was completed locally. All 27 runs succeeded. Mean final accuracy (mean ± std over 3 seeds):

| α | FedAvg | FedSPA-style | MT-FedSPA |
|---:|---:|---:|---:|
| 1.0 | 25.15 ± 3.79 | 23.60 ± 3.09 | 23.55 ± 2.52 |
| 0.5 | 21.85 ± 2.25 | 16.68 ± 2.45 | 21.17 ± 0.51 |
| 0.1 | 15.90 ± 2.47 | 15.39 ± 3.32 | 15.48 ± 1.72 |

In this short-run validation regime, FedAvg remains the strongest mean baseline overall; MT-FedSPA is close and lower-variance at α=0.5, but does not surpass FedAvg. The spectral noise score correctly recovered the true noise ordering in 27/27 runs. These results are mechanism/baseline validation under non-realistic small noise multipliers (RDP \(\varepsilon\sim 2.6e4\text{--}2.6e7\)) and are not a privacy–utility claim.

## 8. Step-1 Structure-Factor Ablation

Two optional mechanisms were added:

- `--structure-mode cosine`: structural factor \(s_g\) is the layer-weighted cosine alignment between projected cluster model and projected consensus mean;
- `--residual-reinject ρ`: after Tucker projection, aggregate \((1-\rho)\widehat W_{g,l}+\rho\bar W_{g,l}\).

Local CIFAR-10 / ResNet-18 α=0.5 results (3 seeds): residual baseline 21.17±0.51; cosine only 20.18±0.50; cosine + ρ=0.1 21.25±0.22; FedAvg reference 21.85±2.25. Cosine alignment alone did not fix the structural asymmetry; residual re-injection helped variance but not enough to beat FedAvg. Further work should test drift-corrected structure factors (SCAFFOLD/FedDyn-style control variates) and residual error feedback (PowerSGD/FetchSGD-style memory).

## 9. Local From-Scratch Target-50% Improvements

To make full ResNet-18 from-scratch training practical on a 4 GB local GPU and reach 50% CIFAR-10 accuracy without pretraining:

- ResNet BasicBlock forward was rewritten out-of-place (and ReLU made non-inplace), so Opacus `grad_sample_mode="hooks"` works with GroupNorm;
- CIFAR RandomCrop/RandomHorizontalFlip augmentation;
- Nesterov momentum and FedAvgM-style server momentum 0.5;
- slower LR decay 0.995 and checkpoint/resume support;
- residual re-injection ρ=0.1 with cosine structural alignment;
- periodic CUDA cache cleanup.

Accuracy progression: T40/S32 44.64% → server momentum T45 48.09% → resumed T60 49.80% → resumed T70 **50.07%**. This is a single-seed from-scratch learning validation with tiny heterogeneous noise multipliers (actual RDP ε very large), not a privacy–utility result.
