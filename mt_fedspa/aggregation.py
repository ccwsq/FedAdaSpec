# -*- coding: utf-8 -*-
"""MT-FedSPA client spectral payloads and server-side aggregation."""
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch
from sklearn.mixture import GaussianMixture


@dataclass
class MTFedSPAConfig:
    n_clusters: int = 2
    beta: float = 0.5
    gamma: float = 0.5
    lam: float = 0.5
    delta_within: float = 0.5
    kappa_within_noise: float = 1.0
    svd_energy: float = 0.95
    svd_max_rank: int = 0
    tucker_energy: float = 0.90
    tucker_max_rank: int = 32
    layer_importance: str = "update_energy"
    structure_mode: str = "residual"
    residual_reinject: float = 0.0
    gmm_covariance: str = "diag"
    gmm_reg: float = 1e-2
    fedspa_tau: float = 1.0
    seed: int = 42

    def to_dict(self):
        return asdict(self)


def choose_svd_rank(singular_values, energy=0.95, max_rank=0):
    """Choose a rank whose retained singular-value energy reaches `energy`."""
    s = singular_values.detach().float()
    if s.numel() == 0:
        return 0
    s2 = s * s
    total = s2.sum().clamp_min(1e-30)
    cum = torch.cumsum(s2, dim=0)
    target = min(max(float(energy), 1e-6), 0.999999)
    r = int(torch.searchsorted(cum, target * total).item()) + 1
    r = max(1, min(r, s.numel()))
    if max_rank and int(max_rank) > 0:
        r = min(r, int(max_rank))
    return r


def spectral_features_from_s(singular_values):
    """Compact normalized spectral signature of one matrix module.

    Returns [eta, effective_rank_ratio, entropy_ratio, top1_energy, tail_energy].
    eta = median(tail half singular values) / sigma_1 is the noise-floor proxy.
    """
    s = singular_values.detach().float()
    n = int(s.numel())
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    s2 = s * s
    total = s2.sum().clamp_min(1e-30)
    p = s2 / total
    entropy = float(-(p * (p + 1e-12).log()).sum().item())
    erank = math.exp(entropy)
    tail = s[n // 2:]
    eta = float((torch.median(tail) / (s[0] + 1e-12)).item())
    top1_energy = float((s2[0] / total).item())
    tail_energy = float((s2[n // 2:].sum() / total).item())
    return [
        eta,
        erank / max(n, 1),
        entropy / max(math.log(max(n, 2)), 1e-12),
        top1_energy,
        tail_energy,
    ]


def make_client_payload(client_model, adapter, n_samples, cfg, noise_multiplier=None, local_loss=None, base_adapter=None):
    """Client-side SVD compression and compact spectral descriptor extraction.

    If base_adapter is provided, SVD is applied to the local module update
    Delta W = W_local - W_global. This avoids shared global/pretrained weights
    dominating the spectrum of deep ResNet/Transformer modules.
    """
    factors = []
    module_features = []
    svd_ranks = []
    for l in range(len(adapter)):
        w = adapter.get_matrix(l).detach().float()
        if base_adapter is not None:
            w = w - base_adapter.get_matrix(l).detach().float().to(w.device)
        # Full SVD is used to obtain reliable tail/noise-floor statistics.
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        feats = spectral_features_from_s(s)
        module_features.append(feats)
        r = choose_svd_rank(s, cfg.svd_energy, cfg.svd_max_rank)
        svd_ranks.append(int(r))
        factors.append((u[:, :r].detach().contiguous(), s[:r].detach().contiguous(), vh[:r, :].detach().contiguous()))
    return {
        "n": int(n_samples),
        "factors": factors,
        "module_features": module_features,
        "svd_ranks": svd_ranks,
        "nonmatrix": adapter.get_nonmatrix_cpu(),
        "noise_multiplier_true": None if noise_multiplier is None else float(noise_multiplier),
        "local_loss": None if local_loss is None else float(local_loss),
    }


def _reconstruct(u, s, vh):
    return (u * s.unsqueeze(0)) @ vh


def _top_left_basis(matrix, energy_target=0.90, max_rank=32):
    """Top left singular vectors of a module unfolding."""
    u, s, _ = torch.linalg.svd(matrix.detach().float(), full_matrices=False)
    r = choose_svd_rank(s, energy_target, max_rank)
    return u[:, :r].contiguous()


def _fallback_clusters(eta_mean, n_clusters):
    k = len(eta_mean)
    order = np.argsort(np.asarray(eta_mean))
    groups = np.array_split(order, n_clusters)
    labels = np.zeros(k, dtype=np.int64)
    for g, idx in enumerate(groups):
        labels[idx] = g
    return labels


def _fit_clusters(descriptor_std, eta_mean, cfg):
    k = descriptor_std.shape[0]
    g_target = min(max(1, int(cfg.n_clusters)), k)
    if g_target == 1:
        return np.zeros(k, dtype=np.int64), np.ones((k, 1), dtype=np.float64), np.zeros(1, dtype=np.float64), "single"
    try:
        gmm = GaussianMixture(
            n_components=g_target,
            covariance_type=cfg.gmm_covariance,
            reg_covar=float(cfg.gmm_reg),
            random_state=int(cfg.seed),
            n_init=2,
            max_iter=200,
        )
        gmm.fit(descriptor_std)
        labels = gmm.predict(descriptor_std).astype(np.int64)
        resp = gmm.predict_proba(descriptor_std).astype(np.float64)
        if len(np.unique(labels)) < g_target:
            raise RuntimeError("GMM produced an empty cluster")
        disp = np.zeros(g_target, dtype=np.float64)
        for g in range(g_target):
            if cfg.gmm_covariance == "diag":
                tr = float(np.sum(gmm.covariances_[g]))
            elif cfg.gmm_covariance == "full":
                tr = float(np.trace(gmm.covariances_[g]))
            elif cfg.gmm_covariance == "spherical":
                tr = float(gmm.covariances_[g]) * descriptor_std.shape[1]
            elif cfg.gmm_covariance == "tied":
                tr = float(np.trace(gmm.covariances_))
            else:
                tr = 0.0
            disp[g] = tr / max(descriptor_std.shape[1], 1)
        return labels, resp, disp, "gmm"
    except Exception:
        labels = _fallback_clusters(eta_mean, g_target)
        resp = np.eye(g_target, dtype=np.float64)[labels]
        disp = np.zeros(g_target, dtype=np.float64)
        for g in range(g_target):
            idx = np.where(labels == g)[0]
            if len(idx) > 1:
                disp[g] = float(np.mean(np.var(descriptor_std[idx], axis=0)))
        return labels, resp, disp, "fallback"


def aggregate_mt_fedspa(global_model, adapter, payloads, cfg, device, update_mode=False):
    """Server-side MT-FedSPA aggregation for one round."""
    k_clients = len(payloads)
    l_modules = len(adapter)
    nks = np.asarray([int(p["n"]) for p in payloads], dtype=np.float64)
    n_total = float(nks.sum())

    # Current global module matrices (used as anchor when update_mode=True).
    base_modules = [adapter.get_matrix(l).detach().float().to(device).clone() for l in range(l_modules)]

    # Reconstruct each client module (model or update) from uploaded SVD factors.
    w_local = [[None for _ in range(l_modules)] for _ in range(k_clients)]
    for k, pl in enumerate(payloads):
        for l, (u, s, vh) in enumerate(pl["factors"]):
            w_local[k][l] = _reconstruct(u, s, vh)

    # Layer importance from DP-protected aggregate update energy (or uniform).
    if cfg.layer_importance == "uniform":
        omega_list = np.full(l_modules, 1.0 / max(l_modules, 1), dtype=np.float64)
    elif cfg.layer_importance == "update_energy":
        vals = []
        for l, (m, n) in enumerate(adapter.shapes()):
            wg = torch.zeros_like(base_modules[l]) if update_mode else base_modules[l]
            e = 0.0
            for k in range(k_clients):
                e += float(torch.norm(w_local[k][l] - wg).item()) / math.sqrt(max(m * n, 1))
            vals.append(e / max(k_clients, 1))
        vals = np.asarray(vals, dtype=np.float64)
        vals = vals + max(float(vals.mean()), 1e-12) * 0.1
        omega_list = vals / vals.sum()
    else:
        raise ValueError("Unknown layer_importance: " + str(cfg.layer_importance))
    omega = torch.tensor(omega_list, dtype=torch.float32, device=device)

    # Client module features: (K, L, 5).
    mf = torch.tensor(np.asarray([p["module_features"] for p in payloads]), dtype=torch.float32, device=device)
    eta_kl = mf[:, :, 0]  # noise-floor proxy per client/module
    omega_view = omega.view(1, l_modules, 1)
    mean_feat = (mf * omega_view).sum(dim=1)  # K x 5
    eta_k_mean = (eta_kl * omega.view(1, l_modules)).sum(dim=1)  # K
    eta_var = (omega.view(1, l_modules) * (eta_kl - eta_k_mean[:, None]) ** 2).sum(dim=1).clamp_min(0.0)
    eta_k_std = torch.sqrt(eta_var)
    descriptor = torch.cat([mean_feat, eta_k_std[:, None]], dim=1).detach().cpu().numpy()
    mu = descriptor.mean(axis=0)
    sd = descriptor.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    descriptor_std = (descriptor - mu) / sd

    labels, resp, noise_disp, cluster_backend = _fit_clusters(
        descriptor_std, eta_k_mean.detach().cpu().numpy(), cfg)
    g_count = int(resp.shape[1])
    clusters = [np.where(labels == g)[0] for g in range(g_count)]
    p_g = np.asarray([nks[idx].sum() for idx in clusters], dtype=np.float64) / n_total
    c_g = np.asarray([resp[idx, g].mean() for g, idx in enumerate(clusters)], dtype=np.float64)

    # Within-cluster sample + bounded noise weighting, then cluster means.
    eta_np = eta_kl.detach().cpu().numpy().astype(np.float64)
    a_within = np.zeros((k_clients, l_modules), dtype=np.float64)
    w_bar = [[None for _ in range(l_modules)] for _ in range(g_count)]
    for g, idx in enumerate(clusters):
        ng = nks[idx]
        raw = ng[:, None] * (1.0 + float(cfg.kappa_within_noise) * eta_np[idx, :]) ** (-float(cfg.delta_within))
        ag = raw / raw.sum(axis=0, keepdims=True)
        a_within[idx, :] = ag
        for l in range(l_modules):
            acc = None
            for j, k in enumerate(idx):
                term = float(ag[j, l]) * w_local[k][l]
                acc = term if acc is None else acc + term
            w_bar[g][l] = acc

    # Per-module Tucker two-sided consensus projection.
    w_hat = [[None for _ in range(l_modules)] for _ in range(g_count)]
    residual_gl = np.zeros((g_count, l_modules), dtype=np.float64)
    out_ranks = []
    in_ranks = []
    for l, (m, n) in enumerate(adapter.shapes()):
        t = torch.stack([w_bar[g][l] for g in range(g_count)], dim=0)  # G x m x n
        mode2 = t.permute(1, 0, 2).reshape(m, g_count * n)
        u_basis = _top_left_basis(mode2, cfg.tucker_energy, cfg.tucker_max_rank)
        mode3 = t.permute(2, 0, 1).reshape(n, g_count * m)
        v_basis = _top_left_basis(mode3, cfg.tucker_energy, cfg.tucker_max_rank)
        out_ranks.append(int(u_basis.shape[1]))
        in_ranks.append(int(v_basis.shape[1]))
        for g in range(g_count):
            wb = w_bar[g][l]
            wh = u_basis @ (u_basis.T @ wb @ v_basis) @ v_basis.T
            w_hat[g][l] = wh
            denom = float(torch.norm(wb).item() ** 2) + 1e-12
            residual_gl[g, l] = float(torch.norm(wh - wb).item() ** 2) / denom

    eta_bar_gl = np.zeros((g_count, l_modules), dtype=np.float64)
    for g, idx in enumerate(clusters):
        w = nks[idx] / max(nks[idx].sum(), 1e-12)
        eta_bar_gl[g] = w @ eta_np[idx, :]
    r_g = residual_gl @ omega_list
    eta_g = eta_bar_gl @ omega_list
    r_norm = r_g / (max(float(np.median(r_g)), 1e-12))
    eta_norm = eta_g / (max(float(np.median(eta_g)), 1e-12))
    if cfg.structure_mode == "cosine":
        # Structural consistency = alignment of projected cluster models with the projected consensus mean.
        # This avoids penalizing high-rank genuine updates simply for losing energy to Tucker truncation.
        cos_gl = np.zeros((g_count, l_modules), dtype=np.float64)
        for l in range(l_modules):
            cons = None
            for g in range(g_count):
                term = float(p_g[g]) * w_hat[g][l]
                cons = term if cons is None else cons + term
            cons_norm = float(torch.norm(cons).item())
            for g in range(g_count):
                wh = w_hat[g][l]
                denom = float(torch.norm(wh).item()) * cons_norm + 1e-12
                cos_val = float((wh * cons).sum().item()) / denom
                cos_gl[g, l] = min(1.0, max(0.0, cos_val))
        s_g = cos_gl @ omega_list
    elif cfg.structure_mode == "residual":
        s_g = 1.0 / (1.0 + r_norm)
    else:
        raise ValueError("Unknown structure_mode: " + str(cfg.structure_mode))
    n_g = 1.0 / (1.0 + eta_norm)
    tilde_w = p_g * (s_g ** float(cfg.beta)) * (n_g ** float(cfg.gamma))
    tilde_w = tilde_w / max(float(tilde_w.sum()), 1e-12)
    w_g = (1.0 - float(cfg.lam)) * p_g + float(cfg.lam) * tilde_w
    w_g = w_g / max(float(w_g.sum()), 1e-12)

    # Aggregate spectral modules and copy to global model.
    rho_reinject = min(max(float(cfg.residual_reinject), 0.0), 1.0)
    for l in range(l_modules):
        acc = None
        for g in range(g_count):
            wh_eff = (1.0 - rho_reinject) * w_hat[g][l] + rho_reinject * w_bar[g][l]
            term = float(w_g[g]) * wh_eff
            acc = term if acc is None else acc + term
        if update_mode:
            acc = base_modules[l] + acc
        adapter.set_matrix(l, acc)

    # Non-matrix parameters: cluster weight * within-cluster sample/noise weight.
    alpha = np.zeros(k_clients, dtype=np.float64)
    for g, idx in enumerate(clusters):
        raw = nks[idx] * (1.0 + float(cfg.kappa_within_noise) * eta_k_mean.detach().cpu().numpy()[idx]) ** (-float(cfg.delta_within))
        ag = raw / max(raw.sum(), 1e-12)
        alpha[idx] = float(w_g[g]) * ag
    alpha = alpha / max(float(alpha.sum()), 1e-12)
    for pi, (_, param) in enumerate(adapter.nonmatrix):
        acc = torch.zeros_like(param, dtype=torch.float32)
        for k in range(k_clients):
            acc += float(alpha[k]) * payloads[k]["nonmatrix"][pi].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            param.copy_(acc.to(device=param.device, dtype=param.dtype))

    diag = {
        "cluster_backend": cluster_backend,
        "cluster_assign": labels.tolist(),
        "cluster_sizes": [int(len(idx)) for idx in clusters],
        "p_g": p_g.tolist(),
        "c_g": c_g.tolist(),
        "noise_dispersion_D_g": noise_disp.tolist(),
        "omega": omega_list.tolist(),
        "eta_k_mean": eta_k_mean.detach().cpu().numpy().tolist(),
        "eta_g": eta_g.tolist(),
        "R_g": r_g.tolist(),
        "r_norm": r_norm.tolist(),
        "eta_norm": eta_norm.tolist(),
        "structure_mode": str(cfg.structure_mode),
        "residual_reinject": float(cfg.residual_reinject),
        "s_g": s_g.tolist(),
        "n_g": n_g.tolist(),
        "tilde_w": tilde_w.tolist(),
        "w_g": w_g.tolist(),
        "client_effective_weights": alpha.tolist(),
        "within_weights_mean": a_within.mean(axis=1).tolist(),
        "tucker_out_ranks": out_ranks,
        "tucker_in_ranks": in_ranks,
        "svd_ranks": [p["svd_ranks"] for p in payloads],
        "descriptor": descriptor.tolist(),
    }
    return diag


def aggregate_fedspa_baseline(global_model, adapter, payloads, cfg, device, update_mode=False):
    """Module-wise FedSPA-style baseline.

    Keeps the same SVD payload, spectral descriptors and GMM clustering, but uses
    (i) sample-weighted cluster means without within-cluster noise weights,
    (ii) one-sided left consensus projection U U^T Wbar per module (no Tucker),
    (iii) inverse residual+noise-dispersion cluster weights without a sample-prior
    trust region. This isolates the effect of the MT-FedSPA extensions.
    """
    k_clients = len(payloads)
    l_modules = len(adapter)
    nks = np.asarray([int(p["n"]) for p in payloads], dtype=np.float64)
    n_total = float(nks.sum())
    base_modules = [adapter.get_matrix(l).detach().float().to(device).clone() for l in range(l_modules)]
    w_local = [[None for _ in range(l_modules)] for _ in range(k_clients)]
    for k, pl in enumerate(payloads):
        for l, (u, s, vh) in enumerate(pl["factors"]):
            w_local[k][l] = _reconstruct(u, s, vh)
    if cfg.layer_importance == "uniform":
        omega_list = np.full(l_modules, 1.0 / max(l_modules, 1), dtype=np.float64)
    elif cfg.layer_importance == "update_energy":
        vals = []
        for l, (m, n) in enumerate(adapter.shapes()):
            wg = torch.zeros_like(base_modules[l]) if update_mode else base_modules[l]
            e = 0.0
            for k in range(k_clients):
                e += float(torch.norm(w_local[k][l] - wg).item()) / math.sqrt(max(m * n, 1))
            vals.append(e / max(k_clients, 1))
        vals = np.asarray(vals, dtype=np.float64)
        vals = vals + max(float(vals.mean()), 1e-12) * 0.1
        omega_list = vals / vals.sum()
    else:
        raise ValueError("Unknown layer_importance: " + str(cfg.layer_importance))
    omega = torch.tensor(omega_list, dtype=torch.float32, device=device)
    mf = torch.tensor(np.asarray([p["module_features"] for p in payloads]), dtype=torch.float32, device=device)
    eta_kl = mf[:, :, 0]
    omega_view = omega.view(1, l_modules, 1)
    mean_feat = (mf * omega_view).sum(dim=1)
    eta_k_mean = (eta_kl * omega.view(1, l_modules)).sum(dim=1)
    eta_var = (omega.view(1, l_modules) * (eta_kl - eta_k_mean[:, None]) ** 2).sum(dim=1).clamp_min(0.0)
    eta_k_std = torch.sqrt(eta_var)
    descriptor = torch.cat([mean_feat, eta_k_std[:, None]], dim=1).detach().cpu().numpy()
    mu = descriptor.mean(axis=0)
    sd = descriptor.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    descriptor_std = (descriptor - mu) / sd
    labels, resp, noise_disp, cluster_backend = _fit_clusters(
        descriptor_std, eta_k_mean.detach().cpu().numpy(), cfg)
    g_count = int(resp.shape[1])
    clusters = [np.where(labels == g)[0] for g in range(g_count)]
    p_g = np.asarray([nks[idx].sum() for idx in clusters], dtype=np.float64) / n_total
    c_g = np.asarray([resp[idx, g].mean() for g, idx in enumerate(clusters)], dtype=np.float64)
    w_bar = [[None for _ in range(l_modules)] for _ in range(g_count)]
    for g, idx in enumerate(clusters):
        w = nks[idx] / max(nks[idx].sum(), 1e-12)
        for l in range(l_modules):
            acc = None
            for j, k in enumerate(idx):
                term = float(w[j]) * w_local[k][l]
                acc = term if acc is None else acc + term
            w_bar[g][l] = acc
    w_hat = [[None for _ in range(l_modules)] for _ in range(g_count)]
    residual_gl = np.zeros((g_count, l_modules), dtype=np.float64)
    for l, (m, n) in enumerate(adapter.shapes()):
        t = torch.stack([w_bar[g][l] for g in range(g_count)], dim=0)
        mode2 = t.permute(1, 0, 2).reshape(m, g_count * n)
        u_basis = _top_left_basis(mode2, cfg.tucker_energy, cfg.tucker_max_rank)
        for g in range(g_count):
            wb = w_bar[g][l]
            wh = u_basis @ (u_basis.T @ wb)
            w_hat[g][l] = wh
            denom = float(torch.norm(wb).item() ** 2) + 1e-12
            residual_gl[g, l] = float(torch.norm(wh - wb).item() ** 2) / denom
    r_g = residual_gl @ omega_list
    # FedSPA-style residual + GMM dispersion inverse weighting (no sample-prior trust region).
    q = c_g / (r_g + float(cfg.fedspa_tau) * noise_disp + 1e-12)
    w_g = q / max(float(q.sum()), 1e-12)
    for l in range(l_modules):
        acc = None
        for g in range(g_count):
            term = float(w_g[g]) * w_hat[g][l]
            acc = term if acc is None else acc + term
        if update_mode:
            acc = base_modules[l] + acc
        adapter.set_matrix(l, acc)
    alpha = np.zeros(k_clients, dtype=np.float64)
    for g, idx in enumerate(clusters):
        w = nks[idx] / max(nks[idx].sum(), 1e-12)
        alpha[idx] = float(w_g[g]) * w
    alpha = alpha / max(float(alpha.sum()), 1e-12)
    for pi, (_, param) in enumerate(adapter.nonmatrix):
        acc = torch.zeros_like(param, dtype=torch.float32)
        for k in range(k_clients):
            acc += float(alpha[k]) * payloads[k]["nonmatrix"][pi].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            param.copy_(acc.to(device=param.device, dtype=param.dtype))
    return {
        "cluster_backend": cluster_backend,
        "cluster_assign": labels.tolist(),
        "cluster_sizes": [int(len(idx)) for idx in clusters],
        "p_g": p_g.tolist(),
        "c_g": c_g.tolist(),
        "noise_dispersion_D_g": noise_disp.tolist(),
        "R_g": r_g.tolist(),
        "w_g": w_g.tolist(),
        "client_effective_weights": alpha.tolist(),
        "svd_ranks": [p["svd_ranks"] for p in payloads],
        "descriptor": descriptor.tolist(),
    }


def aggregate_fedavg(global_model, adapter, payloads, cfg, device, update_mode=False):
    """Sample-weighted FedAvg baseline on reconstructed SVD module factors."""
    k_clients = len(payloads)
    l_modules = len(adapter)
    nks = np.asarray([int(p["n"]) for p in payloads], dtype=np.float64)
    p = nks / nks.sum()
    base_modules = [adapter.get_matrix(l).detach().float().to(device).clone() for l in range(l_modules)]
    w_local = [[None for _ in range(l_modules)] for _ in range(k_clients)]
    for k, pl in enumerate(payloads):
        for l, (u, s, vh) in enumerate(pl["factors"]):
            w_local[k][l] = _reconstruct(u, s, vh)
    for l in range(l_modules):
        acc = None
        for k in range(k_clients):
            term = float(p[k]) * w_local[k][l]
            acc = term if acc is None else acc + term
        if update_mode:
            acc = base_modules[l] + acc
        adapter.set_matrix(l, acc)
    for pi, (_, param) in enumerate(adapter.nonmatrix):
        acc = torch.zeros_like(param, dtype=torch.float32)
        for k in range(k_clients):
            acc += float(p[k]) * payloads[k]["nonmatrix"][pi].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            param.copy_(acc.to(device=param.device, dtype=param.dtype))
    return {
        "client_effective_weights": p.tolist(),
        "p_g": p.tolist(),
        "svd_ranks": [pl["svd_ranks"] for pl in payloads],
    }
