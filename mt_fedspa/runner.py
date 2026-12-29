# -*- coding: utf-8 -*-
"""Local/remote runner for MT-FedSPA validation experiments."""
import argparse
import copy
import gc
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant

from .datasets import IndexedDataset, build_datasets, dirichlet_partition
from .models import MatrixModuleAdapter, build_model, default_exclude_modules
from .aggregation import MTFedSPAConfig, aggregate_fedavg, aggregate_fedspa_baseline, aggregate_mt_fedspa, make_client_payload


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_noise_multipliers(text, num_clients):
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("noise multipliers cannot be empty")
    if any(v <= 0 for v in vals):
        raise ValueError("noise multipliers must be positive for Opacus DP-SGD")
    return [vals[i % len(vals)] for i in range(num_clients)]


def train_client_dp(client_model, train_dataset, indices, noise_multiplier, args, device, lr=None):
    """Train one client with Opacus DP-SGD (Poisson sampling + flat clipping)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    base_loader = DataLoader(
        IndexedDataset(train_dataset, indices),
        batch_size=int(args.batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )
    optimizer = torch.optim.SGD(
        [p for p in client_model.parameters() if p.requires_grad],
        lr=float(lr if lr is not None else args.lr),
        momentum=float(args.momentum),
        weight_decay=float(args.weight_decay),
        nesterov=bool(getattr(args, "nesterov", False)),
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=float(getattr(args, "label_smoothing", 0.0)))
    engine = PrivacyEngine(accountant="rdp")
    wrapped, dp_opt, dp_loader = engine.make_private(
        module=client_model,
        optimizer=optimizer,
        criterion=criterion,
        data_loader=base_loader,
        noise_multiplier=float(noise_multiplier),
        max_grad_norm=float(args.max_grad_norm),
        poisson_sampling=True,
        grad_sample_mode=str(args.grad_sample_mode),
        clipping="flat",
    )
    client_model.train()
    steps = 0
    losses = []
    passes = 0
    while steps < int(args.local_steps):
        any_batch = False
        for xb, yb in dp_loader:
            if xb.numel() == 0:
                continue
            any_batch = True
            xb = xb.to(device, non_blocking=True).float()
            yb = yb.to(device, non_blocking=True)
            dp_opt.zero_grad()
            logits = wrapped(xb)
            loss = criterion(logits, yb)
            loss.backward()
            dp_opt.step()
            losses.append(float(loss.detach().item()))
            steps += 1
            if device.type == "cuda":
                # Release cached per-sample-grad buffers after every step on 4GB GPUs.
                torch.cuda.empty_cache()
            if steps >= int(args.local_steps):
                break
        passes += 1
        if not any_batch and passes > 10:
            break
    try:
        wrapped.remove_hooks()
    except Exception:
        pass
    for p in client_model.parameters():
        if hasattr(p, "grad_sample"):
            try:
                delattr(p, "grad_sample")
            except Exception:
                pass
    mean_loss = float(np.mean(losses)) if losses else None
    return client_model, steps, mean_loss


@torch.no_grad()
def evaluate_model(model, test_dataset, batch_size, device):
    loader = DataLoader(test_dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    model.eval()
    correct = 0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True).float()
        yb = yb.to(device, non_blocking=True)
        pred = model(xb).argmax(dim=1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
    return correct / max(total, 1)


def compute_actual_eps(client_sizes, noise_multipliers, batch_size, rounds, local_steps, delta):
    eps = []
    for n_k, sigma in zip(client_sizes, noise_multipliers):
        q = 1.0 / max(1, math.ceil(float(n_k) / float(batch_size)))
        acc = RDPAccountant()
        acc.history = [(float(sigma), float(q), int(rounds) * int(local_steps))]
        try:
            eps.append(float(acc.get_epsilon(float(delta))))
        except Exception:
            eps.append(None)
    return eps


def run_experiment(args):
    set_seed(int(args.seed))
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root = args.data_root or os.path.join(root, "data")
    out_dir = args.output_dir or os.path.join(root, "results", "local_validation")
    os.makedirs(out_dir, exist_ok=True)

    train_ds, test_ds, labels = build_datasets(args.dataset, data_root, augment=bool(args.augment))
    parts = dirichlet_partition(labels, int(args.clients), float(args.alpha), int(args.seed))
    client_sizes = [int(len(p)) for p in parts]
    noise_multipliers = parse_noise_multipliers(args.noise_multipliers, int(args.clients))

    global_model = build_model(args.model, num_classes=10, norm=args.norm, pretrained=False, cifar_stem=bool(args.cifar_stem)).to(device)
    exclude_names = default_exclude_modules(args.model)
    global_adapter = MatrixModuleAdapter(global_model, exclude_names=exclude_names)
    print("dataset", args.dataset, "model", args.model, "clients", client_sizes, flush=True)
    print("noise_multipliers", [round(x, 5) for x in noise_multipliers], flush=True)
    print("spectral_modules", len(global_adapter), "nonmatrix_params", len(global_adapter.nonmatrix), flush=True)

    cfg = MTFedSPAConfig(
        n_clusters=int(args.clusters),
        beta=float(args.beta),
        gamma=float(args.gamma),
        lam=float(args.lam),
        delta_within=float(args.delta_within),
        kappa_within_noise=float(args.kappa_within_noise),
        svd_energy=float(args.svd_energy),
        svd_max_rank=int(args.svd_max_rank),
        tucker_energy=float(args.tucker_energy),
        tucker_max_rank=int(args.tucker_max_rank),
        layer_importance=str(args.layer_importance),
        structure_mode=str(args.structure_mode),
        residual_reinject=float(args.residual_reinject),
        gmm_covariance=str(args.gmm_covariance),
        gmm_reg=float(args.gmm_reg),
        seed=int(args.seed),
    )

    tag = args.tag or f"{args.model}_{args.dataset}_{args.method}_s{args.seed}"
    history = []
    start_round = 0
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location="cpu")
        global_model.load_state_dict(ckpt["model_state"])
        history = ckpt.get("history", [])
        start_round = int(ckpt.get("round", 0))
        print("resumed from", args.resume_from, "at round", start_round, flush=True)
    t_start = time.time()
    initial_acc = evaluate_model(global_model, test_ds, args.eval_batch_size, device) if args.eval_initial else None
    print("initial_test_acc", initial_acc, flush=True)
    server_velocity = None
    for rnd in range(start_round + 1, int(args.rounds) + 1):
        t_round = time.time()
        payloads = []
        local_losses = []
        for k in range(int(args.clients)):
            client_model = copy.deepcopy(global_model)
            client_model.train()
            lr_now = float(args.lr) * (float(args.lr_decay) ** (rnd - 1))
            client_model, steps_done, local_loss = train_client_dp(
                client_model, train_ds, parts[k], noise_multipliers[k], args, device, lr=lr_now)
            # Release Opacus forward/backward buffers before running SVD on a 4GB local GPU.
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            client_adapter = MatrixModuleAdapter(client_model, exclude_names=exclude_names)
            payload = make_client_payload(
                client_model, client_adapter, n_samples=client_sizes[k], cfg=cfg,
                noise_multiplier=noise_multipliers[k], local_loss=local_loss,
                base_adapter=(global_adapter if args.svd_target == "update" else None))
            payload["steps"] = int(steps_done)
            payloads.append(payload)
            local_losses.append(local_loss)
            del client_model, client_adapter
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        t_train = time.time()
        prev_params = [p.detach().clone() for p in global_model.parameters()]
        update_mode = (args.svd_target == "update")
        if args.method == "mt_fedspa":
            diag = aggregate_mt_fedspa(global_model, global_adapter, payloads, cfg, device, update_mode=update_mode)
        elif args.method == "fedspa":
            diag = aggregate_fedspa_baseline(global_model, global_adapter, payloads, cfg, device, update_mode=update_mode)
        elif args.method == "fedavg":
            diag = aggregate_fedavg(global_model, global_adapter, payloads, cfg, device, update_mode=update_mode)
        else:
            raise ValueError("Unsupported method: " + str(args.method))
        server_beta = float(getattr(args, "server_momentum", 0.0))
        if server_beta > 0.0:
            cur_params = list(global_model.parameters())
            if server_velocity is None:
                server_velocity = [torch.zeros_like(p) for p in cur_params]
            with torch.no_grad():
                for i, p in enumerate(cur_params):
                    delta = p.detach() - prev_params[i]
                    server_velocity[i].mul_(server_beta).add_(delta)
                    p.copy_(prev_params[i] + server_velocity[i])
        t_agg = time.time()
        acc = None
        if rnd == int(args.rounds) or (int(args.eval_every) > 0 and rnd % int(args.eval_every) == 0):
            acc = evaluate_model(global_model, test_ds, args.eval_batch_size, device)
        rec = {
            "round": rnd,
            "test_acc": acc,
            "local_loss_mean": float(np.mean([x for x in local_losses if x is not None])) if any(x is not None for x in local_losses) else None,
            "train_time_s": float(t_train - t_round),
            "aggregate_time_s": float(t_agg - t_train),
            "round_time_s": float(time.time() - t_round),
            "diagnostics": diag,
        }
        history.append(rec)
        acc_str = "n/a" if acc is None else f"{acc:.4f}"
        print(f"[{args.method}] round {rnd}/{args.rounds} test_acc={acc_str} train={rec['train_time_s']:.1f}s agg={rec['aggregate_time_s']:.1f}s", flush=True)
        if int(getattr(args, "checkpoint_every", 0)) > 0 and (rnd % int(args.checkpoint_every) == 0 or rnd == int(args.rounds)):
            ckpt_dir = args.checkpoint_dir or out_dir
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, f"{tag}_round{rnd}.pt")
            torch.save({"round": rnd, "model_state": {k: v.detach().cpu() for k, v in global_model.state_dict().items()}, "history": history, "config": vars(args)}, ckpt_path)
            print("saved_checkpoint", ckpt_path, flush=True)

    actual_eps = compute_actual_eps(client_sizes, noise_multipliers, args.batch_size, args.rounds, args.local_steps, args.delta)
    final_acc = history[-1]["test_acc"]
    if final_acc is None:
        final_acc = evaluate_model(global_model, test_ds, args.eval_batch_size, device)
    result = {
        "config": vars(args),
        "aggregation_config": cfg.to_dict(),
        "client_sizes": client_sizes,
        "noise_multipliers": noise_multipliers,
        "actual_eps_rdp": actual_eps,
        "delta": float(args.delta),
        "initial_test_acc": initial_acc,
        "final_test_acc": float(final_acc),
        "wall_time_s": float(time.time() - t_start),
        "history": history,
    }
    out_path = os.path.join(out_dir, tag + ".json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("FINAL", args.model, args.dataset, args.method, "acc", final_acc, "eps", [round(x, 4) if x is not None else None for x in actual_eps], "saved", out_path, flush=True)
    return result


def parse_args(argv=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser("MT-FedSPA validation runner")
    p.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10"])
    p.add_argument("--data-root", default=None)
    p.add_argument("--model", default="resnet18", choices=["resnet18", "vit_b_16"])
    p.add_argument("--norm", default="group", choices=["group", "batch"])
    p.add_argument("--method", default="mt_fedspa", choices=["mt_fedspa", "fedspa", "fedavg"])
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--noise-multipliers", default="0.5,1.0,2.0,4.0")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--local-steps", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--lr-decay", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--cifar-stem", action="store_true")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--nesterov", action="store_true")
    p.add_argument("--server-momentum", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--grad-sample-mode", default="hooks", choices=["hooks", "ew", "functorch"])
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--clusters", type=int, default=2)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--delta-within", type=float, default=0.5)
    p.add_argument("--kappa-within-noise", type=float, default=1.0)
    p.add_argument("--svd-target", default="update", choices=["update", "model"])
    p.add_argument("--svd-energy", type=float, default=0.95)
    p.add_argument("--svd-max-rank", type=int, default=0)
    p.add_argument("--tucker-energy", type=float, default=0.90)
    p.add_argument("--tucker-max-rank", type=int, default=32)
    p.add_argument("--layer-importance", default="update_energy", choices=["uniform", "update_energy"])
    p.add_argument("--structure-mode", default="residual", choices=["residual", "cosine"])
    p.add_argument("--residual-reinject", type=float, default=0.0)
    p.add_argument("--gmm-covariance", default="diag", choices=["diag", "full", "spherical", "tied"])
    p.add_argument("--gmm-reg", type=float, default=1e-2)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-initial", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output-dir", default=None)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--tag", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_experiment(parse_args())
