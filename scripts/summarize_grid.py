# -*- coding: utf-8 -*-
"""Summarize multi-seed / multi-alpha baseline experiments."""
import csv
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(root, "results", "grid_cifar10_resnet18")
    rows = []
    for p in sorted(glob.glob(os.path.join(base, "*.json"))):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        c = d.get("config", {})
        method = c.get("method")
        alpha = c.get("alpha")
        seed = c.get("seed")
        if method not in ("fedavg", "fedspa", "mt_fedspa") or alpha is None:
            continue
        last_diag = d["history"][-1].get("diagnostics", {}) if d.get("history") else {}
        rows.append({
            "method": method,
            "alpha": float(alpha),
            "seed": int(seed),
            "rounds": int(c.get("rounds", 0)),
            "local_steps": int(c.get("local_steps", 0)),
            "batch_size": int(c.get("batch_size", 0)),
            "noise_multipliers": ";".join(str(x) for x in d.get("noise_multipliers", [])),
            "actual_eps_rdp": ";".join(f"{x:.6g}" for x in d.get("actual_eps_rdp", [])),
            "final_test_acc": float(d["final_test_acc"]),
            "wall_time_s": float(d.get("wall_time_s", 0.0)),
            "cluster_assign": json.dumps(last_diag.get("cluster_assign", [])),
            "eta_k_mean": json.dumps(last_diag.get("eta_k_mean", [])),
            "w_g": json.dumps(last_diag.get("w_g", [])),
            "p_g": json.dumps(last_diag.get("p_g", [])),
            "R_g": json.dumps(last_diag.get("R_g", [])),
            "s_g": json.dumps(last_diag.get("s_g", [])),
            "n_g": json.dumps(last_diag.get("n_g", [])),
        })
    if not rows:
        print("No result JSONs found")
        return
    out_rows = os.path.join(base, "summary_grid.csv")
    with open(out_rows, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    methods = ["fedavg", "fedspa", "mt_fedspa"]
    alphas = sorted(set(r["alpha"] for r in rows), reverse=True)
    agg = []
    for alpha in alphas:
        for method in methods:
            vals = [r["final_test_acc"] for r in rows if abs(r["alpha"] - alpha) < 1e-9 and r["method"] == method]
            if not vals:
                continue
            agg.append({
                "alpha": alpha, "method": method, "n_seeds": len(vals),
                "mean_acc": float(np.mean(vals)*100),
                "std_acc": float(np.std(vals, ddof=1)*100) if len(vals) > 1 else 0.0,
            })
    with open(os.path.join(base, "aggregate_grid.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys())); w.writeheader(); w.writerows(agg)
    print("=== Aggregate CIFAR-10 ResNet18 results (%) ===")
    for row in agg:
        print(f"alpha={row['alpha']:.1f} {row['method']:10s} n={row['n_seeds']} mean={row['mean_acc']:.2f} std={row['std_acc']:.2f}")
    # Plot mean +/- std by alpha.
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=140)
    markers = {"fedavg": "o", "fedspa": "s", "mt_fedspa": "^"}
    for method in methods:
        xs, ys, es = [], [], []
        for alpha in alphas:
            m = [r for r in agg if r["method"] == method and abs(r["alpha"] - alpha) < 1e-9]
            if m:
                xs.append(str(alpha)); ys.append(m[0]["mean_acc"]); es.append(m[0]["std_acc"])
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=markers[method], capsize=4, linewidth=2, label=method)
    ax.set_xlabel("Dirichlet alpha (smaller = more Non-IID)")
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_title("CIFAR-10 | ResNet-18 | heterogeneous DP noise")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(base, "accuracy_by_alpha.png"), bbox_inches="tight")
    print("saved", base)


if __name__ == "__main__":
    main()
