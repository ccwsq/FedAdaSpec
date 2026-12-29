# -*- coding: utf-8 -*-
"""Multi-seed, multi-alpha, multi-baseline ResNet-18 experiments on CIFAR-10."""
import json
import os
import subprocess
import sys
import time


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results", "grid_cifar10_resnet18")
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    status_path = os.path.join(out_dir, "status.jsonl")
    if os.path.exists(status_path):
        os.remove(status_path)
    methods = ["fedavg", "fedspa", "mt_fedspa"]
    seeds = [42, 43, 44]
    alphas = [0.5, 0.1, 1.0]
    jobs = []
    for alpha in alphas:
        for seed in seeds:
            for method in methods:
                jobs.append((alpha, seed, method))
    open(os.path.join(out_dir, "TOTAL_JOBS"), "w").write(str(len(jobs)))
    t0 = time.time()
    for idx, (alpha, seed, method) in enumerate(jobs, 1):
        tag = f"cifar10_resnet18_{method}_a{str(alpha).replace('.', 'p')}_s{seed}"
        log_path = os.path.join(log_dir, tag + ".log")
        cmd = [
            sys.executable, "-u", "-m", "mt_fedspa.runner",
            "--dataset", "cifar10",
            "--model", "resnet18",
            "--norm", "group",
            "--method", method,
            "--svd-target", "update",
            "--clients", "4",
            "--alpha", str(alpha),
            "--noise-multipliers", "0.001,0.003,0.01,0.03",
            "--rounds", "3",
            "--local-steps", "16",
            "--batch-size", "32",
            "--eval-batch-size", "256",
            "--lr", "0.1",
            "--momentum", "0.9",
            "--weight-decay", "0.0001",
            "--max-grad-norm", "1.0",
            "--grad-sample-mode", "ew",
            "--delta", "1e-5",
            "--clusters", "2",
            "--beta", "0.5",
            "--gamma", "0.5",
            "--lam", "0.5",
            "--delta-within", "0.5",
            "--kappa-within-noise", "1.0",
            "--svd-energy", "0.999",
            "--svd-max-rank", "0",
            "--tucker-energy", "0.98",
            "--tucker-max-rank", "0",
            "--layer-importance", "update_energy",
            "--gmm-covariance", "diag",
            "--gmm-reg", "0.01",
            "--eval-every", "0",
            "--seed", str(seed),
            "--output-dir", out_dir,
            "--tag", tag,
        ]
        print(f"RUN {idx}/{len(jobs)} {tag}", flush=True)
        t1 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=root, stdout=lf, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        acc = None
        res_path = os.path.join(out_dir, tag + ".json")
        if proc.returncode == 0 and os.path.exists(res_path):
            try:
                acc = json.load(open(res_path, encoding="utf-8")).get("final_test_acc")
            except Exception:
                pass
        rec = {"tag": tag, "alpha": alpha, "seed": seed, "method": method, "rc": proc.returncode, "final_test_acc": acc, "elapsed_s": round(time.time() - t1, 1), "wall_s": round(time.time() - t0, 1)}
        with open(status_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print("DONE", json.dumps(rec), flush=True)
    open(os.path.join(out_dir, "COMPLETE.flag"), "w").write("DONE\n")
    print("GRID_EXPERIMENTS_DONE", flush=True)


if __name__ == "__main__":
    main()
