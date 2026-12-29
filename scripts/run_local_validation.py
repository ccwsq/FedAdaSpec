# -*- coding: utf-8 -*-
"""Run the local ResNet-18 validation experiments on MNIST and CIFAR-10."""
import argparse
import json
import os
import subprocess
import sys
import time


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results", "local_validation")
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    status_path = os.path.join(out_dir, "run_status.jsonl")
    if os.path.exists(status_path):
        os.remove(status_path)
    datasets = [
        ("mnist", 0.1),
        ("cifar10", 0.1),
    ]
    t0 = time.time()
    for idx, (dataset, lr) in enumerate(datasets, 1):
        tag = f"resnet18_{dataset}_mt_fedspa_s42"
        log_path = os.path.join(log_dir, tag + ".log")
        cmd = [
            sys.executable, "-u", "-m", "mt_fedspa.runner",
            "--dataset", dataset,
            "--model", "resnet18",
            "--norm", "group",
            "--method", "mt_fedspa",
            "--svd-target", "update",
            "--clients", "4",
            "--alpha", "0.5",
            "--noise-multipliers", "0.001,0.003,0.01,0.03",
            "--rounds", "6",
            "--local-steps", "16",
            "--batch-size", "32",
            "--eval-batch-size", "256",
            "--lr", str(lr),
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
            "--eval-every", "1",
            "--eval-initial",
            "--seed", "42",
            "--output-dir", out_dir,
            "--tag", tag,
        ]
        print(f"RUN {idx}/{len(datasets)} {tag}", flush=True)
        t1 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=root, stdout=lf, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        rec = {"tag": tag, "dataset": dataset, "rc": proc.returncode, "elapsed_s": round(time.time() - t1, 1), "wall_s": round(time.time() - t0, 1)}
        with open(status_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print("DONE", json.dumps(rec), flush=True)
    print("LOCAL_VALIDATION_DONE", flush=True)


if __name__ == "__main__":
    main()
