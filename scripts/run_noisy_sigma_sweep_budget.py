#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run noisy sigma-sweep chunks with a per-solver timeout.")
    parser.add_argument("--solver-timeout-minutes", type=float, default=30.0)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["credit_approval", "adult", "prosper", "bar_pass_prediction"],
    )
    parser.add_argument("--models", nargs="*", default=["linear_svm", "torch_mlp"])
    parser.add_argument("--sigmas", nargs="*", default=["0.005", "0.02", "0.05", "0.10"])
    parser.add_argument("--biases", nargs="*", default=None)
    parser.add_argument("--bias-mode", choices=["relative_to_weight", "absolute"], default="relative_to_weight")
    parser.add_argument("--k-runs", default="3")
    parser.add_argument("--empirical-prior-samples", default="100")
    parser.add_argument("--compressed-support", default="20")
    parser.add_argument("--solver-restarts", default="3")
    parser.add_argument("--max-chunks", type=int, default=None)
    return parser.parse_args()


DATASET_ORDER = ["credit_approval", "adult", "prosper", "bar_pass_prediction"]


def model_seed(model: str, dataset: str) -> str:
    dataset_offset = DATASET_ORDER.index(dataset) * 100000 if dataset in DATASET_ORDER else 0
    base_seed = 10123 if model == "torch_mlp" else 123
    return str(base_seed + dataset_offset)


def main() -> int:
    args = parse_args()
    completed: list[str] = []
    failed: list[tuple[str, object]] = []
    chunk_count = 0

    for model in args.models:
        for dataset in args.datasets:
            bias_values = args.biases if args.biases else [None]
            for bias in bias_values:
                for sigma in args.sigmas:
                    if args.max_chunks is not None and chunk_count >= args.max_chunks:
                        print(f"Stopping after max_chunks={args.max_chunks}.", flush=True)
                        print("COMPLETED", completed, flush=True)
                        print("FAILED", failed, flush=True)
                        return 0

                    sigma_slug = sigma.replace(".", "")
                    if bias is None:
                        bias_slug = "default"
                    else:
                        bias_slug = f"bias{bias.replace('.', '')}"
                    run_id = f"noisy_sigma_sweep_budget_{model}_{dataset}_{bias_slug}_sigma{sigma_slug}"
                    cmd = [
                        sys.executable,
                        "scripts/run_noise_benchmark.py",
                        "--run-id",
                        run_id,
                        "--datasets",
                        dataset,
                        "--model",
                        model,
                        "--k-runs",
                        args.k_runs,
                        "--seed",
                        model_seed(model, dataset),
                        "--prior-types",
                        "empirical",
                        "--empirical-prior-samples",
                        args.empirical_prior_samples,
                        "--compressed-supports",
                        args.compressed_support,
                        "--noise-sigmas",
                        sigma,
                        "--solver-restarts",
                        args.solver_restarts,
                        "--solver-timeout-minutes",
                        str(args.solver_timeout_minutes),
                        "--output-formats",
                        "csv",
                    ]
                    if bias is not None:
                        cmd.extend(["--bias-scale", bias, "--bias-mode", args.bias_mode])
                    print("RUN", " ".join(cmd), flush=True)
                    chunk_count += 1
                    chunk_timeout = args.solver_timeout_minutes * 60.0 * int(args.k_runs) + 300.0
                    try:
                        proc = subprocess.run(cmd, timeout=chunk_timeout)
                    except subprocess.TimeoutExpired:
                        failed.append((run_id, "timeout"))
                        print(f"TIMEOUT {run_id}", flush=True)
                        print("COMPLETED", completed, flush=True)
                        print("FAILED", failed, flush=True)
                        return 0
                    if proc.returncode == 0:
                        completed.append(run_id)
                        print(f"DONE {run_id}", flush=True)
                    else:
                        failed.append((run_id, proc.returncode))
                        print(f"FAILED {run_id} rc={proc.returncode}", flush=True)

    print("COMPLETED", completed, flush=True)
    print("FAILED", failed, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
