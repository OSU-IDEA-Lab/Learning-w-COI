#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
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
    parser.add_argument(
        "--restart-until-timeout",
        action="store_true",
        help="Run one deterministic restart pass over all patterns, then keep random restart passes until the solver timeout.",
    )
    parser.add_argument("--quadrature-points", default="41")
    parser.add_argument("--jobs", type=int, default=1, help="Number of independent chunks to run in parallel.")
    parser.add_argument("--chunk-by-run", action="store_true", help="Save each train/test run as a separate chunk.")
    parser.add_argument("--run-prefix", default="noisy_sigma_sweep_budget")
    parser.add_argument("--output-dir", default="data/results")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip chunks whose run directory already contains a noise_raw.csv file.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the chunks without running them.")
    parser.add_argument(
        "--stop-on-timeout",
        action="store_true",
        help="Stop the sweep at the first chunk timeout instead of continuing to the next chunk.",
    )
    parser.add_argument("--max-chunks", type=int, default=None)
    return parser.parse_args()


DATASET_ORDER = ["credit_approval", "adult", "prosper", "bar_pass_prediction"]


@dataclass(frozen=True)
class Chunk:
    run_id: str
    cmd: list[str]
    timeout_seconds: float
    expected_dir: Path


def model_seed(model: str, dataset: str) -> str:
    dataset_offset = DATASET_ORDER.index(dataset) * 100000 if dataset in DATASET_ORDER else 0
    base_seed = 10123 if model == "torch_mlp" else 123
    return str(base_seed + dataset_offset)


def build_chunks(args: argparse.Namespace) -> list[Chunk]:
    chunks: list[Chunk] = []
    for model in args.models:
        for dataset in args.datasets:
            bias_values = args.biases if args.biases else [None]
            for bias in bias_values:
                for sigma in args.sigmas:
                    run_indices = range(int(args.k_runs)) if args.chunk_by_run else (None,)
                    for run_index in run_indices:
                        if args.max_chunks is not None and len(chunks) >= args.max_chunks:
                            return chunks

                        sigma_slug = sigma.replace(".", "")
                        if bias is None:
                            bias_slug = "default"
                        else:
                            bias_slug = f"bias{bias.replace('.', '')}"
                        run_slug = "" if run_index is None else f"_run{run_index:03d}"
                        run_id = f"{args.run_prefix}_{model}_{dataset}_{bias_slug}_sigma{sigma_slug}{run_slug}"
                        cmd = [
                            sys.executable,
                            "scripts/run_noise_benchmark.py",
                            "--output-dir",
                            args.output_dir,
                            "--run-id",
                            run_id,
                            "--datasets",
                            dataset,
                            "--model",
                            model,
                            "--k-runs",
                            "1" if run_index is not None else args.k_runs,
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
                            "--quadrature-points",
                            args.quadrature_points,
                            "--solver-timeout-minutes",
                            str(args.solver_timeout_minutes),
                            "--output-formats",
                            "csv",
                        ]
                        if args.restart_until_timeout:
                            cmd.append("--restart-until-timeout")
                        if run_index is not None:
                            cmd.extend(["--run-index-offset", str(run_index)])
                        if bias is not None:
                            cmd.extend(["--bias-scale", bias, "--bias-mode", args.bias_mode])
                        chunk_runs = 1 if run_index is not None else int(args.k_runs)
                        chunk_timeout = args.solver_timeout_minutes * 60.0 * chunk_runs + 300.0
                        chunks.append(
                            Chunk(
                                run_id=run_id,
                                cmd=cmd,
                                timeout_seconds=chunk_timeout,
                                expected_dir=Path(args.output_dir) / "noise" / run_id,
                            )
                        )
    return chunks


def chunk_is_complete(chunk: Chunk) -> bool:
    return any(chunk.expected_dir.glob("*/*/noise_raw.csv"))


def run_chunk(chunk: Chunk) -> tuple[str, str | int]:
    print("RUN", " ".join(chunk.cmd), flush=True)
    try:
        proc = subprocess.run(chunk.cmd, timeout=chunk.timeout_seconds)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT {chunk.run_id}", flush=True)
        return chunk.run_id, "timeout"
    if proc.returncode == 0:
        print(f"DONE {chunk.run_id}", flush=True)
        return chunk.run_id, 0
    print(f"FAILED {chunk.run_id} rc={proc.returncode}", flush=True)
    return chunk.run_id, proc.returncode


def main() -> int:
    args = parse_args()
    jobs = max(1, int(args.jobs))
    chunks = build_chunks(args)
    if args.resume:
        original = len(chunks)
        chunks = [chunk for chunk in chunks if not chunk_is_complete(chunk)]
        print(f"Resume mode: skipped {original - len(chunks)} completed chunks.", flush=True)
    completed: list[str] = []
    failed: list[tuple[str, object]] = []

    if args.max_chunks is not None:
        print(f"Prepared {len(chunks)} chunks after max_chunks={args.max_chunks}.", flush=True)
    else:
        print(f"Prepared {len(chunks)} chunks.", flush=True)
    if args.dry_run:
        for chunk in chunks:
            print(chunk.run_id, "=>", " ".join(chunk.cmd), flush=True)
        return 0

    if jobs == 1:
        for index, chunk in enumerate(chunks, start=1):
            print(f"CHUNK {index}/{len(chunks)}", flush=True)
            run_id, status = run_chunk(chunk)
            if status == 0:
                completed.append(run_id)
            else:
                failed.append((run_id, status))
                if status == "timeout" and args.stop_on_timeout:
                    break
    else:
        print(f"Running up to {jobs} chunks in parallel.", flush=True)
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            future_to_chunk = {executor.submit(run_chunk, chunk): chunk for chunk in chunks}
            for future in as_completed(future_to_chunk):
                run_id, status = future.result()
                if status == 0:
                    completed.append(run_id)
                else:
                    failed.append((run_id, status))
                    if status == "timeout" and args.stop_on_timeout:
                        for pending in future_to_chunk:
                            pending.cancel()
                        break

    print("COMPLETED", completed, flush=True)
    print("FAILED", failed, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
