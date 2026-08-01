#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from learning_w_coi.priors.finite import solve_finite_scalar_prior_dp  # noqa: E402


def _partition_posteriors(n: int, blocks: list[tuple[int, int]], posterior_means: np.ndarray) -> np.ndarray:
    posterior = np.empty(n, dtype=float)
    for block_idx, (lo, hi) in enumerate(blocks):
        posterior[lo : hi + 1] = float(posterior_means[block_idx])
    return posterior


def _utility_levels(s_values: np.ndarray, probs: np.ndarray, beta: float, partition) -> dict[str, float]:
    s_values = np.asarray(partition.s_values, dtype=float)
    probs = np.asarray(partition.probs, dtype=float)
    prior_mean = float(np.sum(probs * s_values))
    strategic_posteriors = _partition_posteriors(
        len(s_values),
        list(partition.blocks),
        np.asarray(partition.posterior_means, dtype=float),
    )
    utility_full = -float(beta**2)
    utility_non = -float(np.sum(probs * (prior_mean - (s_values + beta)) ** 2))
    utility_strategic = -float(np.sum(probs * (strategic_posteriors - (s_values + beta)) ** 2))
    prior_var = float(np.sum(probs * (s_values - prior_mean) ** 2))
    return {
        "prior_mean": prior_mean,
        "prior_var": prior_var,
        "utility_full_revelation": utility_full,
        "utility_non_strategic": utility_non,
        "utility_strategic": utility_strategic,
        "gain_strategic_vs_non_strategic": utility_strategic - utility_non,
        "gain_strategic_vs_full": utility_strategic - utility_full,
        "gap_closed_vs_non_strategic": (utility_strategic - utility_non) / (utility_full - utility_non)
        if abs(utility_full - utility_non) > 1e-15
        else float("nan"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic support-size scaling for noiseless finite-prior DP.")
    parser.add_argument("--supports", nargs="*", type=int, default=[100, 200, 500, 1000, 2000, 5000])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--beta", type=float, default=None, help="Single conflict magnitude.")
    parser.add_argument(
        "--betas",
        nargs="*",
        type=float,
        default=None,
        help="Conflict magnitudes to sweep. Overrides --beta when provided.",
    )
    parser.add_argument("--distribution", choices=["uniform", "normal"], default="uniform")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        default="data/results/noiseless/synthetic_dp_scaling",
        help="Directory for raw and summary outputs.",
    )
    return parser.parse_args()


def _support(n: int, *, seed: int, distribution: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        values = rng.uniform(0.0, 1.0, size=n)
    elif distribution == "normal":
        values = rng.normal(0.0, 1.0, size=n)
    else:
        raise ValueError(distribution)
    return np.sort(values)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "synthetic_dp_scaling_raw.csv"
    summary_path = out_dir / "synthetic_dp_scaling_summary.csv"
    rows: list[dict[str, object]] = []
    if raw_path.exists():
        rows.extend(pd.read_csv(raw_path).to_dict("records"))
        completed = {
            (float(row.get("beta", args.beta if args.beta is not None else 0.05)), int(row["support"]), int(row["seed"]), int(row["repeat"]))
            for row in rows
        }
    else:
        completed = set()

    betas = args.betas if args.betas else [0.05 if args.beta is None else args.beta]
    for beta in betas:
        for n in args.supports:
            for seed in args.seeds:
                values = _support(n, seed=seed, distribution=args.distribution)
                probs = np.full(n, 1.0 / n, dtype=float)
                for repeat in range(args.repeats):
                    key = (float(beta), int(n), int(seed), int(repeat))
                    if key in completed:
                        print(f"skip beta={beta} support={n} seed={seed} repeat={repeat}", flush=True)
                        continue
                    print(f"run beta={beta} support={n} seed={seed} repeat={repeat}", flush=True)
                    start = time.perf_counter()
                    partition = solve_finite_scalar_prior_dp(values, probs, beta=beta, tol=1e-10, decimals=12)
                    elapsed = time.perf_counter() - start
                    rows.append(
                        {
                            "support": int(n),
                            "seed": int(seed),
                            "repeat": int(repeat),
                            "beta": float(beta),
                            "distribution": args.distribution,
                            "time_dp_s": float(elapsed),
                            "n_intervals": int(partition.n_intervals),
                            "objective": float(partition.objective),
                            **_utility_levels(values, probs, float(beta), partition),
                        }
                    )
                raw = pd.DataFrame(rows)
                raw.to_csv(raw_path, index=False)
                summary = (
                    raw.groupby(["beta", "support"])
                    .agg(
                        trials=("time_dp_s", "count"),
                        time_dp_mean_s=("time_dp_s", "mean"),
                        time_dp_std_s=("time_dp_s", "std"),
                        time_dp_min_s=("time_dp_s", "min"),
                        time_dp_max_s=("time_dp_s", "max"),
                        intervals_mean=("n_intervals", "mean"),
                        utility_full_revelation_mean=("utility_full_revelation", "mean"),
                        utility_non_strategic_mean=("utility_non_strategic", "mean"),
                        utility_strategic_mean=("utility_strategic", "mean"),
                        gain_strategic_vs_non_strategic_mean=("gain_strategic_vs_non_strategic", "mean"),
                        gap_closed_vs_non_strategic_mean=("gap_closed_vs_non_strategic", "mean"),
                    )
                    .reset_index()
                )
                summary.to_csv(summary_path, index=False)
                print(f"done support={n} time={elapsed:.3f}s intervals={partition.n_intervals}", flush=True)

    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby(["beta", "support"])
        .agg(
            trials=("time_dp_s", "count"),
            time_dp_mean_s=("time_dp_s", "mean"),
            time_dp_std_s=("time_dp_s", "std"),
            time_dp_min_s=("time_dp_s", "min"),
            time_dp_max_s=("time_dp_s", "max"),
            intervals_mean=("n_intervals", "mean"),
            utility_full_revelation_mean=("utility_full_revelation", "mean"),
            utility_non_strategic_mean=("utility_non_strategic", "mean"),
            utility_strategic_mean=("utility_strategic", "mean"),
            gain_strategic_vs_non_strategic_mean=("gain_strategic_vs_non_strategic", "mean"),
            gap_closed_vs_non_strategic_mean=("gap_closed_vs_non_strategic", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(summary_path, index=False)
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nWrote {raw_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
