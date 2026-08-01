#!/usr/bin/env python3
"""Summarize inverse-query rank coverage relative to the true oracle rank."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

from run_empirical_inverse_forward_exact import (
    _direction,
    _interquantile_spread,
    _load_weight_bank,
    _prior_bank_path,
    _reduce_support,
    solve_exact_equilibrium,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR_RUN_DIR = ROOT / "data" / "results" / "noiseless" / "bias_sweep_abs005_support50_svm_mlp"
DEFAULT_INPUTS = [
    ROOT
    / "data"
    / "results"
    / "inverse_forward"
    / "paper"
    / "empirical_exact_active_slab_support10_query_sweep_q100_q500"
    / "empirical_inverse_forward_raw.csv",
    ROOT
    / "data"
    / "results"
    / "inverse_forward"
    / "paper"
    / "empirical_exact_active_slab_support10_query_sweep_q100k"
    / "empirical_inverse_forward_raw.csv",
]
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--prior-run-dir", type=Path, default=DEFAULT_PRIOR_RUN_DIR)
    parser.add_argument("--queries", nargs="+", type=int, default=[100, 2000, 10000, 100000])
    parser.add_argument("--jobs", type=int, default=8)
    return parser.parse_args()


def _oracle_rank_task(task: tuple[str, str, int, float, str, int, int, Path]) -> dict[str, object]:
    dataset, model, run_index, c_value, direction_name, direction_repeat, support_size, prior_run_dir = task
    bank_path = _prior_bank_path(dataset, model, run_index, prior_run_dir)
    weights = _load_weight_bank(bank_path)[:support_size]
    reduced = _reduce_support(weights)
    rng = np.random.default_rng(123 + 1009 * direction_repeat)
    direction_full = _direction(
        reduced,
        kind=direction_name,
        rng=rng,
        ambient_dim=weights.shape[1],
    )
    rho = _interquantile_spread(weights @ direction_full)
    b_full = float(c_value) * rho * direction_full
    b_coords = reduced.basis @ b_full
    equilibrium = solve_exact_equilibrium(reduced.coords, b_coords)
    centered_means = equilibrium.means - np.mean(equilibrium.means, axis=0, keepdims=True)
    oracle_rank = int(np.linalg.matrix_rank(centered_means, tol=1e-8))
    return {
        "dataset": dataset,
        "model": model,
        "run": int(run_index),
        "support_size": int(support_size),
        "direction": direction_name,
        "direction_repeat": int(direction_repeat),
        "c": float(c_value),
        "support_rank": int(reduced.coords.shape[1]),
        "oracle_rank": oracle_rank,
        "known_n_cells": int(equilibrium.n_cells),
        "oracle_rank_cap": int(equilibrium.n_cells - 1),
    }


def _fmt(mean: float, std: float) -> str:
    return f"\\({mean:.2f} \\pm {std:.2f}\\)"


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be positive.")

    raw = pd.concat([pd.read_csv(path) for path in args.inputs], ignore_index=True)
    raw = raw[raw["Q"].isin(args.queries)].copy()
    raw = raw.drop_duplicates(
        [
            "dataset",
            "model",
            "run",
            "support_size",
            "direction",
            "direction_repeat",
            "c",
            "Q",
        ],
        keep="first",
    )

    config_cols = [
        "dataset",
        "model",
        "run",
        "c",
        "direction",
        "direction_repeat",
        "support_size",
    ]
    configs = raw[config_cols].drop_duplicates()
    tasks = [
        (
            row.dataset,
            row.model,
            int(row.run),
            float(row.c),
            row.direction,
            int(row.direction_repeat),
            int(row.support_size),
            args.prior_run_dir,
        )
        for row in configs.itertuples(index=False)
    ]
    if args.jobs == 1:
        oracle_rows = [_oracle_rank_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as executor:
            oracle_rows = list(executor.map(_oracle_rank_task, tasks))
    oracle = pd.DataFrame(oracle_rows)

    merged = raw.merge(
        oracle[
            [
                "dataset",
                "model",
                "run",
                "support_size",
                "direction",
                "direction_repeat",
                "c",
                "oracle_rank",
            ]
        ],
        on=["dataset", "model", "run", "support_size", "direction", "direction_repeat", "c"],
        how="left",
    )
    merged["rank_coverage"] = merged["rank_A"] / merged["oracle_rank"].replace(0, np.nan)

    print("Oracle-rank differs from K-1 in", int((oracle["oracle_rank"] != oracle["oracle_rank_cap"]).sum()), "instances")
    print()
    print("LaTeX rows:")
    for model in ["linear_svm", "torch_mlp"]:
        print(f"% {MODEL_LABELS[model]}")
        model_oracle = oracle[oracle["model"] == model]
        first = True
        for c_value in sorted(model_oracle["c"].unique()):
            oracle_group = model_oracle[model_oracle["c"] == c_value]
            cells = [
                _fmt(float(oracle_group["oracle_rank"].mean()), float(oracle_group["oracle_rank"].std(ddof=1)))
            ]
            for query in args.queries:
                query_group = merged[
                    (merged["model"] == model)
                    & (np.isclose(merged["c"], c_value))
                    & (merged["Q"] == query)
                ]
                cells.append(
                    _fmt(
                        float(query_group["rank_coverage"].mean()),
                        float(query_group["rank_coverage"].std(ddof=1)),
                    )
                )
            prefix = f"\\multirow{{6}}{{*}}{{{MODEL_LABELS[model]}}}" if first else ""
            first = False
            print(f"{prefix} & {c_value:g} & " + " & ".join(cells) + r" \\")
        print(r"\midrule")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
