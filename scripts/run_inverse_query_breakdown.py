#!/usr/bin/env python3
"""Measure where active-slab grid queries are spent in inverse recovery."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_empirical_inverse_forward_exact import (
    _direction,
    _interquantile_spread,
    _load_weight_bank,
    _make_oracle,
    _prior_bank_path,
    _query_diagnostics_at_budget,
    _reduce_support,
    collect_grid_slabs,
    estimate_bias_from_slabs,
    solve_exact_equilibrium,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR_RUN_DIR = ROOT / "data" / "results" / "noiseless" / "bias_sweep_abs005_support50_svm_mlp"
DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "bar_pass_prediction": "School Admission",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["credit_approval", "adult", "prosper", "bar_pass_prediction"],
    )
    parser.add_argument("--models", nargs="+", default=["linear_svm", "torch_mlp"])
    parser.add_argument("--support-size", type=int, default=10)
    parser.add_argument("--direction-repeats", type=int, default=5)
    parser.add_argument("--c-values", nargs="+", type=float, default=[0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--q-values", nargs="+", type=int, default=[100, 2000, 10000, 100000])
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--grid-delta", type=float, default=0.1)
    parser.add_argument("--grid-delta-mode", choices=["absolute", "relative_box"], default="relative_box")
    parser.add_argument("--grid-order", choices=["lexicographic", "center_out"], default="center_out")
    parser.add_argument("--bisection-steps", type=int, default=8)
    parser.add_argument("--max-grid-points", type=int, default=1_000_000_000)
    parser.add_argument("--query-radius-scale", type=float, default=1.0)
    parser.add_argument("--prior-run-dir", type=Path, default=DEFAULT_PRIOR_RUN_DIR)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "results" / "inverse_forward" / "paper" / "query_breakdown",
    )
    return parser.parse_args()


def _task(task: dict[str, object]) -> list[dict[str, object]]:
    dataset = str(task["dataset"])
    model = str(task["model"])
    support_size = int(task["support_size"])
    direction_repeat = int(task["direction_repeat"])
    c_value = float(task["c_value"])
    q_values = list(task["q_values"])
    prior_run_dir = Path(task["prior_run_dir"])
    run_index = int(task["run_index"])
    seed = int(task["seed"])

    weights = _load_weight_bank(_prior_bank_path(dataset, model, run_index, prior_run_dir))[:support_size]
    reduced = _reduce_support(weights)
    coords = reduced.coords
    rng = np.random.default_rng(seed + 1009 * direction_repeat)
    direction_full = _direction(
        reduced,
        kind="random_span",
        rng=rng,
        ambient_dim=weights.shape[1],
    )
    rho = _interquantile_spread(weights @ direction_full)
    b_full = c_value * rho * direction_full
    b_coords = reduced.basis @ b_full

    true_equilibrium = solve_exact_equilibrium(coords, b_coords)
    centered_means = true_equilibrium.means - np.mean(true_equilibrium.means, axis=0, keepdims=True)
    oracle_rank = int(np.linalg.matrix_rank(centered_means, tol=1e-8))
    oracle = _make_oracle(true_equilibrium, b_coords)
    slabs, snapshots = collect_grid_slabs(
        oracle,
        coords,
        max_queries=max(q_values),
        bisection_steps=int(task["bisection_steps"]),
        grid_delta=float(task["grid_delta"]),
        grid_delta_mode=str(task["grid_delta_mode"]),
        grid_order=str(task["grid_order"]),
        query_radius_scale=float(task["query_radius_scale"]),
        max_grid_points=int(task["max_grid_points"]),
    )

    rows: list[dict[str, object]] = []
    for query_budget in q_values:
        estimate = estimate_bias_from_slabs(slabs, coords.shape[1], int(query_budget))
        diagnostics = _query_diagnostics_at_budget(snapshots, int(query_budget))
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "run": run_index,
                "support_size": support_size,
                "direction": "random_span",
                "direction_repeat": direction_repeat,
                "c": c_value,
                "Q": int(query_budget),
                "support_rank": int(coords.shape[1]),
                "oracle_rank": oracle_rank,
                "known_n_cells": int(true_equilibrium.n_cells),
                "rank_A": int(estimate["rank_A"]),
                "rank_coverage": (
                    float(estimate["rank_A"]) / float(oracle_rank) if oracle_rank > 0 else float("nan")
                ),
                "query_search_used": int(diagnostics["query_search_used"]),
                "query_bisect_used": int(diagnostics["query_bisect_used"]),
                "response_change_pairs": int(diagnostics["response_change_pairs"]),
                "independent_change_pairs": int(diagnostics["independent_change_pairs"]),
                "slabs_used": int(estimate["slabs_used"]),
                "true_solve_time": float(true_equilibrium.solve_time),
            }
        )
    return rows


def _fmt(mean: float, std: float) -> str:
    if not np.isfinite(std):
        std = 0.0
    return f"\\({mean:.1f} \\pm {std:.1f}\\)"


def _fmt_coverage(mean: float, std: float) -> str:
    if not np.isfinite(std):
        std = 0.0
    return f"\\({mean:.2f} \\pm {std:.2f}\\)"


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for dataset in args.datasets:
        for model in args.models:
            for direction_repeat in range(args.direction_repeats):
                for c_value in args.c_values:
                    tasks.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "support_size": args.support_size,
                            "direction_repeat": direction_repeat,
                            "c_value": c_value,
                            "q_values": args.q_values,
                            "prior_run_dir": args.prior_run_dir,
                            "run_index": args.run_index,
                            "seed": args.seed,
                            "grid_delta": args.grid_delta,
                            "grid_delta_mode": args.grid_delta_mode,
                            "grid_order": args.grid_order,
                            "bisection_steps": args.bisection_steps,
                            "max_grid_points": args.max_grid_points,
                            "query_radius_scale": args.query_radius_scale,
                        }
                    )

    if args.jobs == 1:
        grouped = [_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as executor:
            grouped = list(executor.map(_task, tasks))
    raw = pd.DataFrame([row for rows in grouped for row in rows])
    raw_path = output_dir / "query_breakdown_raw.csv"
    summary_path = output_dir / "query_breakdown_summary.csv"
    raw.to_csv(raw_path, index=False)

    summary = (
        raw.groupby("Q", as_index=False)
        .agg(
            configs=("rank_A", "count"),
            query_search_mean=("query_search_used", "mean"),
            query_search_std=("query_search_used", "std"),
            query_bisect_mean=("query_bisect_used", "mean"),
            query_bisect_std=("query_bisect_used", "std"),
            response_change_mean=("response_change_pairs", "mean"),
            response_change_std=("response_change_pairs", "std"),
            independent_change_mean=("independent_change_pairs", "mean"),
            independent_change_std=("independent_change_pairs", "std"),
            rank_coverage_mean=("rank_coverage", "mean"),
            rank_coverage_std=("rank_coverage", "std"),
        )
        .sort_values("Q")
    )
    summary.to_csv(summary_path, index=False)

    print(f"Saved raw query breakdown to {raw_path.relative_to(ROOT)}")
    print(f"Saved summary to {summary_path.relative_to(ROOT)}")
    print()
    print(summary.to_string(index=False))
    print()
    print("LaTeX rows:")
    for row in summary.itertuples(index=False):
        q_label = {
            100: "100",
            2000: r"2\mathrm{k}",
            10000: r"10\mathrm{k}",
            100000: r"100\mathrm{k}",
        }.get(int(row.Q), str(int(row.Q)))
        print(
            rf"\({q_label}\) & "
            + " & ".join(
                [
                    _fmt(row.query_search_mean, row.query_search_std),
                    _fmt(row.query_bisect_mean, row.query_bisect_std),
                    _fmt(row.response_change_mean, row.response_change_std),
                    _fmt(row.independent_change_mean, row.independent_change_std),
                    _fmt_coverage(row.rank_coverage_mean, row.rank_coverage_std),
                ]
            )
            + r" \\"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
