#!/usr/bin/env python3
"""Inverse-to-forward benchmark with a potentially suboptimal Greedy oracle.

This matches the paper's support-10, Q=100, random-span experiment, except
that oracle responses come from Reassign-then-Merge under the true conflict
rather than from the exhaustive strategic optimum.  Exhaustive search is still
used off-line to measure the oracle and learned-strategy optimality gaps.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from learning_w_coi.priors import reassign_then_merge_ic_repair  # noqa: E402
from run_empirical_inverse_forward_exact import (  # noqa: E402
    DATASET_LABELS,
    DEFAULT_PRIOR_RUN_DIR,
    MODEL_LABELS,
    _direction,
    _ic_violation,
    _interquantile_spread,
    _load_weight_bank,
    _partition_user_utility,
    _prior_bank_path,
    _query_diagnostics_at_budget,
    _reduce_support,
    collect_grid_slabs,
    estimate_bias_from_slabs,
    solve_exact_equilibrium,
)


DEFAULT_OUTPUT = (
    ROOT
    / "data/results/inverse_forward/paper/suboptimal_greedy_oracle_support10_q100"
)
DATASETS = ("credit_approval", "adult", "prosper", "bar_pass_prediction")
MODELS = ("linear_svm", "torch_mlp")
LAMBDAS = (0.1, 1.0, 5.0)
SUPPORT_SIZE = 10
DIRECTION_REPEATS = 5
QUERY_BUDGET = 100
BASE_SEED = 123
GRID_DELTA = 0.1
BISECTION_STEPS = 8
TOL = 1e-9


def _menu_oracle(means: np.ndarray, bias: np.ndarray):
    means = np.asarray(means, dtype=float)
    bias = np.asarray(bias, dtype=float)

    def _oracle(report: np.ndarray) -> np.ndarray:
        target = np.asarray(report, dtype=float) + bias
        losses = np.sum((means - target[None, :]) ** 2, axis=1)
        return means[int(np.argmin(losses))].copy()

    return _oracle


def _evaluate(task: dict[str, object]) -> dict[str, object]:
    started = time.perf_counter()
    dataset = str(task["dataset"])
    model = str(task["model"])
    direction_repeat = int(task["direction_repeat"])
    conflict_scale = float(task["lambda"])
    seed = int(task["seed"])
    prior_run_dir = Path(str(task["prior_run_dir"]))

    bank_path = _prior_bank_path(dataset, model, 0, prior_run_dir)
    support = _load_weight_bank(bank_path)[:SUPPORT_SIZE]
    reduced = _reduce_support(support)
    coords = reduced.coords
    rank = coords.shape[1]
    direction_rng = np.random.default_rng(seed)
    direction_full = _direction(
        reduced,
        kind="random_span",
        rng=direction_rng,
        ambient_dim=support.shape[1],
    )
    rho = _interquantile_spread(support @ direction_full)
    if rho <= 0.0:
        raise RuntimeError("Conflict-direction spread must be positive.")
    conflict_full = conflict_scale * rho * direction_full
    conflict = reduced.basis @ conflict_full
    normalizer = rho**2
    probs = np.full(SUPPORT_SIZE, 1.0 / SUPPORT_SIZE)

    optimum = solve_exact_equilibrium(coords, conflict, tol=TOL)
    if optimum.timed_out or optimum.n_partitions_checked != 115_975:
        raise RuntimeError("The true-conflict exhaustive search did not complete.")
    if optimum.epsilon_ic > TOL:
        raise RuntimeError("The strategic optimum failed IC verification.")

    greedy_started = time.perf_counter()
    oracle_strategy = reassign_then_merge_ic_repair(
        coords,
        conflict,
        probs,
        move_budget=10 * SUPPORT_SIZE,
        epsilon=0.0,
    )
    greedy_time = time.perf_counter() - greedy_started
    oracle_labels = oracle_strategy.partition.assignment
    oracle_means = oracle_strategy.partition.posterior_means
    oracle_utility = _partition_user_utility(coords, oracle_labels, oracle_means)
    oracle_epsilon = _ic_violation(coords, oracle_labels, oracle_means, conflict)
    if oracle_epsilon != 0.0:
        raise RuntimeError("The Greedy oracle failed exact IC verification.")
    oracle_gap = max(0.0, float(optimum.utility - oracle_utility))

    oracle = _menu_oracle(oracle_means, conflict)
    slabs, snapshots = collect_grid_slabs(
        oracle,
        coords,
        max_queries=QUERY_BUDGET,
        bisection_steps=BISECTION_STEPS,
        grid_delta=GRID_DELTA,
        grid_delta_mode="relative_box",
        grid_order="center_out",
        query_radius_scale=1.0,
        max_grid_points=1_000_000_000,
    )
    estimate = estimate_bias_from_slabs(slabs, rank, QUERY_BUDGET)
    query_diagnostics = _query_diagnostics_at_budget(snapshots, QUERY_BUDGET)
    conflict_hat = np.asarray(estimate["b_hat"], dtype=float)

    learned = solve_exact_equilibrium(coords, conflict_hat, tol=TOL)
    if learned.timed_out or learned.n_partitions_checked != 115_975:
        raise RuntimeError("The learned-conflict exhaustive search did not complete.")
    learned_epsilon_true = _ic_violation(
        coords, learned.labels, learned.means, conflict
    )
    learned_gap_signed = float(optimum.utility - learned.utility)
    learned_gap_abs = abs(learned_gap_signed)

    artifact_path = Path(str(task["artifact_path"]))
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_path,
        support=support,
        reduced_coords=coords,
        reduced_basis=reduced.basis,
        reduced_center=reduced.center,
        probs=probs,
        direction_full=direction_full,
        conflict_full=conflict_full,
        conflict_reduced=conflict,
        conflict_hat_reduced=conflict_hat,
        rho_interquantile=np.array(rho),
        lambda_value=np.array(conflict_scale),
        query_budget=np.array(QUERY_BUDGET),
        oracle_assignment=oracle_labels,
        oracle_means=oracle_means,
        optimum_assignment=optimum.labels,
        optimum_means=optimum.means,
        learned_assignment=learned.labels,
        learned_means=learned.means,
        oracle_utility=np.array(oracle_utility),
        optimum_utility=np.array(optimum.utility),
        learned_utility=np.array(learned.utility),
        oracle_gap_normalized=np.array(oracle_gap / normalizer),
        learned_gap_abs_normalized=np.array(learned_gap_abs / normalizer),
        oracle_epsilon=np.array(oracle_epsilon),
        learned_epsilon_true=np.array(learned_epsilon_true),
        rank_A=np.array(int(estimate["rank_A"])),
        queries_used=np.array(int(estimate["queries_used"])),
        direction_seed=np.array(seed),
    )

    return {
        "dataset": dataset,
        "model": model,
        "run": 0,
        "support_size": SUPPORT_SIZE,
        "support_rank": rank,
        "direction": "random_span",
        "direction_repeat": direction_repeat,
        "direction_seed": seed,
        "lambda": conflict_scale,
        "Q": QUERY_BUDGET,
        "rho_interquantile": rho,
        "oracle_responses": len(oracle_strategy.partition.cells),
        "oracle_opt_gap": oracle_gap / normalizer,
        "learned_strategy_opt_gap": learned_gap_abs / normalizer,
        "learned_strategy_opt_gap_signed": learned_gap_signed / normalizer,
        "oracle_epsilon_ic": oracle_epsilon / normalizer,
        "learned_epsilon_ic": learned_epsilon_true / normalizer,
        "optimal_responses": int(optimum.n_cells),
        "learned_responses": int(learned.n_cells),
        "rank_A": int(estimate["rank_A"]),
        "rank_coverage": int(estimate["rank_A"]) / rank,
        "queries_used": int(estimate["queries_used"]),
        "query_search_used": int(query_diagnostics["query_search_used"]),
        "query_bisect_used": int(query_diagnostics["query_bisect_used"]),
        "slabs_used": int(estimate["slabs_used"]),
        "conflict_error": float(np.linalg.norm(conflict_hat - conflict))
        / max(float(np.linalg.norm(conflict)), TOL),
        "oracle_utility": oracle_utility,
        "optimal_utility": float(optimum.utility),
        "learned_utility": float(learned.utility),
        "oracle_cells": len(oracle_strategy.partition.cells),
        "oracle_moves": int(oracle_strategy.phase1_moves),
        "oracle_fallback_used": int(oracle_strategy.fallback_used),
        "oracle_fallback_merges": int(oracle_strategy.partition.n_merges),
        "oracle_solve_time": greedy_time,
        "optimal_solve_time": float(optimum.solve_time),
        "learned_solve_time": float(learned.solve_time),
        "partitions_checked": int(optimum.n_partitions_checked),
        "learned_partitions_checked": int(learned.n_partitions_checked),
        "prior_bank_path": str(bank_path.relative_to(ROOT)),
        "artifact_path": str(artifact_path.relative_to(ROOT)),
        "elapsed_time": time.perf_counter() - started,
    }


def _sample_std(values: pd.Series) -> float:
    return float(values.std(ddof=1))


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["model", "lambda"], as_index=False)
        .agg(
            trials=("dataset", "size"),
            oracle_responses_mean=("oracle_responses", "mean"),
            oracle_responses_std=("oracle_responses", _sample_std),
            oracle_opt_gap_mean=("oracle_opt_gap", "mean"),
            oracle_opt_gap_std=("oracle_opt_gap", _sample_std),
            learned_strategy_opt_gap_mean=("learned_strategy_opt_gap", "mean"),
            learned_strategy_opt_gap_std=("learned_strategy_opt_gap", _sample_std),
            learned_epsilon_ic_mean=("learned_epsilon_ic", "mean"),
            learned_epsilon_ic_std=("learned_epsilon_ic", _sample_std),
            oracle_exact_rate=("oracle_opt_gap", lambda x: float((x <= 1e-9).mean())),
        )
        .sort_values(["model", "lambda"])
        .reset_index(drop=True)
    )


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def _write_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"\textbf{Model} & $\boldsymbol{\lambda}$ & \textbf{Oracle responses} & \textbf{Oracle opt. gap} & \textbf{Learned-strategy opt. gap} \\",
        r"\midrule",
    ]
    for model_index, model in enumerate(MODELS):
        model_rows = summary[summary["model"].eq(model)].sort_values("lambda")
        for row_index, (_, row) in enumerate(model_rows.iterrows()):
            model_cell = (
                rf"\multirow{{3}}{{*}}{{{MODEL_LABELS[model]}}}"
                if row_index == 0
                else ""
            )
            lines.append(
                f"{model_cell} & {row['lambda']:g} & "
                f"{_fmt(row['oracle_responses_mean'], row['oracle_responses_std'], 1)} & "
                f"{_fmt(row['oracle_opt_gap_mean'], row['oracle_opt_gap_std'])} & "
                f"{_fmt(row['learned_strategy_opt_gap_mean'], row['learned_strategy_opt_gap_std'])} \\\\"
            )
        if model_index == 0:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Inverse-to-forward performance after $100$ queries when the response oracle uses the potentially suboptimal Greedy strategy. Each row averages 20 instances across four datasets and five conflict directions on support-10 empirical priors. Oracle responses counts distinct learner responses under the true conflict $\bm c^\star$. Oracle opt. gap is the Greedy oracle's utility loss relative to the exhaustive Strategic optimum. Learned-strategy opt. gap is the absolute utility difference between the strategy optimized for the learned conflict and the exhaustive Strategic optimum under $\bm c^\star$. Both gaps are normalized by the squared interquantile spread $\rho^2$. The Greedy oracle is exactly IC under $\bm c^\star$; the learned strategy need not be, and its true-conflict IC error is retained in the accompanying results.}",
            r"\label{tab:inverse-forward-suboptimal-oracle}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prior-run-dir", type=Path, default=DEFAULT_PRIOR_RUN_DIR)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        raise SystemExit("jobs must be positive.")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    prior_run_dir = (
        args.prior_run_dir
        if args.prior_run_dir.is_absolute()
        else ROOT / args.prior_run_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, object]] = []
    for dataset in DATASETS:
        for model in MODELS:
            for direction_repeat in range(DIRECTION_REPEATS):
                seed = BASE_SEED + 1009 * direction_repeat
                for conflict_scale in LAMBDAS:
                    tasks.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "direction_repeat": direction_repeat,
                            "lambda": conflict_scale,
                            "seed": seed,
                            "prior_run_dir": str(prior_run_dir),
                            "artifact_path": str(
                                output_dir
                                / "artifacts"
                                / model
                                / dataset
                                / f"direction_{direction_repeat:02d}_lambda_{conflict_scale:g}.npz"
                            ),
                        }
                    )

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(_evaluate, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            try:
                rows.append(future.result())
            except Exception as exc:
                raise RuntimeError(
                    f"Failed {task['model']}/{task['dataset']}/"
                    f"direction={task['direction_repeat']}/lambda={task['lambda']}"
                ) from exc
            if index % 20 == 0 or index == len(tasks):
                print(f"completed {index}/{len(tasks)}", flush=True)

    raw = pd.DataFrame(rows).sort_values(
        ["model", "dataset", "direction_repeat", "lambda"]
    ).reset_index(drop=True)
    if len(raw) != 120:
        raise RuntimeError(f"Expected 120 evaluations, found {len(raw)}.")
    if not raw["oracle_epsilon_ic"].eq(0.0).all():
        raise RuntimeError("At least one Greedy oracle is not exactly IC.")
    if not raw["partitions_checked"].eq(115_975).all():
        raise RuntimeError("At least one exhaustive optimum is incomplete.")

    summary = _summarize(raw)
    raw.to_csv(output_dir / "suboptimal_oracle_raw.csv", index=False)
    summary.to_csv(output_dir / "suboptimal_oracle_summary.csv", index=False)
    _write_latex(summary, output_dir / "suboptimal_oracle_table.tex")
    manifest = {
        "support_size": SUPPORT_SIZE,
        "query_budget": QUERY_BUDGET,
        "lambdas": list(LAMBDAS),
        "datasets": list(DATASETS),
        "models": list(MODELS),
        "directions_per_model_dataset": DIRECTION_REPEATS,
        "instances_per_model_lambda": len(DATASETS) * DIRECTION_REPEATS,
        "oracle": "Reassign-then-Merge under the true conflict",
        "forward_strategy": "exhaustive strategic optimum under the learned conflict",
        "gap_normalization": "rho_interquantile squared",
        "query_strategy": "center-out relative-box grid with active slab refinement",
        "grid_delta": GRID_DELTA,
        "bisection_steps": BISECTION_STEPS,
        "move_budget": 10 * SUPPORT_SIZE,
        "partitions_per_exact_solve": 115_975,
        "jobs": args.jobs,
        "wall_time_seconds": time.perf_counter() - started,
        "prior_run_dir": str(prior_run_dir),
        "saved_artifacts": list(raw["artifact_path"]),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checksums: dict[str, str] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "sha256.json":
            checksums[str(path.relative_to(output_dir))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    (output_dir / "sha256.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n"
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Wrote results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
