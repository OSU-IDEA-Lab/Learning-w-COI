#!/usr/bin/env python3
"""Compare exact-optimal, reassign-then-merge, and one-cell mechanisms at n=10."""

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
    _reduce_support,
    solve_exact_equilibrium,
)
from run_ic_repair_conflict_sweep import (  # noqa: E402
    DATASET_LABELS,
    DATASET_ORDER,
    MODEL_LABELS,
    MODEL_ORDER,
    _critical_beta,
    _load_bank,
    _load_direction,
    _resolve,
)


DEFAULT_RAW = (
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/svm_full_rerun_raw_combined.csv",
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/mlp_full_rerun_raw_combined.csv",
)
DEFAULT_OUTPUT = ROOT / "data/results/support10_optimal_greedy_20261026"
SUPPORT_SIZE = 10
EXPECTED_PARTITIONS = 115_975
TOL = 1e-10
MATCH_TOL = 1e-9


def _menu_metrics(
    support: np.ndarray,
    conflict: np.ndarray,
    labels: np.ndarray,
    means: np.ndarray,
) -> tuple[float, float]:
    targets = support + conflict
    losses = (
        np.sum(targets**2, axis=1)[:, None]
        + np.sum(means**2, axis=1)[None, :]
        - 2.0 * targets @ means.T
    )
    assigned = np.sum((means[labels] - targets) ** 2, axis=1)
    preferred = np.argmin(losses, axis=1)
    preferred_losses = np.sum((means[preferred] - targets) ** 2, axis=1)
    epsilon = float(np.max(np.maximum(assigned - preferred_losses, 0.0), initial=0.0))
    return -float(np.mean(assigned)), epsilon


def _evaluate(task: dict[str, object]) -> dict[str, object]:
    started = time.perf_counter()
    support = _load_bank(str(task["prior_bank_path"]), SUPPORT_SIZE)
    direction = np.asarray(task["direction"], dtype=float)
    beta_critical = _critical_beta(support, direction)
    beta = float(task["alpha"]) * beta_critical
    conflict = beta * direction
    probs = np.full(SUPPORT_SIZE, 1.0 / SUPPORT_SIZE)
    condition_a_max_violation = max(
        2.0 * abs(float(conflict @ (support[left] - support[right])))
        - float(np.sum((support[left] - support[right]) ** 2))
        for left in range(SUPPORT_SIZE)
        for right in range(left + 1, SUPPORT_SIZE)
    )
    require_violation = bool(task.get("require_full_revelation_violation", True))
    if require_violation and condition_a_max_violation <= 0.0:
        raise RuntimeError("Constructed conflict does not violate full-revelation IC.")
    if not require_violation and condition_a_max_violation > TOL:
        raise RuntimeError("Constructed conflict unexpectedly violates full-revelation IC.")
    conflict_setup_time = time.perf_counter() - started

    reduced = _reduce_support(support)
    reduced_conflict = reduced.basis @ conflict
    exact = solve_exact_equilibrium(reduced.coords, reduced_conflict, tol=TOL)
    if exact.timed_out or exact.n_partitions_checked != EXPECTED_PARTITIONS:
        raise RuntimeError("The exhaustive partition search did not complete.")
    exact_means = reduced.center[None, :] + exact.means @ reduced.basis
    utility_optimal, epsilon_optimal = _menu_metrics(
        support,
        conflict,
        exact.labels.astype(int),
        exact_means,
    )
    if epsilon_optimal > TOL:
        raise RuntimeError("The exhaustive optimum failed ambient IC verification.")

    greedy_started = time.perf_counter()
    greedy = reassign_then_merge_ic_repair(
        support,
        conflict,
        probs,
        move_budget=10 * SUPPORT_SIZE,
        epsilon=0.0,
    )
    greedy_solve_time = time.perf_counter() - greedy_started
    utility_greedy, epsilon_greedy = _menu_metrics(
        support,
        conflict,
        greedy.partition.assignment,
        greedy.partition.posterior_means,
    )
    if epsilon_greedy != 0.0:
        raise RuntimeError("Reassign-then-Merge failed exact IC verification.")

    one_mean = np.mean(support, axis=0, keepdims=True)
    utility_uninformative, epsilon_uninformative = _menu_metrics(
        support,
        conflict,
        np.zeros(SUPPORT_SIZE, dtype=int),
        one_mean,
    )
    welfare_range = utility_optimal - utility_uninformative
    normalized_greedy = (
        (utility_greedy - utility_uninformative) / welfare_range
        if welfare_range > TOL
        else np.nan
    )
    exact_utility_match = bool(
        np.isfinite(normalized_greedy)
        and abs(float(normalized_greedy) - 1.0) <= MATCH_TOL
    )
    if utility_greedy > utility_optimal + 1e-8:
        raise RuntimeError("Greedy utility exceeds the exhaustive optimum.")

    artifact_path = Path(str(task["artifact_path"]))
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_started = time.perf_counter()
    np.savez_compressed(
        artifact_path,
        support=support,
        probs=probs,
        conflict_vector=conflict,
        unit_direction=direction,
        beta_critical=np.array(beta_critical),
        alpha=np.array(task["alpha"]),
        beta=np.array(beta),
        uninformative_assignment=np.zeros(SUPPORT_SIZE, dtype=int),
        uninformative_posterior_means=one_mean,
        greedy_assignment=greedy.partition.assignment,
        greedy_posterior_means=greedy.partition.posterior_means,
        optimal_assignment=exact.labels.astype(int),
        optimal_posterior_means=exact_means,
        utility_uninformative=np.array(utility_uninformative),
        utility_greedy=np.array(utility_greedy),
        utility_optimal=np.array(utility_optimal),
        normalized_greedy=np.array(normalized_greedy),
        exact_utility_match=np.array(int(exact_utility_match)),
        optimal_gain_over_uninformative=np.array(welfare_range),
        epsilon_uninformative=np.array(epsilon_uninformative),
        epsilon_greedy=np.array(epsilon_greedy),
        epsilon_optimal=np.array(epsilon_optimal),
        condition_a_max_violation=np.array(condition_a_max_violation),
        partitions_checked=np.array(exact.n_partitions_checked),
        move_budget=np.array(10 * SUPPORT_SIZE),
        greedy_phase1_moves=np.array(greedy.phase1_moves),
        greedy_fallback_used=np.array(int(greedy.fallback_used)),
        greedy_fallback_merges=np.array(greedy.partition.n_merges),
        exact_solve_time=np.array(exact.solve_time),
        greedy_solve_time=np.array(greedy_solve_time),
        conflict_setup_time=np.array(conflict_setup_time),
        direction_sha256=np.array(
            hashlib.sha256(
                np.round(np.asarray(direction, dtype="<f8"), decimals=12).tobytes()
            ).hexdigest()
        ),
        direction_index=np.array(int(task.get("direction_index", 0))),
        direction_seed=np.array(int(task.get("direction_seed", -1))),
    )
    artifact_write_time = time.perf_counter() - artifact_started

    return {
        "model": task["model"],
        "dataset": task["dataset"],
        "run": task["run"],
        "alpha": task["alpha"],
        "support_size": SUPPORT_SIZE,
        "support_rank": int(reduced.coords.shape[1]),
        "param_dim": support.shape[1],
        "beta_critical": beta_critical,
        "beta": beta,
        "condition_a_max_violation": condition_a_max_violation,
        "utility_uninformative": utility_uninformative,
        "utility_greedy": utility_greedy,
        "utility_optimal": utility_optimal,
        "normalized_uninformative": 0.0,
        "normalized_greedy": normalized_greedy,
        "exact_utility_match": int(exact_utility_match),
        "normalized_optimal": 1.0 if welfare_range > TOL else np.nan,
        "optimal_gain_over_uninformative": welfare_range,
        "epsilon_uninformative": epsilon_uninformative,
        "epsilon_greedy": epsilon_greedy,
        "epsilon_optimal": epsilon_optimal,
        "greedy_cells": len(greedy.partition.cells),
        "optimal_cells": int(exact.n_cells),
        "greedy_phase1_moves": greedy.phase1_moves,
        "greedy_fallback_used": int(greedy.fallback_used),
        "greedy_fallback_merges": greedy.partition.n_merges,
        "partitions_checked": exact.n_partitions_checked,
        "solve_time": exact.solve_time,
        "conflict_setup_time": conflict_setup_time,
        "greedy_solve_time": greedy_solve_time,
        "artifact_write_time": artifact_write_time,
        "elapsed_time": time.perf_counter() - started,
        "prior_bank_path": task["prior_bank_path"],
        "direction_source": task["direction_source"],
        "direction_index": int(task.get("direction_index", 0)),
        "direction_seed": int(task.get("direction_seed", -1)),
        "matched_trial": str(
            task.get("matched_trial", f"run_{int(task['run']):03d}_direction_000")
        ),
        "artifact_path": str(artifact_path.relative_to(ROOT)),
    }


def _collect_tasks(raw_paths: list[Path], alpha: float) -> list[dict[str, object]]:
    raw = pd.concat([pd.read_csv(_resolve(path)) for path in raw_paths], ignore_index=True)
    report = raw[raw["outcome"].eq("report")].copy()
    keys = ["model", "dataset", "run"]
    for column in ("prior_bank_path", "bias_direction_sha256"):
        if not report.groupby(keys)[column].nunique().eq(1).all():
            raise RuntimeError(f"{column} changes across saved conflict magnitudes.")
    unique = report.sort_values(keys + ["bias_scale"]).drop_duplicates(keys)
    tasks: list[dict[str, object]] = []
    for row in unique.itertuples(index=False):
        tasks.append(
            {
                "model": row.model,
                "dataset": row.dataset,
                "run": int(row.run),
                "alpha": alpha,
                "prior_bank_path": row.prior_bank_path,
                "direction": _load_direction(row.conflict_vector_path),
                "direction_source": row.conflict_vector_path,
            }
        )
    if len(tasks) != 24:
        raise RuntimeError(f"Expected 24 unique trials, found {len(tasks)}.")
    return tasks


def _sample_std(series: pd.Series) -> float:
    return float(series.std(ddof=1)) if len(series) > 1 else float("nan")


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (model, dataset), group in raw.groupby(["model", "dataset"]):
        informative = group["optimal_gain_over_uninformative"] > TOL
        comparable = group[informative]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "n_trials": len(group),
                "informative_optimum_trials": int(informative.sum()),
                "greedy_normalized_mean": float(comparable["normalized_greedy"].mean()),
                "greedy_normalized_std": _sample_std(comparable["normalized_greedy"]),
                "greedy_cells_mean": float(group["greedy_cells"].mean()),
                "greedy_cells_std": _sample_std(group["greedy_cells"]),
                "optimal_cells_mean": float(group["optimal_cells"].mean()),
                "optimal_cells_std": _sample_std(group["optimal_cells"]),
                "greedy_moves_mean": float(group["greedy_phase1_moves"].mean()),
                "greedy_moves_std": _sample_std(group["greedy_phase1_moves"]),
                "greedy_fallback_rate": float(group["greedy_fallback_used"].mean()),
                "solve_time_mean": float(group["solve_time"].mean()),
            }
        )
    summary = pd.DataFrame(rows)
    summary["_model_order"] = summary["model"].map(MODEL_ORDER)
    summary["_dataset_order"] = summary["dataset"].map(DATASET_ORDER)
    return summary.sort_values(["_model_order", "_dataset_order"]).drop(
        columns=["_model_order", "_dataset_order"]
    )


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def _write_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"Model & Dataset & Uninformative & Reassign-then-Merge & Optimal & Greedy cells & Optimal cells & Exact trials \\",
        r"\midrule",
    ]
    last_model = None
    for row in summary.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        last_model = row.model
        greedy = (
            _fmt(row.greedy_normalized_mean, row.greedy_normalized_std)
            if row.informative_optimum_trials > 0
            else "---"
        )
        lines.append(
            " & ".join(
                [
                    model,
                    DATASET_LABELS[row.dataset],
                    "$0$",
                    greedy,
                    "$1$",
                    _fmt(row.greedy_cells_mean, row.greedy_cells_std, 1),
                    _fmt(row.optimal_cells_mean, row.optimal_cells_std, 1),
                    f"${int(row.informative_optimum_trials)}/{int(row.n_trials)}$",
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Support-10 comparison at the geometry-normalized violating conflict "
            r"$c=2\beta_{\mathrm{crit}}\hat c$. Welfare is normalized using the one-cell "
            r"uninformative mechanism as 0 and the user-optimal exactly IC partition as 1. "
            r"Optimal exhaustively searches all $B_{10}=115{,}975$ deterministic partitions. "
            r"Reassign-then-Merge, Optimal, and Uninformative have empirical "
            r"$\varepsilon_{\mathrm{IC}}=0$ in every trial. Exact trials counts trials where "
            r"the optimal IC mechanism is strictly more informative than one cell.}",
            r"\label{tab:support10-optimal-greedy}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, nargs="+", default=list(DEFAULT_RAW))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.alpha <= 1.0:
        raise SystemExit("alpha must exceed 1 so full revelation violates IC.")
    if args.jobs < 1:
        raise SystemExit("jobs must be positive.")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = _collect_tasks(args.raw, args.alpha)
    for task in tasks:
        token = str(args.alpha).replace(".", "p")
        task["artifact_path"] = str(
            output_dir
            / "artifacts"
            / str(task["model"])
            / str(task["dataset"])
            / f"run_{int(task['run']):03d}_alpha_{token}.npz"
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
                    f"Failed {task['model']}/{task['dataset']}/run={task['run']}"
                ) from exc
            if index % 8 == 0 or index == len(tasks):
                print(f"completed {index}/{len(tasks)}", flush=True)

    raw = pd.DataFrame(rows).sort_values(["model", "dataset", "run"]).reset_index(drop=True)
    if len(raw) != 24 or not raw["partitions_checked"].eq(EXPECTED_PARTITIONS).all():
        raise RuntimeError("The exhaustive experiment is incomplete.")
    if not raw["epsilon_greedy"].eq(0.0).all() or not (raw["epsilon_optimal"] <= TOL).all():
        raise RuntimeError("At least one reported mechanism failed IC.")
    summary = _summarize(raw)
    raw.to_csv(output_dir / "support10_optimal_greedy_raw.csv", index=False)
    summary.to_csv(output_dir / "support10_optimal_greedy_summary.csv", index=False)
    _write_latex(summary, output_dir / "support10_optimal_greedy.tex")
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "support_size": SUPPORT_SIZE,
                "support_selection": "first 10 atoms of each saved 50-atom bank",
                "alpha": args.alpha,
                "partitions_per_trial": EXPECTED_PARTITIONS,
                "n_trials": len(raw),
                "wall_time_seconds": time.perf_counter() - started,
                "jobs": args.jobs,
                "move_budget": 10 * SUPPORT_SIZE,
                "ic_tolerance_exhaustive": TOL,
                "ic_tolerance_greedy": 0.0,
                "conflict_rule": "c = alpha * beta_critical * saved_unit_direction",
                "raw_inputs": [str(path) for path in args.raw],
                "saved_artifacts": [str(path) for path in raw["artifact_path"]],
            },
            indent=2,
        )
        + "\n"
    )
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
