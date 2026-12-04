#!/usr/bin/env python3
"""Benchmark support-15 Greedy and project exhaustive-search runtime."""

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
)
from run_support10_conflict_sweep import (  # noqa: E402
    DEFAULT_RAW,
    _collect_tasks,
)
from run_support10_optimal_greedy import _menu_metrics  # noqa: E402


SUPPORT_SIZE = 15
ALPHA = 2.0
MOVE_BUDGET = 10 * SUPPORT_SIZE
BELL_15 = 1_382_958_545
DEFAULT_OUTPUT = ROOT / "data/results/support15_greedy_benchmark_20261029"


def _evaluate_greedy(task: dict[str, object]) -> dict[str, object]:
    support = _load_bank(str(task["prior_bank_path"]), SUPPORT_SIZE)
    direction = np.asarray(task["direction"], dtype=float)
    beta_critical = _critical_beta(support, direction)
    conflict = ALPHA * beta_critical * direction
    probs = np.full(SUPPORT_SIZE, 1.0 / SUPPORT_SIZE)

    started = time.perf_counter()
    greedy = reassign_then_merge_ic_repair(
        support,
        conflict,
        probs,
        move_budget=MOVE_BUDGET,
        epsilon=0.0,
    )
    greedy_time = time.perf_counter() - started
    utility_greedy, epsilon_greedy = _menu_metrics(
        support,
        conflict,
        greedy.partition.assignment,
        greedy.partition.posterior_means,
    )
    one_mean = np.mean(support, axis=0, keepdims=True)
    utility_non_strategic, epsilon_non_strategic = _menu_metrics(
        support,
        conflict,
        np.zeros(SUPPORT_SIZE, dtype=int),
        one_mean,
    )
    utility_full, epsilon_full = _menu_metrics(
        support,
        conflict,
        np.arange(SUPPORT_SIZE, dtype=int),
        support,
    )
    upper_bound_range = utility_full - utility_non_strategic
    upper_bound_welfare = (
        (utility_greedy - utility_non_strategic) / upper_bound_range
        if upper_bound_range > 0.0
        else float("nan")
    )
    if epsilon_greedy != 0.0:
        raise RuntimeError("Support-15 Greedy failed exact IC verification.")
    if epsilon_non_strategic != 0.0:
        raise RuntimeError("Non-strategic strategy failed IC verification.")
    if epsilon_full <= 0.0:
        raise RuntimeError("Full revelation should violate IC at alpha=2.")

    artifact_path = Path(str(task["artifact_path"]))
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_path,
        support=support,
        probs=probs,
        unit_direction=direction,
        conflict_vector=conflict,
        beta_critical=np.array(beta_critical),
        alpha=np.array(ALPHA),
        move_budget=np.array(MOVE_BUDGET),
        greedy_assignment=greedy.partition.assignment,
        greedy_posterior_means=greedy.partition.posterior_means,
        utility_non_strategic=np.array(utility_non_strategic),
        utility_greedy=np.array(utility_greedy),
        utility_full_upper_bound=np.array(utility_full),
        upper_bound_welfare=np.array(upper_bound_welfare),
        epsilon_greedy=np.array(epsilon_greedy),
        epsilon_full=np.array(epsilon_full),
        greedy_time=np.array(greedy_time),
        greedy_moves=np.array(greedy.phase1_moves),
        greedy_fallback_used=np.array(int(greedy.fallback_used)),
        greedy_fallback_merges=np.array(greedy.partition.n_merges),
    )
    return {
        "model": task["model"],
        "dataset": task["dataset"],
        "run": int(task["run"]),
        "direction_index": int(task["direction_index"]),
        "matched_trial": task["matched_trial"],
        "support_size": SUPPORT_SIZE,
        "alpha": ALPHA,
        "beta_critical": beta_critical,
        "greedy_time_ms": 1_000.0 * greedy_time,
        "greedy_cells": len(greedy.partition.cells),
        "greedy_moves": int(greedy.phase1_moves),
        "greedy_fallback_used": int(greedy.fallback_used),
        "greedy_fallback_merges": int(greedy.partition.n_merges),
        "epsilon_greedy": epsilon_greedy,
        "epsilon_full": epsilon_full,
        "utility_non_strategic": utility_non_strategic,
        "utility_greedy": utility_greedy,
        "utility_full_upper_bound": utility_full,
        "upper_bound_welfare": upper_bound_welfare,
        "prior_bank_path": task["prior_bank_path"],
        "artifact_path": str(artifact_path.relative_to(ROOT)),
    }


def _benchmark_exhaustive(task: dict[str, object]) -> dict[str, object]:
    support = _load_bank(str(task["prior_bank_path"]), SUPPORT_SIZE)
    direction = np.asarray(task["direction"], dtype=float)
    beta_critical = _critical_beta(support, direction)
    conflict = ALPHA * beta_critical * direction
    reduced = _reduce_support(support)
    reduced_conflict = reduced.basis @ conflict
    seconds = float(task["benchmark_seconds"])
    partial = solve_exact_equilibrium(
        reduced.coords,
        reduced_conflict,
        tol=1e-10,
        max_seconds=seconds,
    )
    if not partial.timed_out:
        raise RuntimeError("Support-15 exhaustive benchmark unexpectedly completed.")
    partitions_per_second = partial.n_partitions_checked / partial.solve_time
    projected_seconds = BELL_15 / partitions_per_second
    return {
        "model": task["model"],
        "dataset": task["dataset"],
        "run": int(task["run"]),
        "direction_index": int(task["direction_index"]),
        "support_rank": reduced.coords.shape[1],
        "benchmark_seconds": partial.solve_time,
        "partitions_checked": partial.n_partitions_checked,
        "partitions_per_second": partitions_per_second,
        "projected_exhaustive_seconds": projected_seconds,
        "projected_exhaustive_hours": projected_seconds / 3_600.0,
    }


def _sample_std(values: pd.Series) -> float:
    return float(values.std(ddof=1))


def _summarize(raw: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    greedy = (
        raw.groupby(["model", "dataset"], as_index=False)
        .agg(
            trials=("run", "size"),
            greedy_time_ms_mean=("greedy_time_ms", "mean"),
            greedy_time_ms_std=("greedy_time_ms", _sample_std),
            greedy_cells_mean=("greedy_cells", "mean"),
            greedy_cells_std=("greedy_cells", _sample_std),
            greedy_moves_mean=("greedy_moves", "mean"),
            greedy_moves_std=("greedy_moves", _sample_std),
            fallback_rate=("greedy_fallback_used", "mean"),
            exact_ic_rate=("epsilon_greedy", lambda x: float((x == 0.0).mean())),
            upper_bound_welfare_mean=("upper_bound_welfare", "mean"),
            upper_bound_welfare_std=("upper_bound_welfare", _sample_std),
        )
    )
    projected = benchmark[["model", "dataset", "projected_exhaustive_hours"]]
    summary = greedy.merge(projected, on=["model", "dataset"], validate="one_to_one")
    summary["_model_order"] = summary["model"].map(MODEL_ORDER)
    summary["_dataset_order"] = summary["dataset"].map(DATASET_ORDER)
    return summary.sort_values(["_model_order", "_dataset_order"]).drop(
        columns=["_model_order", "_dataset_order"]
    )


def _fmt(mean: float, std: float, digits: int = 1) -> str:
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def _write_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Dataset} & \textbf{Greedy time (ms)} & \textbf{Cells} & \textbf{Moves} & \textbf{Fallback (\%)} & \textbf{Exact IC (\%)} & \textbf{Projected exhaustive time (h)} \\",
        r"\midrule",
    ]
    for model_index, model in enumerate(("linear_svm", "torch_mlp")):
        rows = summary[summary["model"].eq(model)]
        for row_index, row in enumerate(rows.itertuples(index=False)):
            model_cell = (
                rf"\multirow{{4}}{{*}}{{{MODEL_LABELS[model]}}}"
                if row_index == 0
                else ""
            )
            lines.append(
                f"{model_cell} & {DATASET_LABELS[row.dataset]} & "
                f"{_fmt(row.greedy_time_ms_mean, row.greedy_time_ms_std)} & "
                f"{_fmt(row.greedy_cells_mean, row.greedy_cells_std)} & "
                f"{_fmt(row.greedy_moves_mean, row.greedy_moves_std)} & "
                f"{100.0 * row.fallback_rate:.1f} & "
                f"{100.0 * row.exact_ic_rate:.1f} & "
                f"{row.projected_exhaustive_hours:.1f} \\\\"
            )
        if model_index == 0:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Support-15 Greedy results at $c=2\beta_{\mathrm{crit}}\hat c$ with move budget $T=150$. Greedy statistics are mean $\pm$ sample standard deviation over 12 matched trials per model--dataset pair. Exact IC is the fraction with $\varepsilon_{\mathrm{IC}}=0$. Projected exhaustive time is not a completed exhaustive run: for one representative trial per model--dataset pair, the actual exhaustive solver was run for a fixed timed prefix and its measured partition rate was extrapolated to all $B_{15}=1{,}382{,}958{,}545$ partitions.}",
            r"\label{tab:support15-greedy}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--benchmark-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.jobs < 1 or args.benchmark_seconds <= 0.0:
        raise SystemExit("jobs and benchmark-seconds must be positive.")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = _collect_tasks(list(DEFAULT_RAW), (ALPHA,), 4, output_dir)
    for task in tasks:
        task["artifact_path"] = str(
            output_dir
            / "artifacts"
            / str(task["model"])
            / str(task["dataset"])
            / f"{task['matched_trial']}.npz"
        )

    greedy_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(_evaluate_greedy, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            greedy_rows.append(future.result())
            if index % 24 == 0 or index == len(tasks):
                print(f"Greedy completed {index}/{len(tasks)}", flush=True)
    raw = pd.DataFrame(greedy_rows).sort_values(
        ["model", "dataset", "run", "direction_index"]
    ).reset_index(drop=True)

    representatives = (
        pd.DataFrame(tasks)
        .sort_values(["model", "dataset", "run", "direction_index"])
        .drop_duplicates(["model", "dataset"])
        .to_dict("records")
    )
    for task in representatives:
        task["benchmark_seconds"] = args.benchmark_seconds
    benchmark_rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(representatives))) as executor:
        futures = [executor.submit(_benchmark_exhaustive, task) for task in representatives]
        for future in as_completed(futures):
            benchmark_rows.append(future.result())
    benchmark = pd.DataFrame(benchmark_rows).sort_values(["model", "dataset"])

    if len(raw) != 96 or not raw["epsilon_greedy"].eq(0.0).all():
        raise RuntimeError("Support-15 Greedy results are incomplete or non-IC.")
    if len(benchmark) != 8:
        raise RuntimeError("Support-15 exhaustive timing benchmark is incomplete.")
    summary = _summarize(raw, benchmark)
    raw.to_csv(output_dir / "support15_greedy_raw.csv", index=False)
    benchmark.to_csv(output_dir / "support15_exhaustive_projection.csv", index=False)
    summary.to_csv(output_dir / "support15_greedy_summary.csv", index=False)
    _write_latex(summary, output_dir / "support15_greedy_table.tex")
    manifest = {
        "support_size": SUPPORT_SIZE,
        "alpha": ALPHA,
        "move_budget": MOVE_BUDGET,
        "greedy_trials_per_model_dataset": 12,
        "total_greedy_trials": len(raw),
        "bell_number": BELL_15,
        "exhaustive_projection_method": (
            "measured partitions per second from one timed-prefix run per model-dataset, "
            "extrapolated to Bell(15)"
        ),
        "exhaustive_benchmark_seconds": args.benchmark_seconds,
        "jobs": args.jobs,
        "artifacts": list(raw["artifact_path"]),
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
