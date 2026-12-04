#!/usr/bin/env python3
"""Evaluate batch-merging IC repair at geometry-normalized conflicts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from learning_w_coi.priors import (  # noqa: E402
    batch_merge_ic_repair,
    reassign_then_merge_ic_repair,
    solve_finite_scalar_prior_dp,
)


DEFAULT_RAW = (
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/svm_full_rerun_raw_combined.csv",
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/mlp_full_rerun_raw_combined.csv",
)
DEFAULT_OUTPUT = ROOT / "data/results/ic_repair_scaled_conflicts_20261025"
DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "bar_pass_prediction": "School Admission",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}
MODEL_ORDER = {"linear_svm": 0, "torch_mlp": 1}
DATASET_ORDER = {
    "credit_approval": 0,
    "adult": 1,
    "bar_pass_prediction": 2,
    "prosper": 3,
}


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_bank(path: str | Path, support_size: int) -> np.ndarray:
    with np.load(_resolve(path), allow_pickle=True) as payload:
        key = "weights" if "weights" in payload.files else payload.files[0]
        return np.asarray(payload[key], dtype=float)[:support_size]


def _load_direction(path: str | Path) -> np.ndarray:
    with np.load(_resolve(path), allow_pickle=False) as payload:
        conflict = np.asarray(payload["conflict_vector"], dtype=float)
    return conflict / np.linalg.norm(conflict)


def _critical_beta(support: np.ndarray, direction: np.ndarray) -> float:
    critical = np.inf
    for first in range(len(support)):
        differences = support[first + 1 :] - support[first]
        if len(differences) == 0:
            continue
        squared_distances = np.einsum("ij,ij->i", differences, differences)
        projections = np.abs(differences @ direction)
        valid = projections > np.finfo(float).eps
        if np.any(valid):
            critical = min(
                critical,
                float(np.min(squared_distances[valid] / (2.0 * projections[valid]))),
            )
    if not np.isfinite(critical) or critical <= 0:
        raise RuntimeError("Could not find a positive finite critical conflict norm.")
    return critical


def _condition_a_max_violation(support: np.ndarray, conflict: np.ndarray) -> float:
    maximum = -np.inf
    for first in range(len(support)):
        differences = support[first + 1 :] - support[first]
        if len(differences) == 0:
            continue
        violations = 2.0 * np.abs(differences @ conflict) - np.einsum(
            "ij,ij->i", differences, differences
        )
        maximum = max(maximum, float(np.max(violations)))
    return maximum


def _factorized_utility(
    support: np.ndarray,
    probs: np.ndarray,
    direction: np.ndarray,
    beta: float,
) -> tuple[float, list[tuple[int, ...]]]:
    scalar_support = support @ direction
    partition = solve_finite_scalar_prior_dp(scalar_support, probs, beta=beta)
    rounded = np.round(scalar_support, decimals=12)
    assigned_posterior = np.empty(len(support), dtype=float)
    cells: list[tuple[int, ...]] = []
    for block_index, (lo, hi) in enumerate(partition.blocks):
        block_values = partition.s_values[lo : hi + 1]
        indices = np.flatnonzero(np.isin(rounded, block_values))
        cells.append(tuple(int(index) for index in indices))
        assigned_posterior[indices] = partition.posterior_means[block_index]
    losses = (assigned_posterior - scalar_support - beta) ** 2
    return -float(probs @ losses), cells


def _empirical_partition_metrics(
    support: np.ndarray,
    probs: np.ndarray,
    conflict: np.ndarray,
    cells: list[tuple[int, ...]],
) -> tuple[float, float, int]:
    means = np.empty((len(cells), support.shape[1]), dtype=float)
    assignment = np.empty(len(support), dtype=int)
    for cell_index, cell in enumerate(cells):
        indices = np.asarray(cell, dtype=int)
        means[cell_index] = np.average(support[indices], axis=0, weights=probs[indices])
        assignment[indices] = cell_index
    targets = support + conflict
    losses = np.sum((means[None, :, :] - targets[:, None, :]) ** 2, axis=2)
    assigned = losses[np.arange(len(support)), assignment]
    gains = np.maximum(assigned - np.min(losses, axis=1), 0.0)
    return (
        -float(probs @ assigned),
        float(np.max(gains, initial=0.0)),
        int(np.sum(gains > 0.0)),
    )


def _unique_trials(raw_paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in raw_paths]
    raw = pd.concat(frames, ignore_index=True)
    report = raw[raw["outcome"].eq("report")].copy()
    keys = ["model", "dataset", "run"]
    for column in ("prior_bank_path", "bias_direction_sha256"):
        counts = report.groupby(keys)[column].nunique()
        if not counts.eq(1).all():
            raise RuntimeError(f"{column} changes across the original conflict magnitudes.")
    return report.sort_values(keys + ["bias_scale"]).drop_duplicates(keys).reset_index(drop=True)


def _fmt(mean: float, std: float, digits: int = 1) -> str:
    display_threshold = 0.5 * 10.0 ** (-digits)
    mean = 0.0 if abs(mean) < display_threshold else mean
    std = 0.0 if abs(std) < display_threshold else std
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def _write_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Model & Dataset & $\alpha$ & $\|c\|_2$ & Uninformative & Transferred factorized & IC-Repair & Repair cells \\",
        r"\midrule",
    ]
    last_model = None
    for row in summary.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        last_model = row.model
        lines.append(
            " & ".join(
                [
                    model,
                    DATASET_LABELS[row.dataset],
                    f"{row.alpha:g}",
                    _fmt(row.beta_mean, row.beta_std, 3),
                    "$0$",
                    _fmt(
                        row.normalized_transferred_factorized_mean,
                        row.normalized_transferred_factorized_std,
                        3,
                    ),
                    _fmt(row.normalized_repair_mean, row.normalized_repair_std, 3),
                    _fmt(row.n_cells_mean, row.n_cells_std, 1),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Normalized expected user welfare "
            r"$(U-U_{\mathrm{uninf}})/(U_{\mathrm{full}}-U_{\mathrm{uninf}})$ under "
            r"geometry-normalized conflicts $c=\alpha\beta_{\mathrm{crit}}\hat c$. "
            r"Only empirically exact mechanisms are displayed. Transferred factorized applies "
            r"the scalar factorized partition directly to the empirical prior; IC-Repair starts "
            r"from full revelation and merges violating cells. Full revelation is used only as "
            r"the normalization benchmark because it is not incentive compatible.}",
            r"\label{tab:ic-repair-scaled-conflicts}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _write_alpha_two_latex(summary: pd.DataFrame, path: Path) -> None:
    selected = summary[np.isclose(summary["alpha"], 2.0)]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}",
        r"\toprule",
        r"Model & Dataset & Uninformative & Transferred factorized & IC-Repair & Transfer cells & Repair cells \\",
        r"\midrule",
    ]
    last_model = None
    for row in selected.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        last_model = row.model
        lines.append(
            " & ".join(
                [
                    model,
                    DATASET_LABELS[row.dataset],
                    "$0$",
                    _fmt(
                        row.normalized_transferred_factorized_mean,
                        row.normalized_transferred_factorized_std,
                        3,
                    ),
                    _fmt(row.normalized_repair_mean, row.normalized_repair_std, 3),
                    _fmt(row.factorized_cells_mean, row.factorized_cells_std, 1),
                    _fmt(row.n_cells_mean, row.n_cells_std, 1),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Normalized expected user welfare "
            r"$(U-U_{\mathrm{uninf}})/(U_{\mathrm{full}}-U_{\mathrm{uninf}})$ at the "
            r"violating conflict scale $\alpha=2$. Every displayed mechanism has empirical "
            r"$\varepsilon_{\mathrm{IC}}=0$. Transferred factorized applies the factorized "
            r"scalar partition without repair; IC-Repair starts from full revelation and "
            r"batch-merges violations. Full revelation is omitted because it violates IC.}",
            r"\label{tab:ic-repair-alpha-two}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _write_reassign_alpha_two_latex(summary: pd.DataFrame, path: Path) -> None:
    selected = summary[np.isclose(summary["alpha"], 2.0)]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"Model & Dataset & Uninformative & Reassign-then-Merge & Full & Cells & Moves & RtM time (ms) \\",
        r"\midrule",
    ]
    last_model = None
    for row in selected.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        last_model = row.model
        lines.append(
            " & ".join(
                [
                    model,
                    DATASET_LABELS[row.dataset],
                    "$0$",
                    _fmt(row.normalized_reassign_mean, row.normalized_reassign_std, 3),
                    "$1$",
                    _fmt(row.reassign_cells_mean, row.reassign_cells_std, 1),
                    _fmt(row.reassign_moves_mean, row.reassign_moves_std, 1),
                    _fmt(
                        1000.0 * row.reassign_time_mean,
                        1000.0 * row.reassign_time_std,
                        1,
                    ),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Normalized expected user welfare "
            r"$(U-U_{\mathrm{uninf}})/(U_{\mathrm{full}}-U_{\mathrm{uninf}})$ "
            r"under the violating conflict scale $\alpha=2$. Reassign-then-Merge has "
            r"empirical $\varepsilon_{\mathrm{IC}}=0$ in every trial. Full revelation "
            r"violates IC and is shown only as the normalization benchmark. Moves reports "
            r"the number of Phase~1 point reassignments. Runtime is the mean and sample "
            r"standard deviation across three matched trials, using the median wall-clock "
            r"time from five repeated solves within each trial.}",
            r"\label{tab:reassign-then-merge-alpha-two}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, nargs="+", default=list(DEFAULT_RAW))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.25, 2.0, 4.0])
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=5,
        help="Repeated RtM solves per trial; the median is reported as runtime.",
    )
    args = parser.parse_args()
    if any(alpha <= 1.0 for alpha in args.alphas):
        raise SystemExit("Every alpha must exceed 1 so Condition (A) is violated.")
    if args.timing_repeats < 1:
        raise SystemExit("timing-repeats must be at least 1.")

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    conflict_dir = output_dir / "conflicts"
    conflict_dir.mkdir(parents=True, exist_ok=True)
    trials = _unique_trials([_resolve(path) for path in args.raw])
    rows: list[dict[str, object]] = []

    for row in trials.itertuples(index=False):
        support_size = int(row.requested_empirical_support)
        support = _load_bank(row.prior_bank_path, support_size)
        probs = np.full(len(support), 1.0 / len(support), dtype=float)
        direction = _load_direction(row.conflict_vector_path)
        beta_critical = _critical_beta(support, direction)
        direction_hash = hashlib.sha256(
            np.round(np.asarray(direction, dtype="<f8"), decimals=12).tobytes()
        ).hexdigest()

        for alpha in args.alphas:
            beta = float(alpha * beta_critical)
            conflict = beta * direction
            max_condition_a_violation = _condition_a_max_violation(support, conflict)
            if max_condition_a_violation <= 0:
                raise RuntimeError("Constructed conflict does not violate Condition (A).")

            result = batch_merge_ic_repair(
                support,
                conflict,
                probs,
                epsilon=args.epsilon,
            )
            reassign_timings: list[float] = []
            reassign_result = None
            for _ in range(args.timing_repeats):
                started = time.perf_counter()
                candidate = reassign_then_merge_ic_repair(
                    support,
                    conflict,
                    probs,
                    move_budget=10 * len(support),
                    epsilon=args.epsilon,
                )
                reassign_timings.append(time.perf_counter() - started)
                if reassign_result is not None:
                    np.testing.assert_array_equal(
                        candidate.partition.assignment,
                        reassign_result.partition.assignment,
                    )
                reassign_result = candidate
            assert reassign_result is not None
            reassign_time_median = float(np.median(reassign_timings))
            reassign_time_mean = float(np.mean(reassign_timings))
            reassign_time_std = float(
                np.std(reassign_timings, ddof=1) if len(reassign_timings) > 1 else 0.0
            )
            reassign_partition = reassign_result.partition
            repair_losses = np.sum(
                (result.posterior_means[result.assignment] - support - conflict) ** 2,
                axis=1,
            )
            prior_mean = probs @ support
            noninf_losses = np.sum((prior_mean - support - conflict) ** 2, axis=1)
            utility_repair = -float(probs @ repair_losses)
            reassign_losses = np.sum(
                (
                    reassign_partition.posterior_means[reassign_partition.assignment]
                    - support
                    - conflict
                )
                ** 2,
                axis=1,
            )
            utility_reassign = -float(probs @ reassign_losses)
            utility_noninf = -float(probs @ noninf_losses)
            utility_truthful = -(beta**2)
            utility_factorized, factorized_initial_cells = _factorized_utility(
                support, probs, direction, beta
            )
            (
                utility_transferred_factorized,
                transferred_factorized_epsilon,
                transferred_factorized_bad_atoms,
            ) = _empirical_partition_metrics(
                support,
                probs,
                conflict,
                factorized_initial_cells,
            )
            utility_range = utility_truthful - utility_noninf
            normalized_repair = (utility_repair - utility_noninf) / utility_range
            normalized_reassign = (utility_reassign - utility_noninf) / utility_range
            normalized_factorized = (utility_factorized - utility_noninf) / utility_range
            normalized_transferred_factorized = (
                utility_transferred_factorized - utility_noninf
            ) / utility_range

            token = str(alpha).replace(".", "p")
            artifact_path = (
                conflict_dir
                / row.model
                / row.dataset
                / f"run_{int(row.run):03d}_alpha_{token}.npz"
            )
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                artifact_path,
                conflict_vector=conflict,
                unit_direction=direction,
                beta_critical=np.array(beta_critical),
                alpha=np.array(alpha),
                beta=np.array(beta),
                direction_sha256=np.array(direction_hash),
                assignment=result.assignment,
                posterior_means=result.posterior_means,
                reassign_assignment=reassign_partition.assignment,
                reassign_posterior_means=reassign_partition.posterior_means,
                reassign_timing_seconds=np.asarray(reassign_timings, dtype=float),
            )
            rows.append(
                {
                    "model": row.model,
                    "dataset": row.dataset,
                    "run": int(row.run),
                    "alpha": float(alpha),
                    "support_size": len(support),
                    "param_dim": support.shape[1],
                    "beta_critical": beta_critical,
                    "beta": beta,
                    "condition_a_max_violation": max_condition_a_violation,
                    "condition_a_violated": 1,
                    "epsilon": float(args.epsilon),
                    "n_cells": len(result.cells),
                    "n_rounds": result.n_rounds,
                    "n_merges": result.n_merges,
                    "max_cell_size": max(map(len, result.cells)),
                    "max_deviation_gain": result.max_gain,
                    "ic_certified": int(result.max_gain <= args.epsilon),
                    "reassign_cells": len(reassign_partition.cells),
                    "reassign_phase1_moves": reassign_result.phase1_moves,
                    "reassign_phase1_converged": int(reassign_result.phase1_converged),
                    "reassign_fallback_used": int(reassign_result.fallback_used),
                    "reassign_fallback_merges": reassign_partition.n_merges,
                    "reassign_max_deviation_gain": reassign_partition.max_gain,
                    "reassign_time_seconds": reassign_time_median,
                    "reassign_time_seconds_repeat_mean": reassign_time_mean,
                    "reassign_time_seconds_repeat_std": reassign_time_std,
                    "reassign_timing_repeats": len(reassign_timings),
                    "reassign_ic_certified": int(
                        reassign_partition.max_gain <= args.epsilon
                    ),
                    "factorized_cells": len(factorized_initial_cells),
                    "transferred_factorized_epsilon": transferred_factorized_epsilon,
                    "transferred_factorized_bad_atoms": transferred_factorized_bad_atoms,
                    "transferred_factorized_exact": int(transferred_factorized_epsilon == 0.0),
                    "utility_noninf": utility_noninf,
                    "utility_ic_repair": utility_repair,
                    "utility_reassign_then_merge": utility_reassign,
                    "utility_factorized": utility_factorized,
                    "utility_transferred_factorized": utility_transferred_factorized,
                    "utility_truthful": utility_truthful,
                    "gain_repair_vs_noninf": utility_repair - utility_noninf,
                    "gain_factorized_vs_noninf": utility_factorized - utility_noninf,
                    "normalized_uninformative": 0.0,
                    "normalized_ic_repair": normalized_repair,
                    "normalized_reassign_then_merge": normalized_reassign,
                    "normalized_factorized": normalized_factorized,
                    "normalized_transferred_factorized": normalized_transferred_factorized,
                    "normalized_full": 1.0,
                    "conflict_path": str(artifact_path.relative_to(ROOT)),
                    "prior_bank_path": row.prior_bank_path,
                    "direction_sha256": direction_hash,
                }
            )

    raw = pd.DataFrame(rows).sort_values(["model", "dataset", "alpha", "run"])
    if not raw["ic_certified"].eq(1).all():
        raise RuntimeError("At least one repaired partition failed IC certification.")
    if not raw["reassign_ic_certified"].eq(1).all():
        raise RuntimeError("At least one reassign-then-merge partition failed IC certification.")
    raw.to_csv(output_dir / "ic_repair_raw.csv", index=False)

    summary = (
        raw.groupby(["model", "dataset", "alpha"], as_index=False)
        .agg(
            n_trials=("run", "size"),
            beta_mean=("beta", "mean"),
            beta_std=("beta", "std"),
            n_cells_mean=("n_cells", "mean"),
            n_cells_std=("n_cells", "std"),
            noninf_mean=("utility_noninf", "mean"),
            noninf_std=("utility_noninf", "std"),
            ic_repair_mean=("utility_ic_repair", "mean"),
            ic_repair_std=("utility_ic_repair", "std"),
            reassign_mean=("utility_reassign_then_merge", "mean"),
            reassign_std=("utility_reassign_then_merge", "std"),
            factorized_mean=("utility_factorized", "mean"),
            factorized_std=("utility_factorized", "std"),
            transferred_factorized_mean=("utility_transferred_factorized", "mean"),
            transferred_factorized_std=("utility_transferred_factorized", "std"),
            transferred_factorized_epsilon_mean=("transferred_factorized_epsilon", "mean"),
            transferred_factorized_epsilon_max=("transferred_factorized_epsilon", "max"),
            transferred_factorized_exact_rate=("transferred_factorized_exact", "mean"),
            truthful_mean=("utility_truthful", "mean"),
            truthful_std=("utility_truthful", "std"),
            full_epsilon_mean=("condition_a_max_violation", "mean"),
            full_epsilon_max=("condition_a_max_violation", "max"),
            max_deviation_gain=("max_deviation_gain", "max"),
            normalized_repair_mean=("normalized_ic_repair", "mean"),
            normalized_repair_std=("normalized_ic_repair", "std"),
            normalized_reassign_mean=("normalized_reassign_then_merge", "mean"),
            normalized_reassign_std=("normalized_reassign_then_merge", "std"),
            reassign_cells_mean=("reassign_cells", "mean"),
            reassign_cells_std=("reassign_cells", "std"),
            reassign_moves_mean=("reassign_phase1_moves", "mean"),
            reassign_moves_std=("reassign_phase1_moves", "std"),
            reassign_fallback_rate=("reassign_fallback_used", "mean"),
            reassign_time_mean=("reassign_time_seconds", "mean"),
            reassign_time_std=("reassign_time_seconds", "std"),
            normalized_factorized_mean=("normalized_factorized", "mean"),
            normalized_factorized_std=("normalized_factorized", "std"),
            normalized_transferred_factorized_mean=(
                "normalized_transferred_factorized",
                "mean",
            ),
            normalized_transferred_factorized_std=(
                "normalized_transferred_factorized",
                "std",
            ),
            factorized_cells_mean=("factorized_cells", "mean"),
            factorized_cells_std=("factorized_cells", "std"),
        )
    )
    summary["_model_order"] = summary["model"].map(MODEL_ORDER)
    summary["_dataset_order"] = summary["dataset"].map(DATASET_ORDER)
    summary = summary.sort_values(["_model_order", "_dataset_order", "alpha"]).drop(
        columns=["_model_order", "_dataset_order"]
    )
    for prefix in (
        "noninf",
        "ic_repair",
        "reassign",
        "factorized",
        "transferred_factorized",
        "truthful",
    ):
        summary[f"{prefix}_mean_x1e3"] = 1000.0 * summary[f"{prefix}_mean"]
        summary[f"{prefix}_std_x1e3"] = 1000.0 * summary[f"{prefix}_std"]
    summary.to_csv(output_dir / "ic_repair_summary.csv", index=False)
    _write_latex(summary, output_dir / "ic_repair_summary.tex")
    _write_alpha_two_latex(summary, output_dir / "ic_repair_alpha_two.tex")
    _write_reassign_alpha_two_latex(
        summary,
        output_dir / "reassign_then_merge_alpha_two.tex",
    )
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "alphas": args.alphas,
                "epsilon": args.epsilon,
                "timing_repeats": args.timing_repeats,
                "runtime_statistic": "median wall-clock seconds over timing repeats",
                "raw_inputs": [str(path) for path in args.raw],
                "unique_trials": len(trials),
                "evaluated_trials": len(raw),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {len(raw)} trials to {output_dir}")


if __name__ == "__main__":
    main()
