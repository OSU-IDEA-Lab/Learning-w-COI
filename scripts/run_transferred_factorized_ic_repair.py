#!/usr/bin/env python3
"""Repair transferred factorized partitions under the original saved conflicts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from learning_w_coi.priors import batch_merge_ic_repair  # noqa: E402
from run_ic_repair_conflict_sweep import (  # noqa: E402
    DATASET_LABELS,
    DATASET_ORDER,
    MODEL_LABELS,
    MODEL_ORDER,
    _empirical_partition_metrics,
    _factorized_utility,
    _fmt,
    _load_bank,
    _resolve,
)


DEFAULT_RAW = (
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/svm_full_rerun_raw_combined.csv",
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/mlp_full_rerun_raw_combined.csv",
)
DEFAULT_OUTPUT = ROOT / "data/results/transferred_factorized_ic_repair_20261025"


def _load_conflict(path: str | Path) -> np.ndarray:
    with np.load(_resolve(path), allow_pickle=False) as payload:
        return np.asarray(payload["conflict_vector"], dtype=float)


def _sample_std(series: pd.Series) -> float:
    return float(series.std(ddof=1)) if len(series) > 1 else float("nan")


def _write_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}",
        r"\toprule",
        r"Model & Dataset & Violating trials & Transferred & Factorized+Repair & Initial cells & Repaired cells \\",
        r"\midrule",
    ]
    last_model = None
    for row in summary.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        last_model = row.model
        if row.n_violating == 0:
            transferred = repaired = initial_cells = repaired_cells = "---"
        else:
            transferred = _fmt(
                row.violating_transfer_welfare_mean,
                row.violating_transfer_welfare_std,
                3,
            )
            repaired = _fmt(
                row.violating_repaired_welfare_mean,
                row.violating_repaired_welfare_std,
                3,
            )
            initial_cells = _fmt(
                row.violating_initial_cells_mean,
                row.violating_initial_cells_std,
                1,
            )
            repaired_cells = _fmt(
                row.violating_repaired_cells_mean,
                row.violating_repaired_cells_std,
                1,
            )
        lines.append(
            " & ".join(
                [
                    model,
                    DATASET_LABELS[row.dataset],
                    f"${int(row.n_violating)}/{int(row.n_trials)}$",
                    transferred,
                    repaired,
                    initial_cells,
                    repaired_cells,
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{IC repair of transferred factorized partitions under the original "
            r"saved conflicts. Welfare is normalized as "
            r"$(U-U_{\mathrm{uninf}})/(U_{\mathrm{full}}-U_{\mathrm{uninf}})$. "
            r"The welfare and cell columns are restricted to trials whose transferred "
            r"partition initially had $\varepsilon_{\mathrm{IC}}>0$. After batch merging, "
            r"all repaired trials satisfy empirical $\varepsilon_{\mathrm{IC}}=0$.}",
            r"\label{tab:transferred-factorized-ic-repair}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def _write_utility_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}",
        r"\toprule",
        r"Model & Dataset & Violating trials & Uninformative & Transferred & Factorized+Repair & Full \\",
        r"\midrule",
    ]
    last_model = None
    for row in summary.itertuples(index=False):
        model = MODEL_LABELS[row.model] if row.model != last_model else ""
        last_model = row.model
        if row.n_violating == 0:
            noninf = transferred = repaired = full = "---"
        else:
            noninf = _fmt(
                row.violating_noninf_mean_x1e3 / 1000.0,
                row.violating_noninf_std_x1e3 / 1000.0,
                3,
            )
            transferred = _fmt(
                row.violating_transfer_mean_x1e3 / 1000.0,
                row.violating_transfer_std_x1e3 / 1000.0,
                3,
            )
            repaired = _fmt(
                row.violating_repaired_mean_x1e3 / 1000.0,
                row.violating_repaired_std_x1e3 / 1000.0,
                3,
            )
            full = _fmt(
                row.violating_full_mean_x1e3 / 1000.0,
                row.violating_full_std_x1e3 / 1000.0,
                3,
            )
        lines.append(
            " & ".join(
                [
                    model,
                    DATASET_LABELS[row.dataset],
                    f"${int(row.n_violating)}/{int(row.n_trials)}$",
                    noninf,
                    transferred,
                    repaired,
                    full,
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Expected user utility under the original saved "
            r"conflicts, restricted to trials in which the transferred factorized partition "
            r"initially has $\varepsilon_{\mathrm{IC}}>0$. Factorized+Repair batch-merges "
            r"violating cells and has empirical $\varepsilon_{\mathrm{IC}}=0$ in every "
            r"reported trial. ``---'' indicates that no transferred trial violates IC.}",
            r"\label{tab:transferred-factorized-ic-repair-utilities}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, nargs="+", default=list(DEFAULT_RAW))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_csv(_resolve(path)) for path in args.raw]
    report = pd.concat(frames, ignore_index=True)
    report = report[report["outcome"].eq("report")].copy()
    key = ["model", "dataset", "bias_scale", "run"]
    if report.duplicated(key).any():
        raise RuntimeError("Duplicate saved trials found.")

    rows: list[dict[str, object]] = []
    for row in report.itertuples(index=False):
        support = _load_bank(row.prior_bank_path, int(row.requested_empirical_support))
        probs = np.full(len(support), 1.0 / len(support), dtype=float)
        conflict = _load_conflict(row.conflict_vector_path)
        beta = float(np.linalg.norm(conflict))
        direction = conflict / beta
        _, initial_cells = _factorized_utility(support, probs, direction, beta)
        transfer_utility, transfer_epsilon, transfer_bad_atoms = _empirical_partition_metrics(
            support,
            probs,
            conflict,
            initial_cells,
        )
        repaired = batch_merge_ic_repair(
            support,
            conflict,
            probs,
            epsilon=0.0,
            initial_cells=initial_cells,
        )
        repaired_losses = np.sum(
            (repaired.posterior_means[repaired.assignment] - support - conflict) ** 2,
            axis=1,
        )
        repaired_utility = -float(probs @ repaired_losses)
        prior_mean = probs @ support
        noninf_utility = -float(
            probs @ np.sum((prior_mean - support - conflict) ** 2, axis=1)
        )
        full_utility = -(beta**2)
        utility_range = full_utility - noninf_utility
        rows.append(
            {
                "model": row.model,
                "dataset": row.dataset,
                "bias_scale": float(row.bias_scale),
                "run": int(row.run),
                "beta": beta,
                "initial_cells": len(initial_cells),
                "transfer_epsilon": transfer_epsilon,
                "transfer_bad_atoms": transfer_bad_atoms,
                "transfer_exact": int(transfer_epsilon == 0.0),
                "transfer_utility": transfer_utility,
                "transfer_normalized_welfare": (
                    transfer_utility - noninf_utility
                ) / utility_range,
                "repaired_cells": len(repaired.cells),
                "repair_rounds": repaired.n_rounds,
                "repair_merges": repaired.n_merges,
                "repair_epsilon": repaired.max_gain,
                "repair_exact": int(repaired.max_gain == 0.0),
                "repaired_utility": repaired_utility,
                "repaired_normalized_welfare": (
                    repaired_utility - noninf_utility
                ) / utility_range,
                "noninf_utility": noninf_utility,
                "full_utility": full_utility,
                "prior_bank_path": row.prior_bank_path,
                "conflict_vector_path": row.conflict_vector_path,
            }
        )

    raw = pd.DataFrame(rows)
    if not raw["repair_exact"].eq(1).all():
        raise RuntimeError("At least one repaired partition is not exactly IC.")
    raw.to_csv(output_dir / "transferred_factorized_ic_repair_raw.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for (model, dataset), group in raw.groupby(["model", "dataset"]):
        violating = group[group["transfer_exact"].eq(0)]
        summary_rows.append(
            {
                "model": model,
                "dataset": dataset,
                "n_trials": len(group),
                "n_violating": len(violating),
                "exact_rate_before": float(group["transfer_exact"].mean()),
                "transfer_epsilon_mean": float(group["transfer_epsilon"].mean()),
                "transfer_epsilon_max": float(group["transfer_epsilon"].max()),
                "violating_transfer_welfare_mean": float(
                    violating["transfer_normalized_welfare"].mean()
                ),
                "violating_transfer_welfare_std": _sample_std(
                    violating["transfer_normalized_welfare"]
                ),
                "violating_repaired_welfare_mean": float(
                    violating["repaired_normalized_welfare"].mean()
                ),
                "violating_repaired_welfare_std": _sample_std(
                    violating["repaired_normalized_welfare"]
                ),
                "violating_initial_cells_mean": float(violating["initial_cells"].mean()),
                "violating_initial_cells_std": _sample_std(violating["initial_cells"]),
                "violating_repaired_cells_mean": float(violating["repaired_cells"].mean()),
                "violating_repaired_cells_std": _sample_std(violating["repaired_cells"]),
                "violating_noninf_mean_x1e3": 1000.0 * float(
                    violating["noninf_utility"].mean()
                ),
                "violating_noninf_std_x1e3": 1000.0
                * _sample_std(violating["noninf_utility"]),
                "violating_transfer_mean_x1e3": 1000.0 * float(
                    violating["transfer_utility"].mean()
                ),
                "violating_transfer_std_x1e3": 1000.0
                * _sample_std(violating["transfer_utility"]),
                "violating_repaired_mean_x1e3": 1000.0 * float(
                    violating["repaired_utility"].mean()
                ),
                "violating_repaired_std_x1e3": 1000.0
                * _sample_std(violating["repaired_utility"]),
                "violating_full_mean_x1e3": 1000.0 * float(
                    violating["full_utility"].mean()
                ),
                "violating_full_std_x1e3": 1000.0
                * _sample_std(violating["full_utility"]),
                "exact_rate_after": float(group["repair_exact"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["_model_order"] = summary["model"].map(MODEL_ORDER)
    summary["_dataset_order"] = summary["dataset"].map(DATASET_ORDER)
    summary = summary.sort_values(["_model_order", "_dataset_order"]).drop(
        columns=["_model_order", "_dataset_order"]
    )
    summary.to_csv(output_dir / "transferred_factorized_ic_repair_summary.csv", index=False)
    _write_latex(summary, output_dir / "transferred_factorized_ic_repair.tex")
    _write_utility_latex(
        summary,
        output_dir / "transferred_factorized_ic_repair_utilities.tex",
    )
    print(f"Wrote {len(raw)} repaired trials to {output_dir}")


if __name__ == "__main__":
    main()
