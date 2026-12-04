#!/usr/bin/env python3
"""Create the paper-style support-10 optimal-versus-greedy table without rerunning."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "data/results/support10_optimal_greedy_20261026"
DEFAULT_SOURCE = (
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/svm_full_rerun_raw_combined.csv",
    ROOT / "data/results/seeded_full_reruns_20261025/analysis/mlp_full_rerun_raw_combined.csv",
)
DATASET_ORDER = ("credit_approval", "adult", "bar_pass_prediction", "prosper")
DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "bar_pass_prediction": "School Admission",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}
SVM_INTERCEPTS = {
    "credit_approval": 1,
    "adult": 1,
    "bar_pass_prediction": 1,
    "prosper": 11,
}


def _std(series: pd.Series) -> float:
    return float(series.std(ddof=1))


def _range_text(lower: int, upper: int) -> str:
    return str(lower) if lower == upper else f"{lower}--{upper}"


def _fmt(mean: float, std: float, digits: int) -> str:
    return f"${mean:.{digits}f} \\pm {std:.{digits}f}$"


def _write_latex(summary: pd.DataFrame, path: Path) -> None:
    indexed = summary.set_index(["model", "dataset"])
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Dataset} & \textbf{Parameters} & \textbf{Accuracy (\%)} &",
        r"\textbf{Greedy Time (s)} & \textbf{Optimal Time (s)} & \textbf{Uninformative} &",
        r"\textbf{Reassign-then-Merge} & \textbf{Optimal} \\",
        r"\midrule",
    ]
    for model_index, model in enumerate(("linear_svm", "torch_mlp")):
        for dataset_index, dataset in enumerate(DATASET_ORDER):
            row = indexed.loc[(model, dataset)]
            model_cell = (
                rf"\multirow{{4}}{{*}}{{{MODEL_LABELS[model]}}}"
                if dataset_index == 0
                else ""
            )
            lines.append(
                f"{model_cell} & {DATASET_LABELS[dataset]} & {row['parameters']} & "
                f"{_fmt(row['accuracy_mean_pct'], row['accuracy_std_pct'], 1)} & "
                f"{_fmt(row['greedy_time_mean'], row['greedy_time_std'], 4)} & "
                f"{_fmt(row['optimal_time_mean'], row['optimal_time_std'], 3)} & "
                rf"$0$ & $\bm{{{row['greedy_welfare_mean']:.3f} \pm {row['greedy_welfare_std']:.3f}}}$ & $1$ \\"
            )
        if model_index == 0:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{Matched support-10 comparison under the geometry-normalized "
            r"violating conflict $c=2\beta_{\mathrm{crit}}\hat c$. Welfare is normalized "
            r"using the one-cell uninformative mechanism as 0 and the user-optimal exactly "
            r"IC mechanism as 1. Reassign-then-Merge and Optimal have empirical "
            r"$\varepsilon_{\mathrm{IC}}=0$ in every trial. Optimal enumerates all "
            r"$B_{10}=115{,}975$ deterministic partitions. Times exclude model training "
            r"and prior-bank construction. Values are means and sample standard deviations "
            r"over three matched trials.}",
            r"\label{tab:support10-complete-results}",
            r"\end{table*}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--source-raw", type=Path, nargs="+", default=list(DEFAULT_SOURCE))
    args = parser.parse_args()
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    raw = pd.read_csv(results_dir / "support10_optimal_greedy_raw.csv")

    source_frames = []
    for source_path in args.source_raw:
        source_path = source_path if source_path.is_absolute() else ROOT / source_path
        frame = pd.read_csv(source_path)
        frame = frame[frame["outcome"].eq("report")]
        frame = frame.sort_values(["model", "dataset", "run", "bias_scale"]).drop_duplicates(
            ["model", "dataset", "run"]
        )
        source_frames.append(frame[["model", "dataset", "run", "accuracy_true"]])
    source = pd.concat(source_frames, ignore_index=True)
    matched = raw.merge(source, on=["model", "dataset", "run"], validate="one_to_one")

    rows: list[dict[str, object]] = []
    for (model, dataset), group in matched.groupby(["model", "dataset"]):
        parameter_values = group["param_dim"].astype(int)
        if model == "linear_svm":
            parameter_values = parameter_values + SVM_INTERCEPTS[dataset]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "parameters": _range_text(
                    int(parameter_values.min()), int(parameter_values.max())
                ),
                "accuracy_mean_pct": 100.0 * float(group["accuracy_true"].mean()),
                "accuracy_std_pct": 100.0 * _std(group["accuracy_true"]),
                "greedy_time_mean": float(group["greedy_solve_time"].mean()),
                "greedy_time_std": _std(group["greedy_solve_time"]),
                "optimal_time_mean": float(group["solve_time"].mean()),
                "optimal_time_std": _std(group["solve_time"]),
                "greedy_welfare_mean": float(group["normalized_greedy"].mean()),
                "greedy_welfare_std": _std(group["normalized_greedy"]),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(results_dir / "support10_complete_results_summary.csv", index=False)
    _write_latex(summary, results_dir / "support10_complete_results.tex")
    print(f"Wrote paper-style table to {results_dir / 'support10_complete_results.tex'}")


if __name__ == "__main__":
    main()
