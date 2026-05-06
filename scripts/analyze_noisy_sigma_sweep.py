#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "data" / "noise_results" / "noise"
OUT_DIR = RESULT_ROOT / "analysis_sigma_sweep"
PLOT_DIR = OUT_DIR / "paper_plots"

DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "prosper": "Prosper Loan",
    "bar_pass_prediction": "School Admission",
}
MODEL_LABELS = {
    "linear_svm": "Linear SVM",
    "torch_mlp": "MLP",
    "sklearn_mlp": "MLP",
}
OUTCOME_LABELS = {
    "babbling": "Non-Strategic Report",
    "noisy_report": "Optimal Strategic Report",
    "full_revelation": "Full Revelation Oracle",
}
OUTCOME_COLORS = {
    "babbling": "#8b1e1e",
    "noisy_report": "#0b6b3a",
    "full_revelation": "#555555",
}
OUTCOME_MARKERS = {
    "babbling": "s",
    "noisy_report": "o",
    "full_revelation": "^",
}
NOISE_TICKS = [0.005, 0.02, 0.05, 0.10]


def load_sigma_sweep() -> pd.DataFrame:
    paths = sorted(RESULT_ROOT.glob("noisy_sigma_sweep_budget_*/*/*/noise_raw.csv"))
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = str(path.relative_to(ROOT))
        frames.append(frame)
    if not frames:
        raise SystemExit(f"No noisy sigma-sweep files found under {RESULT_ROOT}")
    return pd.concat(frames, ignore_index=True)


def summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = ["dataset", "model", "noise_sigma", "outcome"]
    summary = (
        raw.groupby(keys, dropna=False)
        .agg(
            runs=("run", "nunique"),
            utility_mean=("utility", "mean"),
            utility_std=("utility", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            time_solver_mean=("time_solver", "mean"),
            time_solver_std=("time_solver", "std"),
            paper_time_mean=("paper_time", "mean"),
            paper_time_std=("paper_time", "std"),
            solver_success_rate=("solver_success", "mean"),
            solver_timed_out_rate=("solver_timed_out", "mean"),
            verified_candidates_mean=("verified_candidates", "mean"),
            best_response_violation_mean=("best_response_violation", "mean"),
            foc_residual_max_mean=("foc_residual_max", "mean"),
        )
        .reset_index()
    )

    pivot = summary.pivot_table(
        index=["dataset", "model", "noise_sigma"],
        columns="outcome",
        values="utility_mean",
        aggfunc="first",
    ).reset_index()
    gain = pivot.copy()
    if {"noisy_report", "babbling"}.issubset(gain.columns):
        gain["utility_gain_vs_non_strategic"] = gain["noisy_report"] - gain["babbling"]
    if {"noisy_report", "full_revelation"}.issubset(gain.columns):
        gain["utility_gain_vs_oracle"] = gain["noisy_report"] - gain["full_revelation"]

    coverage = (
        raw.groupby(["dataset", "model"], dropna=False)
        .agg(
            sigmas=("noise_sigma", lambda values: ", ".join(f"{value:g}" for value in sorted(set(values)))),
            n_sigmas=("noise_sigma", "nunique"),
            runs=("run", "nunique"),
            raw_rows=("run", "size"),
        )
        .reset_index()
    )
    return summary, gain, coverage


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "font.weight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 15,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.dpi": 160,
            "savefig.dpi": 400,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.2,
            "lines.linewidth": 3.0,
            "lines.markersize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_ticks(ax: plt.Axes) -> None:
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.tick_params(axis="both", which="major", width=1.2, length=5)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(PLOT_DIR / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def plot_utility_curves(summary: pd.DataFrame) -> None:
    plot_outcomes = ["babbling", "noisy_report"]
    for (dataset, model), frame in summary.groupby(["dataset", "model"]):
        fig, ax = plt.subplots(figsize=(5.1, 3.8), constrained_layout=True)
        for outcome in plot_outcomes:
            outcome_frame = frame[frame["outcome"].eq(outcome)].sort_values("noise_sigma")
            if outcome_frame.empty:
                continue
            ax.plot(
                outcome_frame["noise_sigma"],
                outcome_frame["utility_mean"],
                color=OUTCOME_COLORS[outcome],
                marker=OUTCOME_MARKERS[outcome],
                label=OUTCOME_LABELS[outcome],
            )
        ax.set_xscale("log")
        ax.set_xticks(NOISE_TICKS)
        ax.set_xticklabels(["0.005", "0.02", "0.05", "0.10"])
        ax.set_xlabel("Noise Level $\\sigma$")
        ax.set_ylabel("User Utility")
        ax.set_title(f"{DATASET_LABELS.get(dataset, dataset)} ({MODEL_LABELS.get(model, model)})")
        ax.grid(True, axis="y", alpha=0.28, linewidth=0.9)
        style_ticks(ax)
        for spine in ax.spines.values():
            spine.set_linewidth(1.1)
        save_figure(fig, f"utility_vs_noise_{dataset}_{model}")


def plot_common_legend() -> None:
    handles = [
        Line2D(
            [0],
            [0],
            color=OUTCOME_COLORS["babbling"],
            marker=OUTCOME_MARKERS["babbling"],
            linewidth=3.0,
            markersize=8.0,
            label=OUTCOME_LABELS["babbling"],
        ),
        Line2D(
            [0],
            [0],
            color=OUTCOME_COLORS["noisy_report"],
            marker=OUTCOME_MARKERS["noisy_report"],
            linewidth=3.0,
            markersize=8.0,
            label=OUTCOME_LABELS["noisy_report"],
        ),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 0.55), constrained_layout=True)
    ax.axis("off")
    legend = ax.legend(handles=handles, loc="center", ncol=2, frameon=False, handlelength=2.2, columnspacing=1.8)
    for text in legend.get_texts():
        text.set_fontweight("bold")
    save_figure(fig, "utility_vs_noise_common_legend")


def plot_gain_curves(gain: pd.DataFrame) -> None:
    if "utility_gain_vs_non_strategic" not in gain.columns:
        return
    fig, ax = plt.subplots(figsize=(5.3, 3.4))
    for (dataset, model), frame in gain.groupby(["dataset", "model"]):
        frame = frame.sort_values("noise_sigma")
        label = f"{DATASET_LABELS.get(dataset, dataset)} / {MODEL_LABELS.get(model, model)}"
        ax.plot(
            frame["noise_sigma"],
            frame["utility_gain_vs_non_strategic"],
            marker="o",
            linewidth=2.3,
            markersize=6,
            label=label,
        )
    ax.axhline(0.0, color="#333333", linewidth=1.1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Noise Level $\\sigma$")
    ax.set_ylabel("Utility Gain")
    ax.set_title("Strategic Gain Over Non-Strategic Report")
    ax.grid(True, axis="both", alpha=0.25, linewidth=0.8)
    ax.legend(frameon=False)
    save_figure(fig, "utility_gain_vs_noise")


def plot_solver_time(summary: pd.DataFrame) -> None:
    report = summary[summary["outcome"].eq("noisy_report")].copy()
    if report.empty:
        return
    fig, ax = plt.subplots(figsize=(5.3, 3.4))
    for (dataset, model), frame in report.groupby(["dataset", "model"]):
        frame = frame.sort_values("noise_sigma")
        label = f"{DATASET_LABELS.get(dataset, dataset)} / {MODEL_LABELS.get(model, model)}"
        ax.plot(
            frame["noise_sigma"],
            frame["time_solver_mean"],
            marker="o",
            linewidth=2.3,
            markersize=6,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Noise Level $\\sigma$")
    ax.set_ylabel("Solver Time (s)")
    ax.set_title("Noisy Solver Runtime")
    ax.grid(True, axis="both", alpha=0.25, linewidth=0.8)
    ax.legend(frameon=False)
    save_figure(fig, "solver_time_vs_noise")


def write_latex_table(gain: pd.DataFrame) -> None:
    table = gain.sort_values(["model", "dataset", "noise_sigma"]).copy()
    rename = {
        "dataset": "Dataset",
        "model": "Model",
        "noise_sigma": "$\\sigma$",
        "babbling": "Non-Strategic",
        "noisy_report": "Strategic",
        "utility_gain_vs_non_strategic": "Gain",
    }
    keep = [col for col in ["dataset", "model", "noise_sigma", "babbling", "noisy_report", "utility_gain_vs_non_strategic"] if col in table]
    table = table[keep].rename(columns=rename)
    if "Dataset" in table:
        table["Dataset"] = table["Dataset"].map(lambda value: DATASET_LABELS.get(value, value))
    if "Model" in table:
        table["Model"] = table["Model"].map(lambda value: MODEL_LABELS.get(value, value))
    numeric_cols = table.select_dtypes(include="number").columns
    for col in numeric_cols:
        table[col] = table[col].map(lambda value: f"{value:.4f}" if abs(value) < 100 else f"{value:.2f}")
    latex = table.to_latex(index=False, escape=False)
    (OUT_DIR / "noise_sigma_utility_gain_table.tex").write_text(latex)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    raw = load_sigma_sweep()
    summary, gain, coverage = summarize(raw)

    raw.to_csv(OUT_DIR / "noise_sigma_raw_combined.csv", index=False)
    summary.to_csv(OUT_DIR / "noise_sigma_utility_summary.csv", index=False)
    gain.to_csv(OUT_DIR / "noise_sigma_utility_gain.csv", index=False)
    coverage.to_csv(OUT_DIR / "noise_sigma_coverage.csv", index=False)

    plot_utility_curves(summary)
    plot_common_legend()
    plot_gain_curves(gain)
    plot_solver_time(summary)
    write_latex_table(gain)

    print(f"Loaded raw rows: {len(raw)}")
    print(f"Wrote analysis to: {OUT_DIR.relative_to(ROOT)}")
    print("Coverage:")
    print(coverage.to_string(index=False))
    if "utility_gain_vs_non_strategic" in gain.columns:
        print("\nUtility gain over non-strategic report:")
        print(
            gain.sort_values(["model", "dataset", "noise_sigma"])[
                ["dataset", "model", "noise_sigma", "utility_gain_vs_non_strategic"]
            ].to_string(index=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
