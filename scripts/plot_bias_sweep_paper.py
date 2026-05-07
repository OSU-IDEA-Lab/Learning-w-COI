#!/usr/bin/env python3
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig-learning-w-coi"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "data" / "results" / "noiseless" / "analysis_bias_sweep_abs_support50"
SUMMARY_PATH = ANALYSIS_DIR / "bias_sweep_abs_support50_summary_table.csv"
RAW_PATH = ANALYSIS_DIR / "bias_sweep_abs_support50_raw_combined.csv"
OUTPUT_DIR = ANALYSIS_DIR / "paper_plots"

DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "bar_pass_prediction": "School Admission",
    "adult": "Census",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {
    "linear_svm": "Linear SVM",
    "torch_mlp": "MLP",
}
DATASET_ORDER = ["credit_approval", "bar_pass_prediction", "adult", "prosper"]
MODEL_ORDER = ["linear_svm", "torch_mlp"]
BIAS_TICKS = [0.005, 0.02, 0.05, 0.10]

NON_STRATEGIC_COLOR = "#8B0000"
STRATEGIC_COLOR = "#006400"


def safe_name(value: object) -> str:
    return str(value).lower().replace(" ", "_").replace("/", "_")


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 400,
            "font.size": 13,
            "font.weight": "bold",
            "axes.labelsize": 15,
            "axes.labelweight": "bold",
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "legend.fontsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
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


def plot_one(frame: pd.DataFrame, *, dataset: str, model: str) -> list[Path]:
    dataset_label = DATASET_LABELS.get(dataset, dataset)
    model_label = MODEL_LABELS.get(model, model)
    frame = frame.sort_values("bias_scale")

    fig, ax = plt.subplots(figsize=(5.1, 3.8), constrained_layout=True)
    ax.plot(
        frame["bias_scale"],
        frame["utility_mean_babbling"],
        marker="s",
        color=NON_STRATEGIC_COLOR,
    )
    ax.plot(
        frame["bias_scale"],
        frame["utility_mean_report"],
        marker="o",
        color=STRATEGIC_COLOR,
    )

    ax.set_xscale("log")
    ax.set_xticks(BIAS_TICKS)
    ax.set_xticklabels(["0.005", "0.02", "0.05", "0.10"])
    ax.set_xlabel("Bias Norm")
    ax.set_ylabel("User Utility")
    ax.set_title(f"{dataset_label} ({model_label})")
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.9)
    style_ticks(ax)

    stem = f"utility_vs_bias_{safe_name(dataset)}_{safe_name(model)}"
    outputs: list[Path] = []
    for extension in ("png", "pdf"):
        destination = OUTPUT_DIR / f"{stem}.{extension}"
        fig.savefig(destination, bbox_inches="tight")
        outputs.append(destination)
    plt.close(fig)
    return outputs


def plot_common_legend() -> list[Path]:
    handles = [
        Line2D(
            [0],
            [0],
            color=NON_STRATEGIC_COLOR,
            marker="s",
            linewidth=3.0,
            markersize=8.0,
            label="Non-Strategic Report",
        ),
        Line2D(
            [0],
            [0],
            color=STRATEGIC_COLOR,
            marker="o",
            linewidth=3.0,
            markersize=8.0,
            label="Strategic Report",
        ),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 0.55), constrained_layout=True)
    ax.axis("off")
    legend = ax.legend(
        handles=handles,
        loc="center",
        ncol=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.6,
        handletextpad=0.55,
        borderaxespad=0.0,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")

    outputs: list[Path] = []
    for extension in ("png", "pdf"):
        destination = OUTPUT_DIR / f"utility_vs_bias_common_legend.{extension}"
        fig.savefig(destination, bbox_inches="tight", pad_inches=0.02)
        outputs.append(destination)
    plt.close(fig)
    return outputs


def build_summary_from_raw(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw[raw["outcome"].isin(["babbling", "report"])].copy()
    grouped = (
        raw.groupby(["model", "dataset", "bias_scale", "outcome"], as_index=False)
        .agg(
            utility_mean=("utility", "mean"),
            accuracy_mean=("accuracy", "mean"),
            intervals_mean=("n_intervals", "mean"),
            paper_time_mean=("paper_time", "mean"),
            time_report_mean=("time_report", "mean"),
        )
    )
    wide = grouped.pivot_table(
        index=["model", "dataset", "bias_scale"],
        columns="outcome",
        values=["utility_mean", "accuracy_mean", "intervals_mean", "paper_time_mean", "time_report_mean"],
        aggfunc="first",
    )
    wide.columns = [f"{metric}_{outcome}" for metric, outcome in wide.columns]
    wide = wide.reset_index()
    wide["model_label"] = wide["model"].map(MODEL_LABELS).fillna(wide["model"])
    wide["dataset_label"] = wide["dataset"].map(DATASET_LABELS).fillna(wide["dataset"])
    wide["informative_gain_vs_babbling"] = wide["utility_mean_report"] - wide["utility_mean_babbling"]
    wide["report_equals_babbling_utility"] = wide["informative_gain_vs_babbling"].abs() <= 1e-12
    columns = [
        "model",
        "model_label",
        "dataset",
        "dataset_label",
        "bias_scale",
        "utility_mean_babbling",
        "utility_mean_report",
        "informative_gain_vs_babbling",
        "report_equals_babbling_utility",
        "accuracy_mean_babbling",
        "accuracy_mean_report",
        "intervals_mean_report",
        "paper_time_mean_report",
        "time_report_mean_report",
    ]
    return wide[columns].sort_values(["model", "dataset", "bias_scale"])


def main() -> int:
    if not SUMMARY_PATH.exists():
        if not RAW_PATH.exists():
            raise FileNotFoundError(f"Missing summary table and raw table: {SUMMARY_PATH}, {RAW_PATH}")
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        build_summary_from_raw(pd.read_csv(RAW_PATH)).to_csv(SUMMARY_PATH, index=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    summary = pd.read_csv(SUMMARY_PATH)
    created: list[Path] = []
    for model in MODEL_ORDER:
        for dataset in DATASET_ORDER:
            frame = summary[(summary["model"].eq(model)) & (summary["dataset"].eq(dataset))]
            if frame.empty:
                continue
            created.extend(plot_one(frame, dataset=dataset, model=model))
    created.extend(plot_common_legend())

    print("Wrote paper plots:")
    for path in created:
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
