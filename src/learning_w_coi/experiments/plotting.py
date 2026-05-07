from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "learning_w_coi_matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PLOT_COLUMNS = {
    "accuracy_reported": ("accuracy_mean", "accuracy_std", "Reported accuracy", "Accuracy"),
    "accuracy_loss": ("accuracy_loss_mean", "accuracy_loss_std", "Accuracy loss", "Accuracy loss"),
    "utility": ("utility_mean", "utility_std", "Reported utility", "Utility"),
    "utility_loss": ("utility_loss_vs_full_mean", "utility_loss_vs_full_std", "Utility loss vs. full revelation", "Utility loss"),
    "time_report": ("time_report_mean", "time_report_std", "Reporting runtime", "Seconds"),
    "time_prior_estimate": (
        "time_prior_estimate_mean",
        "time_prior_estimate_std",
        "Prior-estimation runtime",
        "Seconds",
    ),
    "time_total": ("time_total_mean", "time_total_std", "End-to-end runtime", "Seconds"),
    "intervals": ("intervals_mean", None, "Report intervals", "Intervals"),
}

PRIOR_LABELS = {
    "uniform": "Uniform",
    "truncated_gaussian": "Truncated Gaussian",
    "real_world_prior": "Empirical finite",
    "empirical_finite": "Empirical finite",
    "finite_empirical": "Empirical finite",
}


def safe_path_part(value: object) -> str:
    text = str(value).strip().replace(" ", "_")
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in text) or "unknown"


def _prior_label(value: object) -> str:
    return PRIOR_LABELS.get(str(value), str(value).replace("_", " ").title())


def save_runtime_plots(
    summary: pd.DataFrame,
    output_dir: str | Path,
    plot_formats: tuple[str, ...] = ("png",),
) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    group_columns = ["dataset", "model"]
    for (dataset, model), frame in summary.groupby(group_columns):
        if "outcome" in frame.columns:
            frame = frame[frame["outcome"].eq("report")].copy()
        if frame.empty:
            continue
        x_col = "pca_dim"
        x_label = "PCA dimension"
        if "requested_empirical_support" in frame.columns and frame["requested_empirical_support"].nunique() > 1:
            x_col = "requested_empirical_support"
            x_label = "Empirical support size"
        frame = frame.sort_values(["prior", x_col])
        model_dir = output_path / safe_path_part(dataset) / safe_path_part(model)
        model_dir.mkdir(parents=True, exist_ok=True)
        for metric_name, (y_col, yerr_col, title, ylabel) in PLOT_COLUMNS.items():
            if y_col not in frame.columns or (yerr_col is not None and yerr_col not in frame.columns):
                continue

            fig, ax = plt.subplots(figsize=(4.8, 3.2))
            for color_index, (prior, prior_frame) in enumerate(frame.groupby("prior", sort=True)):
                prior_frame = prior_frame.sort_values(x_col)
                yerr = None if yerr_col is None else prior_frame[yerr_col].fillna(0.0)
                ax.errorbar(
                    prior_frame[x_col],
                    prior_frame[y_col],
                    yerr=yerr,
                    marker="o",
                    markersize=4,
                    capsize=3,
                    linewidth=1.8,
                    elinewidth=1.0,
                    color=colors[color_index % len(colors)],
                    label=_prior_label(prior),
                )

            ax.set_xlabel(x_label)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, axis="y", alpha=0.25, linewidth=0.8)
            ax.legend(frameon=False)
            fig.tight_layout(pad=0.6)

            for fmt in plot_formats:
                filename = f"{metric_name}.{fmt}"
                destination = model_dir / filename
                fig.savefig(destination, bbox_inches="tight")
                created.append(destination)
            plt.close(fig)

    return created


def save_noise_plots(
    summary: pd.DataFrame,
    output_dir: str | Path,
    plot_formats: tuple[str, ...] = ("png",),
) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    if summary.empty or "requested_compressed_support" not in summary.columns:
        return created

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    metric_specs = {
        "paper_time": ("paper_time_mean", "Paper runtime", "Seconds", True),
        "time_solver": ("time_solver_mean", "Solver runtime", "Seconds", True),
        "accuracy_loss": ("accuracy_loss_mean", "Accuracy loss", "Accuracy loss", False),
        "utility_loss": ("utility_loss_vs_full_mean", "Utility loss vs. full revelation", "Utility loss", False),
        "solver_success": ("solver_success_rate", "Solver success rate", "Success rate", False),
    }
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    frame = summary[summary["outcome"].eq("noisy_report")].copy()
    if frame.empty:
        return created

    for model, model_frame in frame.groupby("model"):
        model_dir = output_path / safe_path_part(model)
        model_dir.mkdir(parents=True, exist_ok=True)
        for metric_name, (y_col, title, ylabel, logy) in metric_specs.items():
            if y_col not in model_frame.columns:
                continue
            fig, ax = plt.subplots(figsize=(5.4, 3.4))
            for color_index, (dataset, dataset_frame) in enumerate(model_frame.groupby("dataset", sort=True)):
                dataset_frame = dataset_frame.sort_values("requested_compressed_support")
                ax.plot(
                    dataset_frame["requested_compressed_support"],
                    dataset_frame[y_col],
                    marker="o",
                    markersize=4,
                    linewidth=1.8,
                    color=colors[color_index % len(colors)],
                    label=str(dataset).replace("_", " ").title(),
                )
            if logy and (model_frame[y_col] > 0).any():
                ax.set_yscale("log")
            ax.set_xlabel("Compressed support size")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, axis="y", alpha=0.25, linewidth=0.8)
            ax.legend(frameon=False)
            fig.tight_layout(pad=0.6)
            for fmt in plot_formats:
                destination = model_dir / f"{metric_name}.{fmt}"
                fig.savefig(destination, bbox_inches="tight")
                created.append(destination)
            plt.close(fig)

    return created
