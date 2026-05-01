from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PLOT_COLUMNS = {
    "time_total": ("time_total_mean", "time_total_std", "Total Runtime"),
    "time_preprocess": ("time_preprocess_mean", "time_preprocess_std", "Preprocessing Runtime"),
    "time_train": ("time_train_mean", "time_train_std", "Training Runtime"),
    "time_report": ("time_report_mean", "time_report_std", "Report Runtime"),
}


def save_runtime_plots(
    summary: pd.DataFrame,
    output_dir: str | Path,
    plot_formats: tuple[str, ...] = ("png",),
) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    group_columns = ["dataset", "model", "prior"]
    for (dataset, model, prior), frame in summary.groupby(group_columns):
        frame = frame.sort_values("pca_dim")
        for metric_name, (y_col, yerr_col, label) in PLOT_COLUMNS.items():
            yerr = frame[yerr_col].fillna(0.0)
            plt.figure(figsize=(7, 4.5))
            plt.errorbar(
                frame["pca_dim"],
                frame[y_col],
                yerr=yerr,
                marker="o",
                capsize=4,
                linewidth=2,
            )
            plt.xlabel("PCA dimension")
            plt.ylabel("Time (seconds)")
            plt.title(f"{label}: {dataset} / {model} / {prior}")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            for fmt in plot_formats:
                filename = f"{dataset}__{model}__{prior}__{metric_name}.{fmt}"
                destination = output_path / filename
                plt.savefig(destination)
                created.append(destination)
            plt.close()

    return created
