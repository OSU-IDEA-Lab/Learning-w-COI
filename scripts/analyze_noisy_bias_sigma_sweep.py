#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect and summarize noisy bias x sigma sweep chunks.")
    parser.add_argument("--result-root", type=Path, default=ROOT / "data/results/noise")
    parser.add_argument("--prefix", default="noisy_bias_sigma_exante_support50_runs01")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/results/noise/analysis_bias_sigma_sweep")
    return parser.parse_args()


def load_chunks(result_root: Path, prefix: str) -> pd.DataFrame:
    paths = sorted(result_root.glob(f"{prefix}_*/*/*/noise_raw.csv"))
    if not paths:
        raise SystemExit(f"No noise_raw.csv files found for prefix {prefix!r} under {result_root}")
    frames: list[pd.DataFrame] = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = str(path.relative_to(ROOT))
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    if "expected_utility" not in raw.columns:
        raw["expected_utility"] = pd.NA
    return raw


def summarize_levels(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "model", "bias_norm", "noise_sigma", "outcome"]
    metric_aggs: dict[str, tuple[str, str]] = {
        "trials": ("run", "count"),
        "runs": ("run", "nunique"),
    }
    for col in [
        "utility",
        "expected_utility",
        "accuracy",
        "accuracy_loss",
        "train_accuracy",
        "train_accuracy_loss",
        "test_prediction_changed_count",
        "test_prediction_changed_rate",
        "train_prediction_changed_count",
        "train_prediction_changed_rate",
        "test_positive_prediction_rate",
        "train_positive_prediction_rate",
        "time_train",
        "time_solver",
        "paper_time",
        "solver_success",
        "solver_timed_out",
        "solver_attempts",
        "restart_passes",
        "verified_candidates",
        "foc_residual_max",
        "best_response_violation",
        "param_dim",
        "feature_dim",
    ]:
        if col in raw.columns:
            metric_aggs[f"{col}_mean"] = (col, "mean")
            metric_aggs[f"{col}_std"] = (col, "std")
    return raw.groupby(keys, dropna=False).agg(**metric_aggs).reset_index()


def paired_gains(raw: pd.DataFrame) -> pd.DataFrame:
    index_cols = [
        "dataset",
        "model",
        "run",
        "bias_norm",
        "noise_sigma",
        "prior_type",
        "requested_compressed_support",
    ]
    index_cols = [col for col in index_cols if col in raw.columns]
    value_cols = [
        "utility",
        "expected_utility",
        "accuracy",
        "train_accuracy",
        "test_prediction_changed_count",
        "test_prediction_changed_rate",
        "time_solver",
        "paper_time",
        "solver_success",
        "solver_timed_out",
        "verified_candidates",
        "foc_residual_max",
        "best_response_violation",
    ]
    value_cols = [col for col in value_cols if col in raw.columns]
    wide_parts: list[pd.DataFrame] = []
    for value in value_cols:
        pivot = raw.pivot_table(
            index=index_cols,
            columns="outcome",
            values=value,
            aggfunc="first",
        )
        pivot.columns = [f"{value}_{outcome}" for outcome in pivot.columns]
        wide_parts.append(pivot)
    if not wide_parts:
        return pd.DataFrame()
    wide = pd.concat(wide_parts, axis=1).reset_index()
    if {"utility_noisy_report", "utility_babbling"}.issubset(wide.columns):
        wide["utility_gain_report_vs_non_strategic"] = wide["utility_noisy_report"] - wide["utility_babbling"]
        wide["utility_win_report_vs_non_strategic"] = wide["utility_gain_report_vs_non_strategic"] > 0.0
    if {"expected_utility_noisy_report", "expected_utility_babbling"}.issubset(wide.columns):
        wide["exante_gain_report_vs_non_strategic"] = (
            wide["expected_utility_noisy_report"] - wide["expected_utility_babbling"]
        )
        wide["exante_win_report_vs_non_strategic"] = wide["exante_gain_report_vs_non_strategic"] > 0.0
    if {"utility_noisy_report", "utility_full_revelation"}.issubset(wide.columns):
        wide["utility_gap_report_vs_full"] = wide["utility_noisy_report"] - wide["utility_full_revelation"]
    if {"expected_utility_noisy_report", "expected_utility_full_revelation"}.issubset(wide.columns):
        wide["exante_gap_report_vs_full"] = (
            wide["expected_utility_noisy_report"] - wide["expected_utility_full_revelation"]
        )
    return wide


def summarize_gains(paired: pd.DataFrame) -> pd.DataFrame:
    if paired.empty:
        return paired
    keys = ["dataset", "model", "bias_norm", "noise_sigma"]
    aggs: dict[str, tuple[str, str]] = {"trials": ("run", "count"), "runs": ("run", "nunique")}
    for col in [
        "utility_gain_report_vs_non_strategic",
        "exante_gain_report_vs_non_strategic",
        "utility_gap_report_vs_full",
        "exante_gap_report_vs_full",
        "time_solver_noisy_report",
        "paper_time_noisy_report",
        "verified_candidates_noisy_report",
        "foc_residual_max_noisy_report",
        "best_response_violation_noisy_report",
    ]:
        if col in paired.columns:
            aggs[f"{col}_mean"] = (col, "mean")
            aggs[f"{col}_std"] = (col, "std")
    for col in [
        "utility_win_report_vs_non_strategic",
        "exante_win_report_vs_non_strategic",
        "solver_success_noisy_report",
        "solver_timed_out_noisy_report",
    ]:
        if col in paired.columns:
            aggs[f"{col}_rate"] = (col, "mean")
    return paired.groupby(keys, dropna=False).agg(**aggs).reset_index()


def coverage(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["dataset", "model"], dropna=False)
        .agg(
            biases=("bias_norm", lambda values: ", ".join(f"{value:g}" for value in sorted(set(values)))),
            sigmas=("noise_sigma", lambda values: ", ".join(f"{value:g}" for value in sorted(set(values)))),
            n_biases=("bias_norm", "nunique"),
            n_sigmas=("noise_sigma", "nunique"),
            runs=("run", "nunique"),
            raw_rows=("run", "size"),
        )
        .reset_index()
    )


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_chunks(args.result_root, args.prefix)
    levels = summarize_levels(raw)
    paired = paired_gains(raw)
    gains = summarize_gains(paired)
    cov = coverage(raw)

    raw.to_csv(args.output_dir / "noisy_bias_sigma_raw_combined.csv", index=False)
    levels.to_csv(args.output_dir / "noisy_bias_sigma_levels_summary.csv", index=False)
    paired.to_csv(args.output_dir / "noisy_bias_sigma_paired_gains.csv", index=False)
    gains.to_csv(args.output_dir / "noisy_bias_sigma_gain_summary.csv", index=False)
    cov.to_csv(args.output_dir / "noisy_bias_sigma_coverage.csv", index=False)

    print(f"Loaded raw rows: {len(raw)}")
    print(f"Wrote analysis to: {args.output_dir.relative_to(ROOT)}")
    print(cov.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
