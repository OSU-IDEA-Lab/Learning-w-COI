#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from learning_w_coi.experiments.benchmark import _sample_random_bias  # noqa: E402
from learning_w_coi.priors.noisy import normalize_scalar_support, solve_noisy_gaussian_scalar  # noqa: E402


DATASETS = ("credit_approval", "adult", "prosper", "bar_pass_prediction")
MODELS = ("linear_svm", "torch_mlp")
DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "prosper": "Prosper Loan",
    "bar_pass_prediction": "School Admission",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}


def _load_weight_bank(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        key = "weights" if "weights" in payload.files else payload.files[0]
        return np.asarray(payload[key], dtype=float)


def _aggregate_support(values: np.ndarray, probs: np.ndarray, *, decimals: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rounded = np.round(np.asarray(values, dtype=float), decimals=decimals)
    probs = np.asarray(probs, dtype=float)
    unique, inverse = np.unique(rounded, return_inverse=True)
    agg = np.zeros(len(unique), dtype=float)
    np.add.at(agg, inverse, probs)
    order = np.argsort(unique)
    unique = unique[order]
    agg = agg[order]
    return unique.astype(float), agg / agg.sum()


def _compress_with_true_atom(
    s_values: np.ndarray,
    *,
    s_true: float,
    max_support: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantile-compress the empirical support while keeping the realized atom."""
    s_values = np.asarray(s_values, dtype=float)
    n = len(s_values)
    if max_support >= n:
        return _aggregate_support(s_values, np.full(n, 1.0 / n))
    if max_support < 2:
        raise ValueError("max_support must be at least 2.")

    other = np.sort(s_values[1:])
    bins = np.array_split(other, max_support - 1)
    support = [float(s_true)]
    probs = [1.0 / n]
    for bin_values in bins:
        if len(bin_values) == 0:
            continue
        support.append(float(np.mean(bin_values)))
        probs.append(float(len(bin_values) / n))
    return _aggregate_support(np.asarray(support, dtype=float), np.asarray(probs, dtype=float))


def _bias_direction(param_dim: int, *, bias_scale: float, bias_seed: int) -> tuple[np.ndarray, float]:
    bias = _sample_random_bias(np.random.default_rng(bias_seed), param_dim, bias_norm=bias_scale)
    beta = float(np.linalg.norm(bias))
    if beta <= 0.0:
        raise ValueError("bias_scale must produce nonzero bias.")
    return bias / beta, beta


def _estimate_sigmas(training_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (dataset, model), frame in training_rows.groupby(["dataset", "model"], sort=False):
        sigma_s = float(frame["s_true"].std(ddof=1)) if len(frame) > 1 else 0.0
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "training_noise_sigma_s": sigma_s,
                "training_noise_s_range": float(frame["s_true"].max() - frame["s_true"].min()),
                "training_noise_repeats": int(frame["repetition"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def _run_one_row(
    row: pd.Series,
    *,
    sigma_s: float,
    support_size: int,
    compressed_support: int,
    solver_restarts: int,
    quadrature_points: int,
    feasibility_tol: float,
    solver_timeout_seconds: float | None,
    min_sigma_unit: float,
    sigma_multiplier: float,
) -> dict[str, object]:
    started = time.perf_counter()
    b_hat, beta = _bias_direction(
        int(row["param_dim"]),
        bias_scale=float(row["bias_scale"]),
        bias_seed=int(row["bias_seed"]),
    )
    bank_path = ROOT / str(row["prior_bank_path"])
    weights = _load_weight_bank(bank_path)[:support_size].copy()
    if weights.shape[1] != len(b_hat):
        raise ValueError(f"Prior bank dimension mismatch for {row['dataset']}/{row['model']}: {bank_path}")

    s_full = weights @ b_hat
    s_full[0] = float(row["s_true"])
    support_raw, probs = _compress_with_true_atom(
        s_full,
        s_true=float(row["s_true"]),
        max_support=compressed_support,
    )
    support_unit, support_lo, support_scale = normalize_scalar_support(support_raw)
    beta_unit = beta / support_scale
    sigma_unit_raw = sigma_multiplier * sigma_s / support_scale
    sigma_unit = max(float(sigma_unit_raw), float(min_sigma_unit))
    support_index = int(np.argmin(np.abs(support_raw - float(row["s_true"]))))

    prior_mean_raw = float(np.dot(probs, support_raw))
    utility_non_strategic = -float((prior_mean_raw - (float(row["s_true"]) + beta)) ** 2)
    utility_full = -float(beta**2)

    solver_started = time.perf_counter()
    solution = solve_noisy_gaussian_scalar(
        support_unit,
        probs,
        beta=beta_unit,
        sigma=sigma_unit,
        solver_restarts=solver_restarts,
        quadrature_points=quadrature_points,
        feasibility_tol=feasibility_tol,
        random_seed=int(row["learner_seed"]) + 1009 * int(compressed_support),
        max_seconds=solver_timeout_seconds,
    )
    solver_time = time.perf_counter() - solver_started

    posterior_unit = float(solution.expected_posteriors[support_index])
    posterior_raw = support_lo + support_scale * posterior_unit
    utility_noisy = float((support_scale**2) * solution.utilities[support_index])
    expected_utility_noisy = float((support_scale**2) * solution.objective)
    expected_utility_non_strategic = -float(np.dot(probs, (prior_mean_raw - (support_raw + beta)) ** 2))

    return {
        "dataset": row["dataset"],
        "model": row["model"],
        "repetition": int(row["repetition"]),
        "learner_seed": int(row["learner_seed"]),
        "support_size": int(support_size),
        "compressed_support": int(len(support_raw)),
        "requested_compressed_support": int(compressed_support),
        "bias_scale": float(row["bias_scale"]),
        "training_noise_sigma_s": float(sigma_s),
        "noise_sigma_unit_raw": float(sigma_unit_raw),
        "noise_sigma_unit": float(sigma_unit),
        "support_scale": float(support_scale),
        "s_true": float(row["s_true"]),
        "prior_s_mean": prior_mean_raw,
        "posterior_noisy_s": posterior_raw,
        "posterior_noiseless_s": float(row["posterior_report_s"]),
        "utility_full_revelation": utility_full,
        "utility_non_strategic": utility_non_strategic,
        "utility_noiseless_report": float(row["utility_report"]),
        "utility_noisy_report": utility_noisy,
        "utility_best_strategy_choice": max(utility_non_strategic, float(row["utility_report"]), utility_noisy),
        "expected_utility_non_strategic": expected_utility_non_strategic,
        "expected_utility_noisy_report": expected_utility_noisy,
        "gain_noisy_vs_non_strategic": utility_noisy - utility_non_strategic,
        "gain_noisy_vs_noiseless": utility_noisy - float(row["utility_report"]),
        "expected_gain_noisy_vs_non_strategic": expected_utility_noisy - expected_utility_non_strategic,
        "solver_success": bool(solution.solver_success),
        "solver_timed_out": bool(solution.timed_out),
        "solver_attempts": int(solution.solver_attempts),
        "verified_candidates": int(solution.verified_candidates),
        "foc_residual_max": float(solution.foc_residual_max),
        "best_response_violation": float(solution.best_response_violation),
        "time_solver": float(solver_time),
        "time_total": float(time.perf_counter() - started),
    }


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["model", "dataset"], as_index=False)
        .agg(
            trials=("repetition", "count"),
            compressed_support=("compressed_support", "first"),
            training_noise_sigma_s=("training_noise_sigma_s", "first"),
            noise_sigma_unit_mean=("noise_sigma_unit", "mean"),
            utility_non_strategic_mean=("utility_non_strategic", "mean"),
            utility_non_strategic_std=("utility_non_strategic", "std"),
            utility_noiseless_report_mean=("utility_noiseless_report", "mean"),
            utility_noiseless_report_std=("utility_noiseless_report", "std"),
            utility_noisy_report_mean=("utility_noisy_report", "mean"),
            utility_noisy_report_std=("utility_noisy_report", "std"),
            gain_noisy_vs_non_strategic_mean=("gain_noisy_vs_non_strategic", "mean"),
            gain_noisy_vs_non_strategic_std=("gain_noisy_vs_non_strategic", "std"),
            gain_noisy_vs_noiseless_mean=("gain_noisy_vs_noiseless", "mean"),
            gain_noisy_vs_noiseless_std=("gain_noisy_vs_noiseless", "std"),
            expected_gain_noisy_vs_non_strategic_mean=("expected_gain_noisy_vs_non_strategic", "mean"),
            expected_gain_noisy_vs_non_strategic_std=("expected_gain_noisy_vs_non_strategic", "std"),
            noisy_win_rate=("gain_noisy_vs_non_strategic", lambda values: float((values > 1e-12).mean())),
            noisy_beats_noiseless_rate=("gain_noisy_vs_noiseless", lambda values: float((values > 1e-12).mean())),
            solver_success_rate=("solver_success", "mean"),
            solver_timed_out_rate=("solver_timed_out", "mean"),
            verified_candidates_mean=("verified_candidates", "mean"),
            time_solver_mean=("time_solver", "mean"),
            time_solver_std=("time_solver", "std"),
        )
        .sort_values(["model", "dataset"])
    )


def _print_latex_rows(summary: pd.DataFrame) -> None:
    print("\nLaTeX rows, utilities scaled by 10^3:")
    for model in MODELS:
        frame = summary[summary["model"].eq(model)]
        if frame.empty:
            continue
        print(f"% {MODEL_LABELS.get(model, model)}")
        for dataset in DATASETS:
            row = frame[frame["dataset"].eq(dataset)]
            if row.empty:
                continue
            r = row.iloc[0]
            noisy_std = 0.0 if pd.isna(r["utility_noisy_report_std"]) else float(r["utility_noisy_report_std"])
            ns_std = 0.0 if pd.isna(r["utility_non_strategic_std"]) else float(r["utility_non_strategic_std"])
            gain_std = 0.0 if pd.isna(r["gain_noisy_vs_non_strategic_std"]) else float(r["gain_noisy_vs_non_strategic_std"])
            print(
                f"{DATASET_LABELS.get(dataset, dataset)} & {float(r['noise_sigma_unit_mean']):.3g} "
                f"& ${1000 * float(r['utility_noisy_report_mean']):.2f} \\pm {1000 * noisy_std:.2f}$ "
                f"& ${1000 * float(r['utility_non_strategic_mean']):.2f} \\pm {1000 * ns_std:.2f}$ "
                f"& ${1000 * float(r['gain_noisy_vs_non_strategic_mean']):.2f} \\pm {1000 * gain_std:.2f}$ "
                f"& {float(r['noisy_win_rate']):.2f} \\\\"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run noisy solver using training-randomness-estimated scalar noise.")
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--training-randomness-dir", type=Path, default=ROOT / "data/results/noiseless/training_randomness")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/results/noise/training_noise_noisy")
    parser.add_argument("--support-size", type=int, default=50)
    parser.add_argument("--compressed-support", type=int, default=10)
    parser.add_argument("--max-repetitions", type=int, default=None)
    parser.add_argument("--repetitions", nargs="*", type=int, default=None)
    parser.add_argument("--repetition-start", type=int, default=None)
    parser.add_argument("--repetition-stop", type=int, default=None)
    parser.add_argument("--solver-restarts", type=int, default=1)
    parser.add_argument("--quadrature-points", type=int, default=11)
    parser.add_argument("--solver-feasibility-tol", type=float, default=1e-4)
    parser.add_argument("--solver-timeout-minutes", type=float, default=10.0)
    parser.add_argument("--min-sigma-unit", type=float, default=1e-4)
    parser.add_argument("--sigma-multiplier", type=float, default=1.0)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir

    frames: list[pd.DataFrame] = []
    for model in args.models:
        path = args.training_randomness_dir / model / "training_randomness_raw.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame = frame[frame["dataset"].isin(args.datasets)].copy()
        frames.append(frame)
    all_training = pd.concat(frames, ignore_index=True)
    sigma_table = _estimate_sigmas(all_training)

    training = all_training
    if args.repetitions is not None:
        training = training[training["repetition"].isin(args.repetitions)].copy()
    if args.repetition_start is not None:
        training = training[training["repetition"] >= args.repetition_start].copy()
    if args.repetition_stop is not None:
        training = training[training["repetition"] < args.repetition_stop].copy()
    if args.max_repetitions is not None:
        training = training[training["repetition"] < args.max_repetitions].copy()
    if training.empty:
        raise SystemExit("No training-randomness rows selected.")

    sigma_lookup = {
        (row.dataset, row.model): float(row.training_noise_sigma_s)
        for row in sigma_table.itertuples(index=False)
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    total = len(training)
    for idx, row in enumerate(training.itertuples(index=False), start=1):
        series = pd.Series(row._asdict())
        sigma_s = sigma_lookup[(series["dataset"], series["model"])]
        print(
            f"[{idx}/{total}] {series['dataset']}/{series['model']}/rep={int(series['repetition'])} "
            f"sigma_s={sigma_s:.4g}",
            flush=True,
        )
        rows.append(
            _run_one_row(
                series,
                sigma_s=sigma_s,
                support_size=args.support_size,
                compressed_support=args.compressed_support,
                solver_restarts=args.solver_restarts,
                quadrature_points=args.quadrature_points,
                feasibility_tol=args.solver_feasibility_tol,
                solver_timeout_seconds=None
                if args.solver_timeout_minutes is None
                else 60.0 * args.solver_timeout_minutes,
                min_sigma_unit=args.min_sigma_unit,
                sigma_multiplier=args.sigma_multiplier,
            )
        )

    raw = pd.DataFrame(rows)
    summary = _summarize(raw)
    raw_path = output_dir / "training_noise_noisy_raw.csv"
    summary_path = output_dir / "training_noise_noisy_summary.csv"
    sigma_path = output_dir / "training_noise_sigma_estimates.csv"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    sigma_table.to_csv(sigma_path, index=False)

    print(f"\nWrote {raw_path.relative_to(ROOT)}")
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote {sigma_path.relative_to(ROOT)}")
    print("\nSummary:")
    print(summary.to_string(index=False))
    _print_latex_rows(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
