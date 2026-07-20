#!/usr/bin/env python3
"""Measure noiseless utility sensitivity to learner training randomness.

This robustness check holds the train/test split, bias vector, and empirical
prior bank fixed. It retrains the learner with different training seeds and
evaluates full revelation, non-strategic reporting, and the noiseless finite
empirical-prior report.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from learning_w_coi.data import (  # noqa: E402
    build_preprocessor,
    encode_classification_targets,
    load_dataset,
    transform_features,
)
from learning_w_coi.experiments.benchmark import (  # noqa: E402
    _accuracy_for_weight,
    _make_extractor,
    _posterior_weight,
    _sample_random_bias,
)
from learning_w_coi.experiments.types import ExperimentConfig  # noqa: E402
from learning_w_coi.priors import decompose_weight, factorized_finite_report  # noqa: E402


DATASET_ORDER = ("credit_approval", "adult", "prosper", "bar_pass_prediction")


def _load_weight_bank(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=True) as payload:
        if "weights" in payload.files:
            return np.asarray(payload["weights"], dtype=float)
        return np.asarray(payload[payload.files[0]], dtype=float)


def _paper_prior_bank_path(dataset: str, model_name: str, paper_run_dir: Path) -> Path:
    raw_path = paper_run_dir / dataset / model_name / "benchmark_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing paper benchmark raw file: {raw_path}")
    raw = pd.read_csv(raw_path)
    report_rows = raw[(raw["outcome"] == "report") & (raw["run"] == 0)]
    if report_rows.empty:
        raise ValueError(f"No run=0 report row found in {raw_path}")
    prior_path = ROOT / str(report_rows.iloc[0]["prior_bank_path"])
    if not prior_path.exists():
        raise FileNotFoundError(f"Prior bank from {raw_path} does not exist: {prior_path}")
    return prior_path


def _evaluate_dataset(
    dataset_name: str,
    *,
    model_name: str,
    repeats: int,
    support_size: int,
    split_seed: int,
    learner_seed_start: int,
    bias_scale: float,
    bias_seed: int,
    config: ExperimentConfig,
    paper_run_dir: Path,
    cache_dir: Path,
) -> list[dict[str, object]]:
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=0.25,
        stratify=dataset.y,
        random_state=split_seed,
    )

    preprocessor = build_preprocessor(X_train)
    X_train_model, X_test_model = transform_features(preprocessor, X_train, X_test)
    _, y_train_encoded, y_test_encoded = encode_classification_targets(y_train, y_test)

    prior_bank_path = _paper_prior_bank_path(dataset_name, model_name, paper_run_dir)
    base_prior_bank = _load_weight_bank(prior_bank_path)
    if len(base_prior_bank) < support_size:
        raise ValueError(
            f"Prior bank {prior_bank_path} has {len(base_prior_bank)} atoms, "
            f"but support_size={support_size} was requested."
        )

    rows: list[dict[str, object]] = []
    reference_weight: np.ndarray | None = None
    for repetition in range(repeats):
        repetition_start = time.perf_counter()
        learner_seed = learner_seed_start + repetition
        extractor = _make_extractor(
            model_name,
            config=config,
            input_dim=X_train_model.shape[1],
            output_dim=int(len(np.unique(y_train_encoded))),
            random_state=learner_seed,
        )
        train_start = time.perf_counter()
        extractor.fit(X_train_model, y_train_encoded)
        time_train = time.perf_counter() - train_start
        eval_start = time.perf_counter()
        predictions = extractor.predict(X_test_model)
        accuracy_true = float(accuracy_score(y_test_encoded, predictions))
        time_eval = time.perf_counter() - eval_start

        weight_vector = extractor.extract_weights()
        if reference_weight is None:
            reference_weight = weight_vector.copy()
        distance_to_first = float(np.linalg.norm(weight_vector - reference_weight))

        bias_rng = np.random.default_rng(bias_seed)
        bias_vector = _sample_random_bias(bias_rng, len(weight_vector), bias_norm=bias_scale)
        s_true, z_true, b_hat, beta = decompose_weight(weight_vector, bias_vector)

        prior_bank = base_prior_bank[:support_size].copy()
        if prior_bank.shape[1] != len(weight_vector):
            raise ValueError(
                f"Prior bank dimension {prior_bank.shape[1]} does not match "
                f"current model dimension {len(weight_vector)} for {dataset_name}."
            )
        prior_bank[0] = weight_vector

        report_start = time.perf_counter()
        report = factorized_finite_report(
            weight_vector,
            bias_vector,
            prior_bank,
        )
        time_report = time.perf_counter() - report_start
        prior_mean_s = float(np.dot(report.probs, report.s_values))
        posterior_report_s = float(report.posterior_s_mean)

        utility_full = -float(beta**2)
        utility_babbling = -float((prior_mean_s - (s_true + beta)) ** 2)
        utility_report = -float((posterior_report_s - (s_true + beta)) ** 2)
        utility_best_strategy_choice = max(utility_babbling, utility_report)

        accuracy_report = _accuracy_for_weight(
            extractor,
            X_test_model,
            y_test_encoded,
            np.asarray(report.posterior_w_mean, dtype=float),
        )
        accuracy_babbling = _accuracy_for_weight(
            extractor,
            X_test_model,
            y_test_encoded,
            _posterior_weight(prior_mean_s, b_hat, z_true),
        )

        rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "split_seed": split_seed,
                "learner_seed": learner_seed,
                "repetition": repetition,
                "bias_scale": bias_scale,
                "bias_seed": bias_seed,
                "support_size": support_size,
                "prior_bank_path": str(prior_bank_path.relative_to(ROOT)),
                "time_train": float(time_train),
                "time_eval": float(time_eval),
                "time_report": float(time_report),
                "time_total": float(time.perf_counter() - repetition_start),
                "param_dim": int(len(weight_vector)),
                "weight_norm": float(np.linalg.norm(weight_vector)),
                "weight_distance_to_first": distance_to_first,
                "s_true": float(s_true),
                "prior_s_mean": prior_mean_s,
                "posterior_report_s": posterior_report_s,
                "n_intervals": int(report.n_intervals),
                "accuracy_full_revelation": accuracy_true,
                "accuracy_babbling": accuracy_babbling,
                "accuracy_report": accuracy_report,
                "utility_full_revelation": utility_full,
                "utility_babbling": utility_babbling,
                "utility_report": utility_report,
                "utility_best_report_or_non_strategic": utility_best_strategy_choice,
                "gain_report_vs_babbling": utility_report - utility_babbling,
                "gain_best_strategy_choice_vs_full": utility_best_strategy_choice - utility_full,
            }
        )
    return rows


def _dataset_split_seed(dataset_name: str, base_seed: int) -> int:
    if dataset_name in DATASET_ORDER:
        return base_seed + DATASET_ORDER.index(dataset_name) * 100000
    return base_seed


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    return (
        raw.groupby(["dataset", "model"], as_index=False)
        .agg(
            repeats=("repetition", "count"),
            param_dim=("param_dim", "first"),
            weight_distance_mean=("weight_distance_to_first", "mean"),
            weight_distance_std=("weight_distance_to_first", "std"),
            weight_distance_max=("weight_distance_to_first", "max"),
            utility_full_mean=("utility_full_revelation", "mean"),
            utility_full_std=("utility_full_revelation", "std"),
            utility_babbling_mean=("utility_babbling", "mean"),
            utility_babbling_std=("utility_babbling", "std"),
            utility_report_mean=("utility_report", "mean"),
            utility_report_std=("utility_report", "std"),
            utility_report_min=("utility_report", "min"),
            utility_report_max=("utility_report", "max"),
            utility_best_report_or_non_strategic_mean=("utility_best_report_or_non_strategic", "mean"),
            utility_best_report_or_non_strategic_std=("utility_best_report_or_non_strategic", "std"),
            time_train_mean=("time_train", "mean"),
            time_train_std=("time_train", "std"),
            time_report_mean=("time_report", "mean"),
            time_report_std=("time_report", "std"),
            time_total_mean=("time_total", "mean"),
            time_total_std=("time_total", "std"),
            gain_report_vs_babbling_mean=("gain_report_vs_babbling", "mean"),
            gain_report_vs_babbling_std=("gain_report_vs_babbling", "std"),
            gain_best_strategy_choice_vs_full_mean=("gain_best_strategy_choice_vs_full", "mean"),
            gain_best_strategy_choice_vs_full_std=("gain_best_strategy_choice_vs_full", "std"),
            report_win_rate=("gain_report_vs_babbling", lambda values: float((values > 0).mean())),
            best_strategy_choice_win_vs_full_rate=(
                "gain_best_strategy_choice_vs_full",
                lambda values: float((values > 0).mean()),
            ),
        )
        .sort_values(["dataset", "model"])
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["credit_approval"])
    parser.add_argument("--model", choices=["linear_svm", "torch_mlp"], default="linear_svm")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--support-size", type=int, default=50)
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument("--learner-seed-start", type=int, default=10000)
    parser.add_argument("--bias-scale", type=float, default=0.05)
    parser.add_argument("--bias-seed", type=int, default=777)
    parser.add_argument(
        "--paper-run-dir",
        type=Path,
        default=ROOT / "data" / "results" / "noiseless" / "bias_sweep_abs005_support50_svm_mlp",
    )
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    output_dir = args.output_dir or (
        ROOT / "data" / "results" / "noiseless" / "training_randomness" / args.model
    )
    config = ExperimentConfig(
        models=(args.model,),
        priors=("real_world_prior",),
        use_pca=False,
        bias_mode="absolute",
        bias_scale=args.bias_scale,
        empirical_prior_samples=100,
        empirical_support_sizes=(args.support_size,),
        output_formats=("csv",),
        plot_formats=(),
        show_progress=False,
    )

    all_rows: list[dict[str, object]] = []
    for dataset_name in args.datasets:
        rows = _evaluate_dataset(
            dataset_name,
            model_name=args.model,
            repeats=args.repeats,
            support_size=args.support_size,
            split_seed=_dataset_split_seed(dataset_name, args.split_seed),
            learner_seed_start=args.learner_seed_start,
            bias_scale=args.bias_scale,
            bias_seed=args.bias_seed,
            config=config,
            paper_run_dir=args.paper_run_dir,
            cache_dir=args.cache_dir,
        )
        all_rows.extend(rows)
        print(f"Finished {dataset_name}: {len(rows)} learner-seed repetitions")

    raw = pd.DataFrame(all_rows)
    raw_path = output_dir / "training_randomness_raw.csv"
    summary_path = output_dir / "training_randomness_summary.csv"
    if raw_path.exists():
        existing = pd.read_csv(raw_path)
        replacement_keys = raw[["dataset", "model"]].drop_duplicates()
        keep = existing.merge(
            replacement_keys.assign(_replace=True),
            on=["dataset", "model"],
            how="left",
        )
        existing = keep[keep["_replace"].isna()].drop(columns=["_replace"])
        raw = pd.concat([existing, raw], ignore_index=True)
    summary = _summarize(raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Saved raw rows to {raw_path.relative_to(ROOT)}")
    print(f"Saved summary to {summary_path.relative_to(ROOT)}")
    print()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
