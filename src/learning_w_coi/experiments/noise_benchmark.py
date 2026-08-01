from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from learning_w_coi.data import (
    DatasetSpec,
    build_preprocessor,
    encode_classification_targets,
    load_dataset,
    transform_features,
)
from learning_w_coi.experiments.benchmark import (
    _estimate_empirical_weight_bank,
    _log_progress,
    _make_extractor,
    _normalize_dataset_specs,
    _sample_random_bias,
)
from learning_w_coi.experiments.output import (
    prepare_run_output_dir,
    write_run_metadata,
)
from learning_w_coi.experiments.plotting import safe_path_part, save_noise_plots
from learning_w_coi.priors.geometry import decompose_weight
from learning_w_coi.priors.noisy import (
    compress_scalar_prior_quantiles,
    normalize_scalar_support,
    solve_noisy_gaussian_scalar,
)


LOGGER = logging.getLogger(__name__)


@dataclass
class NoiseBenchmarkConfig:
    datasets: tuple[str | DatasetSpec, ...] = ("credit_approval", "adult", "prosper", "bar_pass_prediction")
    model: str = "linear_svm"
    k_runs: int = 3
    run_index_offset: int = 0
    test_size: float = 0.25
    seed: int = 123
    cache_dir: str | Path = "data/raw"
    output_dir: str | Path = "data/noise_results"
    run_id: str | None = None
    prior_bank_dir: str | Path = "data/prior_banks"
    reuse_prior_banks: bool = True
    save_prior_banks: bool = True
    bias_scale: float = 0.05
    bias_mode: str = "relative_to_weight"
    noise_prior_types: tuple[str, ...] = ("empirical",)
    empirical_prior_samples: int = 25
    compressed_support: int = 10
    compressed_supports: tuple[int, ...] | None = None
    noise_sigmas: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2)
    solver_restarts: int = 10
    restart_until_timeout: bool = False
    solver_feasibility_tol: float = 1e-4
    solver_timeout_seconds: float | None = None
    quadrature_points: int = 41
    svm_c: float | None = None
    svm_max_iter: int | None = None
    mlp_hidden_dim: int = 32
    mlp_batch_size: int = 64
    mlp_learning_rate: float = 1e-3
    mlp_max_epochs: int = 100
    mlp_validation_fraction: float = 0.1
    mlp_early_stopping_patience: int = 10
    output_formats: tuple[str, ...] = ("csv",)
    show_progress: bool = True
    extra_metadata: dict[str, object] = field(default_factory=dict)


def _posterior_weight(posterior_s: float, b_hat: np.ndarray, z: np.ndarray) -> np.ndarray:
    return posterior_s * b_hat + z


def _accuracy_for_weight(extractor, X_test: np.ndarray, y_test: np.ndarray, weight: np.ndarray) -> float:
    predictions = extractor.predict_with_weights(X_test, weight)
    return float(accuracy_score(y_test, predictions))


def _prediction_shift_metrics(
    *,
    reference_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    classes: np.ndarray,
    prefix: str,
) -> dict[str, float | int]:
    reference = np.asarray(reference_predictions)
    candidate = np.asarray(candidate_predictions)
    changed = candidate != reference
    metrics: dict[str, float | int] = {
        f"{prefix}_prediction_changed_count": int(np.sum(changed)),
        f"{prefix}_prediction_changed_rate": float(np.mean(changed)) if len(changed) else 0.0,
    }
    if len(classes) == 2:
        positive_label = classes[-1]
        metrics[f"{prefix}_positive_prediction_rate"] = float(np.mean(candidate == positive_label))
    else:
        metrics[f"{prefix}_positive_prediction_rate"] = float("nan")
    return metrics


def _prediction_shift_row_metrics(
    *,
    reference_test_predictions: np.ndarray,
    candidate_test_predictions: np.ndarray,
    reference_train_predictions: np.ndarray,
    candidate_train_predictions: np.ndarray,
    classes: np.ndarray,
) -> dict[str, float | int]:
    return {
        **_prediction_shift_metrics(
            reference_predictions=reference_test_predictions,
            candidate_predictions=candidate_test_predictions,
            classes=classes,
            prefix="test",
        ),
        **_prediction_shift_metrics(
            reference_predictions=reference_train_predictions,
            candidate_predictions=candidate_train_predictions,
            classes=classes,
            prefix="train",
        ),
    }


def _compressed_support_grid(config: NoiseBenchmarkConfig) -> tuple[int, ...]:
    raw_supports = config.compressed_supports if config.compressed_supports else (config.compressed_support,)
    supports = tuple(dict.fromkeys(int(value) for value in raw_supports))
    if not supports:
        raise ValueError("At least one compressed support size is required.")
    if any(value < 2 for value in supports):
        raise ValueError("All compressed support sizes must be at least 2.")
    return supports


def _utility_raw(
    *,
    posterior_s: float,
    s_true: float,
    beta: float,
) -> float:
    return -float((posterior_s - (s_true + beta)) ** 2)


def _synthetic_scalar_prior(
    *,
    s_true: float,
    beta: float,
    n_support: int,
    prior_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    if n_support < 2:
        raise ValueError("n_support must be at least 2.")

    spread = max(4.0 * abs(beta), 0.25 * max(abs(s_true), 1.0), 1e-3)
    if prior_type in {"finite_uniform", "continuous_uniform"}:
        support = np.linspace(s_true - spread, s_true + spread, n_support)
        probs = np.full(n_support, 1.0 / n_support)
        return support, probs

    if prior_type in {"finite_gaussian", "continuous_gaussian"}:
        quantiles = (np.arange(n_support, dtype=float) + 0.5) / n_support
        support = s_true + spread * norm.ppf(quantiles)
        probs = np.full(n_support, 1.0 / n_support)
        return support, probs

    raise ValueError(f"Unsupported noise prior type: {prior_type}")


def _prepare_scalar_prior(
    *,
    prior_type: str,
    empirical_bank: np.ndarray | None,
    b_hat: np.ndarray,
    s_true: float,
    beta: float,
    compressed_support: int,
    config: NoiseBenchmarkConfig,
) -> tuple[np.ndarray, np.ndarray, int, int, int, float]:
    support_start = time.perf_counter()
    if prior_type == "empirical":
        if empirical_bank is None:
            raise ValueError("empirical noise prior requires an empirical weight bank.")
        support_source_dim = int(empirical_bank.shape[1])
        s_bank = empirical_bank @ b_hat
        support_raw, probs = compress_scalar_prior_quantiles(
            s_bank,
            max_support=compressed_support,
        )
        time_support_prepare = time.perf_counter() - support_start
        return (
            support_raw,
            probs,
            int(len(empirical_bank)),
            int(len(support_raw)),
            support_source_dim,
            time_support_prepare,
        )

    support_raw, probs = _synthetic_scalar_prior(
        s_true=s_true,
        beta=beta,
        n_support=compressed_support,
        prior_type=prior_type,
    )
    time_support_prepare = time.perf_counter() - support_start
    return support_raw, probs, 0, int(len(support_raw)), 1, time_support_prepare


def _run_single_noise_trial(
    dataset_name: str,
    dataset,
    *,
    run_index: int,
    config: NoiseBenchmarkConfig,
    rng: np.random.Generator,
    random_state: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    trial_label = f"{dataset_name}/{config.model}/full/run={run_index}"
    _log_progress(config.show_progress, "Starting noise trial %s", trial_label)

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=config.test_size,
        stratify=dataset.y,
        random_state=random_state,
    )

    preprocess_start = time.perf_counter()
    preprocessor = build_preprocessor(X_train)
    X_train_array, X_test_array = transform_features(preprocessor, X_train, X_test)
    _, y_train_encoded, y_test_encoded = encode_classification_targets(y_train, y_test)
    classes_encoded = np.asarray(np.unique(y_train_encoded))
    time_preprocess = time.perf_counter() - preprocess_start

    extractor = _make_extractor(
        config.model,
        config=config,
        input_dim=X_train_array.shape[1],
        output_dim=int(len(np.unique(y_train_encoded))),
        random_state=random_state,
    )

    train_start = time.perf_counter()
    extractor.fit(X_train_array, y_train_encoded)
    time_train = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    true_predictions = extractor.predict(X_test_array)
    true_train_predictions = extractor.predict(X_train_array)
    accuracy_true = float(accuracy_score(y_test_encoded, true_predictions))
    train_accuracy_true = float(accuracy_score(y_train_encoded, true_train_predictions))
    time_eval = time.perf_counter() - eval_start

    w_true = extractor.extract_weights()
    weight_norm = float(np.linalg.norm(w_true))
    if config.bias_mode == "relative_to_weight":
        bias_norm = config.bias_scale * max(weight_norm, 1e-12)
    elif config.bias_mode == "absolute":
        bias_norm = config.bias_scale
    else:
        raise ValueError("bias_mode must be 'relative_to_weight' or 'absolute'.")

    bias_vector = _sample_random_bias(rng, len(w_true), bias_norm=bias_norm)
    s_true, z_true, b_hat, beta = decompose_weight(w_true, bias_vector)

    utility_full = -float(beta**2)

    empirical_bank = None
    empirical_time_prior_estimate = 0.0
    prior_bank_path: Path | None = None
    prior_bank_cache_hit = False
    if "empirical" in config.noise_prior_types:
        prior_bank_random_state = random_state + 50000
        empirical_bank, empirical_time_prior_estimate, prior_bank_path, prior_bank_cache_hit = _estimate_empirical_weight_bank(
            base_weight_vector=w_true,
            model_name=config.model,
            X_train=X_train_array,
            y_train=y_train_encoded,
            config=config,
            random_state=prior_bank_random_state,
            progress_label=trial_label,
            cache_metadata={
                "experiment_type": "noise",
                "dataset": dataset_name,
                "run": int(run_index),
                "representation": "full",
                "pca_dim": 0,
                "requested_pca_dim": 0,
            },
        )

    prior_bank_files = [prior_bank_path] if prior_bank_path is not None else []

    base = {
        "dataset": dataset_name,
        "model": config.model,
        "run": run_index,
        "feature_dim": int(X_train_array.shape[1]),
        "param_dim": int(len(w_true)),
        "classes": int(len(np.unique(y_train_encoded))),
        "bias_norm": float(np.linalg.norm(bias_vector)),
        "beta": float(beta),
        "s_true": float(s_true),
        "time_preprocess": time_preprocess,
        "time_train": time_train,
        "time_eval": time_eval,
        "accuracy_true": accuracy_true,
        "train_accuracy_true": train_accuracy_true,
        "utility_full_revelation": utility_full,
        "source": dataset.metadata.get("source"),
        "prior_bank_cache_hit": bool(prior_bank_cache_hit),
        "prior_bank_path": str(prior_bank_path) if prior_bank_path is not None else "",
    }

    rows: list[dict[str, object]] = []
    support_grid = _compressed_support_grid(config)
    for prior_type in config.noise_prior_types:
        for requested_compressed_support in support_grid:
            (
                support_raw,
                probs,
                empirical_samples,
                compressed_support,
                support_source_dim,
                time_support_prepare,
            ) = _prepare_scalar_prior(
                prior_type=prior_type,
                empirical_bank=empirical_bank,
                b_hat=b_hat,
                s_true=s_true,
                beta=beta,
                compressed_support=requested_compressed_support,
                config=config,
            )
            support_unit, support_lo, support_scale = normalize_scalar_support(support_raw)
            beta_unit = beta / support_scale
            s_true_unit = (s_true - support_lo) / support_scale
            support_index = int(np.argmin(np.abs(support_unit - s_true_unit)))
            time_prior_estimate = empirical_time_prior_estimate if prior_type == "empirical" else 0.0
            time_prior_total = time_prior_estimate + time_support_prepare

            prior_mean_raw = float(np.dot(probs, support_raw))
            babbling_weight = _posterior_weight(prior_mean_raw, b_hat, z_true)
            babbling_predictions = extractor.predict_with_weights(X_test_array, babbling_weight)
            babbling_train_predictions = extractor.predict_with_weights(X_train_array, babbling_weight)
            accuracy_babbling = float(accuracy_score(y_test_encoded, babbling_predictions))
            train_accuracy_babbling = float(accuracy_score(y_train_encoded, babbling_train_predictions))
            utility_babbling = _utility_raw(posterior_s=prior_mean_raw, s_true=s_true, beta=beta)
            expected_utility_babbling = -float(np.dot(probs, (prior_mean_raw - (support_raw + beta)) ** 2))
            babbling_shift_metrics = _prediction_shift_row_metrics(
                reference_test_predictions=true_predictions,
                candidate_test_predictions=babbling_predictions,
                reference_train_predictions=true_train_predictions,
                candidate_train_predictions=babbling_train_predictions,
                classes=classes_encoded,
            )
            full_shift_metrics = _prediction_shift_row_metrics(
                reference_test_predictions=true_predictions,
                candidate_test_predictions=true_predictions,
                reference_train_predictions=true_train_predictions,
                candidate_train_predictions=true_train_predictions,
                classes=classes_encoded,
            )

            prior_base = {
                **base,
                "prior_type": prior_type,
                "requested_compressed_support": requested_compressed_support,
                "empirical_prior_samples": empirical_samples,
                "compressed_support": compressed_support,
                "support_source_dim": support_source_dim,
                "time_prior_estimate": time_prior_estimate,
                "time_support_prepare": time_support_prepare,
                "time_prior_total": time_prior_total,
            }

            for sigma in config.noise_sigmas:
                rows.append(
                    {
                        **prior_base,
                        "noise_sigma": float(sigma),
                        "outcome": "full_revelation",
                        "accuracy": accuracy_true,
                        "accuracy_loss": 0.0,
                        "train_accuracy": train_accuracy_true,
                        "train_accuracy_loss": 0.0,
                        **full_shift_metrics,
                        "utility": utility_full,
                        "utility_loss_vs_full": 0.0,
                        "expected_utility": utility_full,
                        "expected_utility_loss_vs_full": 0.0,
                        "posterior_s": float(s_true),
                        "time_solver": 0.0,
                        "paper_time": time_train,
                        "solver_success": True,
                        "solver_timed_out": False,
                        "solver_attempts": 0,
                        "restart_passes": 0,
                        "restart_until_timeout": bool(config.restart_until_timeout),
                        "verified_candidates": 0,
                        "foc_residual_max": 0.0,
                        "best_response_violation": 0.0,
                        "report_value_unit": float(s_true_unit),
                        "expected_posterior_unit": float(s_true_unit),
                    }
                )
                rows.append(
                    {
                        **prior_base,
                        "noise_sigma": float(sigma),
                        "outcome": "babbling",
                        "accuracy": accuracy_babbling,
                        "accuracy_loss": accuracy_true - accuracy_babbling,
                        "train_accuracy": train_accuracy_babbling,
                        "train_accuracy_loss": train_accuracy_true - train_accuracy_babbling,
                        **babbling_shift_metrics,
                        "utility": utility_babbling,
                        "utility_loss_vs_full": utility_full - utility_babbling,
                        "expected_utility": expected_utility_babbling,
                        "expected_utility_loss_vs_full": utility_full - expected_utility_babbling,
                        "posterior_s": prior_mean_raw,
                        "time_solver": 0.0,
                        "paper_time": time_train + time_support_prepare,
                        "solver_success": True,
                        "solver_timed_out": False,
                        "solver_attempts": 0,
                        "restart_passes": 0,
                        "restart_until_timeout": bool(config.restart_until_timeout),
                        "verified_candidates": 0,
                        "foc_residual_max": 0.0,
                        "best_response_violation": 0.0,
                        "report_value_unit": float(np.dot(probs, support_unit)),
                        "expected_posterior_unit": float(np.dot(probs, support_unit)),
                    }
                )

                solver_start = time.perf_counter()
                solution = solve_noisy_gaussian_scalar(
                    support_unit,
                    probs,
                    beta=beta_unit,
                    sigma=float(sigma),
                    solver_restarts=config.solver_restarts,
                    quadrature_points=config.quadrature_points,
                    feasibility_tol=config.solver_feasibility_tol,
                    random_seed=random_state + requested_compressed_support * 100000 + int(10000 * sigma),
                    max_seconds=config.solver_timeout_seconds,
                    restart_until_timeout=config.restart_until_timeout,
                )
                time_solver = time.perf_counter() - solver_start
                posterior_unit = float(solution.expected_posteriors[support_index])
                posterior_raw = support_lo + support_scale * posterior_unit
                report_weight = _posterior_weight(posterior_raw, b_hat, z_true)
                report_predictions = extractor.predict_with_weights(X_test_array, report_weight)
                report_train_predictions = extractor.predict_with_weights(X_train_array, report_weight)
                accuracy_report = float(accuracy_score(y_test_encoded, report_predictions))
                train_accuracy_report = float(accuracy_score(y_train_encoded, report_train_predictions))
                utility_report = float(support_scale**2 * solution.utilities[support_index])
                expected_utility_report = float(support_scale**2 * solution.objective)
                report_shift_metrics = _prediction_shift_row_metrics(
                    reference_test_predictions=true_predictions,
                    candidate_test_predictions=report_predictions,
                    reference_train_predictions=true_train_predictions,
                    candidate_train_predictions=report_train_predictions,
                    classes=classes_encoded,
                )
                rows.append(
                    {
                        **prior_base,
                        "noise_sigma": float(sigma),
                        "outcome": "noisy_report",
                        "accuracy": accuracy_report,
                        "accuracy_loss": accuracy_true - accuracy_report,
                        "train_accuracy": train_accuracy_report,
                        "train_accuracy_loss": train_accuracy_true - train_accuracy_report,
                        **report_shift_metrics,
                        "utility": utility_report,
                        "utility_loss_vs_full": utility_full - utility_report,
                        "expected_utility": expected_utility_report,
                        "expected_utility_loss_vs_full": utility_full - expected_utility_report,
                        "posterior_s": posterior_raw,
                        "time_solver": time_solver,
                        "paper_time": time_train + time_support_prepare + time_solver,
                        "solver_success": bool(solution.solver_success),
                        "solver_timed_out": bool(solution.timed_out),
                        "solver_attempts": int(solution.solver_attempts),
                        "restart_passes": int(solution.restart_passes),
                        "restart_until_timeout": bool(solution.restart_until_timeout),
                        "verified_candidates": int(solution.verified_candidates),
                        "foc_residual_max": float(solution.foc_residual_max),
                        "best_response_violation": float(solution.best_response_violation),
                        "report_value_unit": float(solution.reports[support_index]),
                        "expected_posterior_unit": posterior_unit,
                    }
                )

    _log_progress(config.show_progress, "Finished noise trial %s", trial_label)
    return rows, prior_bank_files


def _summarize_noise_results(raw_results: pd.DataFrame) -> pd.DataFrame:
    return (
        raw_results.groupby(
            ["dataset", "model", "prior_type", "requested_compressed_support", "noise_sigma", "outcome"]
        )
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            accuracy_loss_mean=("accuracy_loss", "mean"),
            accuracy_loss_std=("accuracy_loss", "std"),
            train_accuracy_mean=("train_accuracy", "mean"),
            train_accuracy_std=("train_accuracy", "std"),
            train_accuracy_loss_mean=("train_accuracy_loss", "mean"),
            train_accuracy_loss_std=("train_accuracy_loss", "std"),
            test_prediction_changed_count_mean=("test_prediction_changed_count", "mean"),
            test_prediction_changed_count_std=("test_prediction_changed_count", "std"),
            test_prediction_changed_rate_mean=("test_prediction_changed_rate", "mean"),
            test_prediction_changed_rate_std=("test_prediction_changed_rate", "std"),
            train_prediction_changed_count_mean=("train_prediction_changed_count", "mean"),
            train_prediction_changed_count_std=("train_prediction_changed_count", "std"),
            train_prediction_changed_rate_mean=("train_prediction_changed_rate", "mean"),
            train_prediction_changed_rate_std=("train_prediction_changed_rate", "std"),
            test_positive_prediction_rate_mean=("test_positive_prediction_rate", "mean"),
            test_positive_prediction_rate_std=("test_positive_prediction_rate", "std"),
            train_positive_prediction_rate_mean=("train_positive_prediction_rate", "mean"),
            train_positive_prediction_rate_std=("train_positive_prediction_rate", "std"),
            utility_mean=("utility", "mean"),
            utility_std=("utility", "std"),
            utility_loss_vs_full_mean=("utility_loss_vs_full", "mean"),
            utility_loss_vs_full_std=("utility_loss_vs_full", "std"),
            expected_utility_mean=("expected_utility", "mean"),
            expected_utility_std=("expected_utility", "std"),
            expected_utility_loss_vs_full_mean=("expected_utility_loss_vs_full", "mean"),
            expected_utility_loss_vs_full_std=("expected_utility_loss_vs_full", "std"),
            time_solver_mean=("time_solver", "mean"),
            time_solver_std=("time_solver", "std"),
            paper_time_mean=("paper_time", "mean"),
            paper_time_std=("paper_time", "std"),
            time_prior_estimate_mean=("time_prior_estimate", "mean"),
            prior_bank_cache_hit_rate=("prior_bank_cache_hit", "mean"),
            time_support_prepare_mean=("time_support_prepare", "mean"),
            time_prior_total_mean=("time_prior_total", "mean"),
            param_dim_mean=("param_dim", "mean"),
            feature_dim_mean=("feature_dim", "mean"),
            compressed_support_mean=("compressed_support", "mean"),
            support_source_dim_mean=("support_source_dim", "mean"),
            solver_success_rate=("solver_success", "mean"),
            solver_timed_out_rate=("solver_timed_out", "mean"),
            restart_passes_mean=("restart_passes", "mean"),
            verified_candidates_mean=("verified_candidates", "mean"),
            foc_residual_max_mean=("foc_residual_max", "mean"),
            best_response_violation_mean=("best_response_violation", "mean"),
        )
        .reset_index()
    )


def write_noise_benchmark_outputs(
    raw_results: pd.DataFrame,
    summary_results: pd.DataFrame,
    *,
    config: NoiseBenchmarkConfig,
) -> dict[str, list[Path]]:
    run_dir = prepare_run_output_dir(
        config.output_dir,
        experiment_type="noise",
        run_id=config.run_id,
    )

    written: list[Path] = []
    for dataset, raw_frame in raw_results.groupby("dataset"):
        dataset_dir = run_dir / safe_path_part(dataset) / safe_path_part(config.model)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        summary_frame = summary_results[summary_results["dataset"] == dataset]
        for fmt in config.output_formats:
            raw_path = dataset_dir / f"noise_raw.{fmt}"
            summary_path = dataset_dir / f"noise_summary.{fmt}"
            if fmt == "csv":
                raw_frame.to_csv(raw_path, index=False)
                summary_frame.to_csv(summary_path, index=False)
            elif fmt == "parquet":
                raw_frame.to_parquet(raw_path, index=False)
                summary_frame.to_parquet(summary_path, index=False)
            else:
                raise ValueError(f"Unsupported output format: {fmt}")
            written.extend([raw_path, summary_path])
    plot_files = save_noise_plots(summary_results, run_dir / "plots")
    prior_bank_files = sorted({Path(path) for path in raw_results.attrs.get("prior_bank_files", [])})
    metadata_files = write_run_metadata(
        run_dir,
        experiment_type="noise",
        config=config,
        data_files=written,
        plot_files=plot_files,
        external_artifact_files=prior_bank_files,
        extra={
            "raw_rows": len(raw_results),
            "summary_rows": len(summary_results),
            "prior_bank_files": [str(path) for path in prior_bank_files],
        },
    )
    return {
        "run_dir": run_dir,
        "data_files": written,
        "plot_files": plot_files,
        "prior_bank_files": prior_bank_files,
        **metadata_files,
    }


def run_noise_benchmark(config: NoiseBenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = _normalize_dataset_specs(config.datasets)
    rng = np.random.default_rng(config.seed)
    rows: list[dict[str, object]] = []
    prior_bank_files: list[Path] = []

    _log_progress(
        config.show_progress,
        "Starting noise benchmark: datasets=%d model=%s k_runs=%d sigmas=%s",
        len(specs),
        config.model,
        config.k_runs,
        config.noise_sigmas,
    )
    for dataset_index, spec in enumerate(specs):
        dataset = load_dataset(
            name=spec.name if spec.path is None else None,
            path=spec.path,
            target=spec.target,
            task=spec.task,
            cache_dir=config.cache_dir,
        )
        if spec.path is not None:
            dataset.metadata["name"] = spec.name
        _log_progress(
            config.show_progress,
            "Loaded noise dataset %s: samples=%d features=%d classes=%d",
            dataset.dataset_name,
            dataset.X.shape[0],
            dataset.X.shape[1],
            dataset.y.nunique(),
        )
        for local_run_index in range(config.k_runs):
            run_index = config.run_index_offset + local_run_index
            random_state = config.seed + dataset_index * 100000 + run_index
            trial_rows, trial_prior_bank_files = _run_single_noise_trial(
                dataset.dataset_name,
                dataset,
                run_index=run_index,
                config=config,
                rng=rng,
                random_state=random_state,
            )
            rows.extend(trial_rows)
            prior_bank_files.extend(path for path in trial_prior_bank_files if path is not None)
        _log_progress(config.show_progress, "Finished noise dataset %s", dataset.dataset_name)

    raw = pd.DataFrame(rows)
    raw.attrs["prior_bank_files"] = prior_bank_files
    summary = _summarize_noise_results(raw)
    _log_progress(
        config.show_progress,
        "Finished noise benchmark: raw_rows=%d summary_rows=%d",
        len(raw),
        len(summary),
    )
    return raw, summary
