from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from learning_w_coi.data import (
    DatasetBundle,
    DatasetSpec,
    build_preprocessor,
    encode_classification_targets,
    load_dataset,
    transform_features,
)
from learning_w_coi.experiments.models import LinearSVCWeightExtractor, TorchMLPWeightExtractor
from learning_w_coi.experiments.plotting import save_runtime_plots
from learning_w_coi.experiments.types import ExperimentConfig, WeightExtractor
from learning_w_coi.priors import decompose_weight, factorized_gaussian_report, factorized_uniform_report


def _normalize_dataset_specs(datasets: tuple[str | DatasetSpec, ...]) -> list[DatasetSpec]:
    specs: list[DatasetSpec] = []
    for item in datasets:
        if isinstance(item, DatasetSpec):
            specs.append(item)
        else:
            specs.append(DatasetSpec(name=str(item)))
    return specs


def _sample_random_bias(
    rng: np.random.Generator,
    dim: int,
    bias_norm: float,
) -> np.ndarray:
    vector = rng.normal(size=dim)
    vector_norm = np.linalg.norm(vector)
    if vector_norm == 0:
        vector[0] = 1.0
        vector_norm = 1.0
    return bias_norm * vector / vector_norm


def _resolve_pca_dims(config_dims: tuple[int, ...] | None, max_dim: int) -> list[int]:
    if config_dims is None:
        dims = [2, 4, 8, 16, max_dim]
    else:
        dims = list(config_dims)

    valid_dims = sorted({dim for dim in dims if 1 <= dim <= max_dim})
    if not valid_dims:
        raise ValueError(f"No valid PCA dimensions remain after filtering for max_dim={max_dim}.")
    return valid_dims


def _estimate_max_pca_dim(dataset: DatasetBundle) -> int:
    preprocessor = build_preprocessor(dataset.X)
    transformed = preprocessor.fit_transform(dataset.X)
    n_samples = len(dataset.X)
    n_features = np.asarray(transformed).shape[1]
    return min(n_samples - 1, n_features)


def _make_extractor(
    model_name: str,
    *,
    config: ExperimentConfig,
    input_dim: int,
    output_dim: int,
    random_state: int,
) -> WeightExtractor:
    if model_name == "linear_svm":
        return LinearSVCWeightExtractor(
            c=config.svm_c,
            max_iter=config.svm_max_iter,
            random_state=random_state,
        )
    if model_name == "torch_mlp":
        return TorchMLPWeightExtractor(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=config.mlp_hidden_dim,
            batch_size=config.mlp_batch_size,
            learning_rate=config.mlp_learning_rate,
            max_epochs=config.mlp_max_epochs,
            validation_fraction=config.mlp_validation_fraction,
            early_stopping_patience=config.mlp_early_stopping_patience,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def _evaluate_prior(
    prior_name: str,
    *,
    weight_vector: np.ndarray,
    bias_vector: np.ndarray,
    support: tuple[float, float],
    s_sigma: float,
    config: ExperimentConfig,
    random_state: int,
) -> tuple[dict[str, float], float]:
    start = time.perf_counter()
    if prior_name == "uniform":
        report = factorized_uniform_report(
            weight_vector,
            bias_vector,
            s_min=support[0],
            s_max=support[1],
        )
        residual_max = float("nan")
    elif prior_name == "truncated_gaussian":
        report = factorized_gaussian_report(
            weight_vector,
            bias_vector,
            s_mu=0.0,
            s_sigma=s_sigma,
            support=support,
            max_intervals=config.max_intervals,
            tol=config.solver_tol,
            n_restarts=config.solver_restarts,
            random_seed=random_state,
        )
        residual_max = float(report.residual_max)
    else:
        raise ValueError(f"Unsupported prior: {prior_name}")

    elapsed = time.perf_counter() - start
    metrics = {
        "beta": float(report.beta),
        "s_true": float(report.s),
        "n_intervals": int(report.n_intervals if hasattr(report, "n_intervals") else len(report.cutpoints) - 1),
        "report_index": int(report.report_index),
        "residual_max": residual_max,
    }
    return metrics, elapsed


def _make_prior_parameters(
    weight_vector: np.ndarray,
    *,
    bias_vector: np.ndarray,
    config: ExperimentConfig,
) -> tuple[tuple[float, float], float, float]:
    s_true, _, _, _ = decompose_weight(weight_vector, bias_vector)
    scale = max(float(np.std(weight_vector)), abs(s_true), 1.0)
    s_sigma = config.prior_sigma_scale * scale
    radius = max(config.support_radius * s_sigma, abs(s_true) + 1e-6)
    support = (-radius, radius)
    return support, s_sigma, s_true


def _run_single_trial(
    dataset: DatasetBundle,
    *,
    model_name: str,
    pca_dim: int,
    run_index: int,
    config: ExperimentConfig,
    rng: np.random.Generator,
    random_state: int,
) -> list[dict[str, object]]:
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=config.test_size,
        stratify=dataset.y,
        random_state=random_state,
    )

    preprocess_start = time.perf_counter()
    preprocessor = build_preprocessor(X_train)
    X_train_dense, X_test_dense = transform_features(preprocessor, X_train, X_test)
    pca = PCA(n_components=pca_dim, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_dense)
    X_test_pca = pca.transform(X_test_dense)
    _, y_train_encoded, y_test_encoded = encode_classification_targets(y_train, y_test)
    time_preprocess = time.perf_counter() - preprocess_start

    extractor = _make_extractor(
        model_name,
        config=config,
        input_dim=X_train_pca.shape[1],
        output_dim=int(len(np.unique(y_train_encoded))),
        random_state=random_state,
    )

    train_start = time.perf_counter()
    extractor.fit(X_train_pca, y_train_encoded)
    time_train = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    predictions = extractor.predict(X_test_pca)
    accuracy = float(accuracy_score(y_test_encoded, predictions))
    time_eval = time.perf_counter() - eval_start

    weight_vector = extractor.extract_weights()
    weight_norm = float(np.linalg.norm(weight_vector))
    if config.bias_mode == "relative_to_weight":
        bias_norm = config.bias_scale * max(weight_norm, 1e-12)
    elif config.bias_mode == "absolute":
        bias_norm = config.bias_scale
    else:
        raise ValueError("bias_mode must be 'relative_to_weight' or 'absolute'.")

    bias_vector = _sample_random_bias(rng, len(weight_vector), bias_norm=bias_norm)
    support, s_sigma, s_true = _make_prior_parameters(
        weight_vector,
        bias_vector=bias_vector,
        config=config,
    )

    rows: list[dict[str, object]] = []
    for prior_name in config.priors:
        prior_metrics, time_report = _evaluate_prior(
            prior_name,
            weight_vector=weight_vector,
            bias_vector=bias_vector,
            support=support,
            s_sigma=s_sigma,
            config=config,
            random_state=random_state,
        )
        rows.append(
            {
                "dataset": dataset.dataset_name,
                "model": model_name,
                "prior": prior_name,
                "pca_dim": pca_dim,
                "run": run_index,
                "time_total": time_preprocess + time_train + time_eval + time_report,
                "time_preprocess": time_preprocess,
                "time_train": time_train,
                "time_eval": time_eval,
                "time_report": time_report,
                "accuracy": accuracy,
                "param_dim": int(len(weight_vector)),
                "weight_norm": weight_norm,
                "bias_norm": float(np.linalg.norm(bias_vector)),
                "beta": prior_metrics["beta"],
                "s_true": s_true,
                "n_intervals": prior_metrics["n_intervals"],
                "report_index": prior_metrics["report_index"],
                "residual_max": prior_metrics["residual_max"],
                "support_lo": support[0],
                "support_hi": support[1],
                "source": dataset.metadata.get("source"),
            }
        )

    return rows


def _summarize_results(raw_results: pd.DataFrame) -> pd.DataFrame:
    return (
        raw_results.groupby(["dataset", "model", "prior", "pca_dim"])
        .agg(
            time_total_mean=("time_total", "mean"),
            time_total_std=("time_total", "std"),
            time_preprocess_mean=("time_preprocess", "mean"),
            time_preprocess_std=("time_preprocess", "std"),
            time_train_mean=("time_train", "mean"),
            time_train_std=("time_train", "std"),
            time_report_mean=("time_report", "mean"),
            time_report_std=("time_report", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            param_dim_mean=("param_dim", "mean"),
            bias_norm_mean=("bias_norm", "mean"),
            intervals_mean=("n_intervals", "mean"),
            residual_max_mean=("residual_max", "mean"),
            residual_max_max=("residual_max", "max"),
        )
        .reset_index()
    )


def write_benchmark_outputs(
    raw_results: pd.DataFrame,
    summary_results: pd.DataFrame,
    *,
    config: ExperimentConfig,
) -> dict[str, object]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written_files: list[Path] = []
    for fmt in config.output_formats:
        raw_path = output_dir / f"benchmark_raw.{fmt}"
        summary_path = output_dir / f"benchmark_summary.{fmt}"

        if fmt == "csv":
            raw_results.to_csv(raw_path, index=False)
            summary_results.to_csv(summary_path, index=False)
        elif fmt == "parquet":
            raw_results.to_parquet(raw_path, index=False)
            summary_results.to_parquet(summary_path, index=False)
        else:
            raise ValueError(f"Unsupported output format: {fmt}")

        written_files.extend([raw_path, summary_path])

    plot_files = save_runtime_plots(summary_results, output_dir, config.plot_formats)
    return {"data_files": written_files, "plot_files": plot_files}


def run_benchmark(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = _normalize_dataset_specs(config.datasets)
    rng = np.random.default_rng(config.seed)
    rows: list[dict[str, object]] = []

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
        max_dim = _estimate_max_pca_dim(dataset)
        pca_dims = _resolve_pca_dims(config.pca_dims, max_dim)

        for model_index, model_name in enumerate(config.models):
            for pca_dim in pca_dims:
                for run_index in range(config.k_runs):
                    random_state = (
                        config.seed
                        + dataset_index * 100000
                        + model_index * 10000
                        + pca_dim * 100
                        + run_index
                    )
                    rows.extend(
                        _run_single_trial(
                            dataset,
                            model_name=model_name,
                            pca_dim=pca_dim,
                            run_index=run_index,
                            config=config,
                            rng=rng,
                            random_state=random_state,
                        )
                    )

    raw_results = pd.DataFrame(rows)
    summary_results = _summarize_results(raw_results)
    return raw_results, summary_results
