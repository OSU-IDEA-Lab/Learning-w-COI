from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Iterable, TypeVar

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
from learning_w_coi.experiments.models import (
    LinearSVCWeightExtractor,
    SklearnMLPWeightExtractor,
    TorchMLPWeightExtractor,
)
from learning_w_coi.experiments.output import (
    prepare_run_output_dir,
    write_run_metadata,
)
from learning_w_coi.experiments.plotting import safe_path_part, save_runtime_plots
from learning_w_coi.experiments.types import ExperimentConfig, WeightExtractor
from learning_w_coi.priors import (
    decompose_weight,
    factorized_finite_report,
    factorized_gaussian_report,
    factorized_uniform_report,
)


EMPIRICAL_FINITE_PRIOR_NAMES = {"empirical_finite", "real_world_prior", "finite_empirical"}
LOGGER = logging.getLogger(__name__)
T = TypeVar("T")

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - exercised only when tqdm is absent.
    tqdm = None


def _progress(
    iterable: Iterable[T],
    *,
    enabled: bool,
    total: int | None = None,
    desc: str | None = None,
) -> Iterable[T]:
    if enabled and tqdm is not None:
        return tqdm(iterable, total=total, desc=desc, leave=False)
    return iterable


def _log_progress(enabled: bool, message: str, *args: object) -> None:
    if enabled:
        LOGGER.info(message, *args)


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


def _posterior_weight(posterior_s: float, b_hat: np.ndarray, z: np.ndarray) -> np.ndarray:
    return posterior_s * b_hat + z


def _accuracy_for_weight(
    extractor: WeightExtractor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    weight: np.ndarray,
) -> float:
    predictions = extractor.predict_with_weights(X_test, weight)
    return float(accuracy_score(y_test, predictions))


def _utility_raw(
    *,
    posterior_s: float,
    s_true: float,
    beta: float,
) -> float:
    return -float((posterior_s - (s_true + beta)) ** 2)


def _truncated_normal_mean(mu: float, sigma: float, support: tuple[float, float]) -> float:
    lo, hi = support
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    alpha = (lo - mu) / sigma
    gamma = (hi - mu) / sigma
    sqrt_two = np.sqrt(2.0)
    sqrt_two_pi = np.sqrt(2.0 * np.pi)
    cdf_delta = 0.5 * (math.erf(gamma / sqrt_two) - math.erf(alpha / sqrt_two))
    if cdf_delta <= 0:
        return float(mu)
    pdf_alpha = np.exp(-0.5 * alpha * alpha) / sqrt_two_pi
    pdf_gamma = np.exp(-0.5 * gamma * gamma) / sqrt_two_pi
    return float(mu + sigma * (pdf_alpha - pdf_gamma) / cdf_delta)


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
    if model_name == "sklearn_mlp":
        return SklearnMLPWeightExtractor(random_state=random_state)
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


def _is_empirical_finite_prior(prior_name: str) -> bool:
    return prior_name in EMPIRICAL_FINITE_PRIOR_NAMES


def _empirical_support_grid(config: ExperimentConfig) -> tuple[int, ...]:
    config_sizes = getattr(config, "empirical_support_sizes", None)
    raw_sizes = config_sizes if config_sizes else (config.empirical_prior_samples,)
    sizes = tuple(dict.fromkeys(int(value) for value in raw_sizes))
    if not sizes:
        raise ValueError("At least one empirical support size is required.")
    if any(value < 1 for value in sizes):
        raise ValueError("All empirical support sizes must be at least 1.")
    return sizes


def _empirical_bank_target_size(config: ExperimentConfig) -> int:
    return max(int(config.empirical_prior_samples), max(_empirical_support_grid(config)))


def _hash_array(hasher: "hashlib._Hash", array: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(array)
    hasher.update(str(contiguous.shape).encode("utf-8"))
    hasher.update(str(contiguous.dtype).encode("utf-8"))
    hasher.update(contiguous.view(np.uint8))


def _prior_bank_fingerprint(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    base_weight_vector: np.ndarray,
    model_name: str,
    random_state: int,
) -> str:
    hasher = hashlib.blake2b(digest_size=12)
    hasher.update(model_name.encode("utf-8"))
    hasher.update(str(random_state).encode("utf-8"))
    _hash_array(hasher, np.asarray(X_train))
    _hash_array(hasher, np.asarray(y_train))
    _hash_array(hasher, np.asarray(base_weight_vector))
    return hasher.hexdigest()


def _prior_bank_cache_path(
    *,
    config: ExperimentConfig,
    cache_metadata: dict[str, object],
    fingerprint: str,
    target_size: int,
    feature_dim: int,
    param_dim: int,
) -> Path:
    dataset = safe_path_part(cache_metadata.get("dataset", "dataset"))
    model = safe_path_part(cache_metadata.get("model", "model"))
    representation = safe_path_part(cache_metadata.get("representation", "full"))
    run_index = int(cache_metadata.get("run", 0))
    random_state = int(cache_metadata.get("random_state", 0))
    filename = (
        f"run_{run_index:03d}_{representation}"
        f"_seed_{random_state}_samples_{target_size}"
        f"_feat_{feature_dim}_param_{param_dim}_{fingerprint}.npz"
    )
    return Path(config.prior_bank_dir) / "shared" / dataset / model / filename


def _legacy_prior_bank_cache_dirs(
    *,
    config: ExperimentConfig,
    cache_metadata: dict[str, object],
) -> list[Path]:
    dataset = safe_path_part(cache_metadata.get("dataset", "dataset"))
    model = safe_path_part(cache_metadata.get("model", "model"))
    experiment_type = safe_path_part(cache_metadata.get("experiment_type", "standard"))
    legacy_types = [experiment_type]
    for fallback_type in ("standard", "noise"):
        if fallback_type not in legacy_types:
            legacy_types.append(fallback_type)
    return [Path(config.prior_bank_dir) / legacy_type / dataset / model for legacy_type in legacy_types]


def _find_compatible_prior_bank_cache(
    *,
    preferred_path: Path,
    config: ExperimentConfig,
    cache_metadata: dict[str, object],
    target_size: int,
    feature_dim: int,
    param_dim: int,
) -> Path | None:
    candidates: list[Path] = []
    if preferred_path.exists():
        candidates.append(preferred_path)

    representation = safe_path_part(cache_metadata.get("representation", "full"))
    run_index = int(cache_metadata.get("run", 0))
    random_state = int(cache_metadata.get("random_state", 0))
    pattern = (
        f"run_{run_index:03d}_{representation}"
        f"_seed_{random_state}_samples_*"
        f"_feat_{feature_dim}_param_{param_dim}_*.npz"
    )
    search_dirs = [preferred_path.parent, *_legacy_prior_bank_cache_dirs(config=config, cache_metadata=cache_metadata)]
    for directory in dict.fromkeys(search_dirs):
        if directory.exists():
            candidates.extend(sorted(directory.glob(pattern)))

    seen: set[Path] = set()
    compatible: list[tuple[int, Path]] = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            data = np.load(candidate, allow_pickle=False)
            weights = np.asarray(data["weights"], dtype=float)
        except Exception:
            continue
        if weights.ndim == 2 and weights.shape[0] >= target_size and weights.shape[1] == param_dim:
            compatible.append((int(weights.shape[0]), candidate))

    if not compatible:
        return None
    compatible.sort(key=lambda item: (item[0], str(item[1])))
    return compatible[0][1]


def _load_prior_bank_cache(
    path: Path,
    *,
    target_size: int,
    param_dim: int,
    base_weight_vector: np.ndarray | None = None,
) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        weights = np.asarray(data["weights"], dtype=float)
    except Exception:
        return None
    if weights.ndim != 2 or weights.shape[0] < target_size or weights.shape[1] != param_dim:
        return None
    weights = np.array(weights[:target_size], dtype=float, copy=True)
    if base_weight_vector is not None:
        weights[0] = np.asarray(base_weight_vector, dtype=float)
    return weights


def _save_prior_bank_cache(path: Path, weights: np.ndarray, metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        weights=np.asarray(weights, dtype=float),
        metadata=np.array(json.dumps(metadata, sort_keys=True)),
    )


def _stratified_bootstrap_indices(
    y: np.ndarray,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    indices: list[np.ndarray] = []
    for label in np.unique(y):
        label_indices = np.flatnonzero(y == label)
        indices.append(rng.choice(label_indices, size=len(label_indices), replace=True))
    sampled = np.concatenate(indices)
    rng.shuffle(sampled)
    return sampled


def _estimate_empirical_weight_bank(
    *,
    base_weight_vector: np.ndarray,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: ExperimentConfig,
    random_state: int,
    progress_label: str,
    cache_metadata: dict[str, object] | None = None,
) -> tuple[np.ndarray, float, Path | None, bool]:
    start = time.perf_counter()
    target_size = max(1, _empirical_bank_target_size(config))
    param_dim = int(len(base_weight_vector))
    feature_dim = int(X_train.shape[1])
    cache_path: Path | None = None
    cache_metadata = dict(cache_metadata or {})
    cache_metadata.update(
        {
            "model": model_name,
            "target_size": target_size,
            "feature_dim": feature_dim,
            "param_dim": param_dim,
            "random_state": random_state,
        }
    )
    if config.reuse_prior_banks or config.save_prior_banks:
        fingerprint = _prior_bank_fingerprint(
            X_train=X_train,
            y_train=y_train,
            base_weight_vector=base_weight_vector,
            model_name=model_name,
            random_state=random_state,
        )
        cache_metadata["fingerprint"] = fingerprint
        cache_path = _prior_bank_cache_path(
            config=config,
            cache_metadata=cache_metadata,
            fingerprint=fingerprint,
            target_size=target_size,
            feature_dim=feature_dim,
            param_dim=param_dim,
        )
        if config.reuse_prior_banks:
            compatible_cache_path = _find_compatible_prior_bank_cache(
                preferred_path=cache_path,
                config=config,
                cache_metadata=cache_metadata,
                target_size=target_size,
                feature_dim=feature_dim,
                param_dim=param_dim,
            )
            if compatible_cache_path is not None:
                cached_weights = _load_prior_bank_cache(
                    compatible_cache_path,
                    target_size=target_size,
                    param_dim=param_dim,
                    base_weight_vector=base_weight_vector,
                )
            else:
                cached_weights = None
            if cached_weights is not None:
                elapsed = time.perf_counter() - start
                _log_progress(
                    config.show_progress,
                    "Loaded empirical prior bank for %s from %s in %.2fs",
                    progress_label,
                    compatible_cache_path,
                    elapsed,
                )
                return cached_weights, elapsed, compatible_cache_path, True

    weights = [np.asarray(base_weight_vector, dtype=float)]
    rng = np.random.default_rng(random_state)
    attempts = 0
    max_attempts = max(3 * target_size, 1)

    if target_size > 1:
        _log_progress(
            config.show_progress,
            "Estimating empirical prior bank for %s: target=%d bootstrap/model weights",
            progress_label,
            target_size,
        )

    progress_bar = None
    if config.show_progress and tqdm is not None and target_size > 1:
        progress_bar = tqdm(
            total=target_size - 1,
            desc=f"prior bank {progress_label}",
            leave=False,
        )

    while len(weights) < target_size and attempts < max_attempts:
        attempts += 1
        sample_indices = _stratified_bootstrap_indices(y_train, rng=rng)
        extractor = _make_extractor(
            model_name,
            config=config,
            input_dim=X_train.shape[1],
            output_dim=int(len(np.unique(y_train))),
            random_state=random_state + attempts,
        )
        try:
            extractor.fit(X_train[sample_indices], y_train[sample_indices])
            weights.append(extractor.extract_weights())
            if progress_bar is not None:
                progress_bar.update(1)
            elif config.show_progress:
                LOGGER.info(
                    "Empirical prior %s: collected %d/%d weights",
                    progress_label,
                    len(weights),
                    target_size,
                )
        except ValueError:
            _log_progress(
                config.show_progress,
                "Empirical prior %s: skipped failed bootstrap attempt %d",
                progress_label,
                attempts,
            )
            continue

    if progress_bar is not None:
        progress_bar.close()

    _log_progress(
        config.show_progress,
        "Finished empirical prior bank for %s: collected=%d/%d attempts=%d time=%.2fs",
        progress_label,
        len(weights),
        target_size,
        attempts,
        time.perf_counter() - start,
    )
    weights_array = np.vstack(weights)
    elapsed = time.perf_counter() - start
    if config.save_prior_banks and cache_path is not None:
        metadata = {
            **cache_metadata,
            "collected": int(len(weights_array)),
            "attempts": int(attempts),
            "time_prior_estimate": float(elapsed),
        }
        _save_prior_bank_cache(cache_path, weights_array, metadata)
    return weights_array, elapsed, cache_path, False


def _evaluate_prior(
    prior_name: str,
    *,
    weight_vector: np.ndarray,
    bias_vector: np.ndarray,
    support: tuple[float, float],
    s_sigma: float,
    config: ExperimentConfig,
    random_state: int,
    empirical_weight_bank: np.ndarray | None = None,
) -> tuple[dict[str, object], float]:
    start = time.perf_counter()
    if prior_name == "uniform":
        report = factorized_uniform_report(
            weight_vector,
            bias_vector,
            s_min=support[0],
            s_max=support[1],
        )
        residual_max = float("nan")
        prior_s_mean = 0.5 * (support[0] + support[1])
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
        prior_s_mean = _truncated_normal_mean(0.0, s_sigma, support)
    elif _is_empirical_finite_prior(prior_name):
        if empirical_weight_bank is None:
            raise ValueError("empirical finite prior requires an estimated weight bank.")
        report = factorized_finite_report(
            weight_vector,
            bias_vector,
            empirical_weight_bank,
            tol=config.empirical_prior_tol,
            decimals=config.empirical_prior_round_decimals,
        )
        residual_max = float("nan")
        prior_s_mean = float(np.dot(report.probs, report.s_values))
    else:
        raise ValueError(f"Unsupported prior: {prior_name}")

    elapsed = time.perf_counter() - start
    metrics = {
        "beta": float(report.beta),
        "s_true": float(report.s),
        "prior_s_mean": float(prior_s_mean),
        "posterior_s_mean": float(report.posterior_s_mean),
        "n_intervals": int(report.n_intervals if hasattr(report, "n_intervals") else len(report.cutpoints) - 1),
        "report_index": int(report.report_index),
        "residual_max": residual_max,
        "finite_objective": float(report.objective) if hasattr(report, "objective") else float("nan"),
        "finite_support_size": int(len(report.s_values)) if hasattr(report, "s_values") else 0,
        "posterior_w_mean": np.asarray(report.posterior_w_mean, dtype=float),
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
    pca_dim: int | None,
    run_index: int,
    config: ExperimentConfig,
    rng: np.random.Generator,
    random_state: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    representation_label = f"pca={pca_dim}" if config.use_pca else "full"
    trial_label = f"{dataset.dataset_name}/{model_name}/{representation_label}/run={run_index}"
    _log_progress(config.show_progress, "Starting trial %s", trial_label)
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=config.test_size,
        stratify=dataset.y,
        random_state=random_state,
    )

    preprocess_start = time.perf_counter()
    _log_progress(config.show_progress, "Preprocessing %s", trial_label)
    preprocessor = build_preprocessor(X_train)
    X_train_dense, X_test_dense = transform_features(preprocessor, X_train, X_test)
    if config.use_pca:
        if pca_dim is None:
            raise ValueError("pca_dim is required when use_pca=True.")
        effective_pca_dim = min(pca_dim, X_train_dense.shape[0], X_train_dense.shape[1])
        if effective_pca_dim < 1:
            raise ValueError("PCA requires at least one training sample and one feature.")
        pca = PCA(n_components=effective_pca_dim, random_state=random_state)
        X_train_model = pca.fit_transform(X_train_dense)
        X_test_model = pca.transform(X_test_dense)
        requested_pca_dim = int(pca_dim)
    else:
        X_train_model = X_train_dense
        X_test_model = X_test_dense
        effective_pca_dim = 0
        requested_pca_dim = 0
    _, y_train_encoded, y_test_encoded = encode_classification_targets(y_train, y_test)
    time_preprocess = time.perf_counter() - preprocess_start

    extractor = _make_extractor(
        model_name,
        config=config,
        input_dim=X_train_model.shape[1],
        output_dim=int(len(np.unique(y_train_encoded))),
        random_state=random_state,
    )

    train_start = time.perf_counter()
    _log_progress(config.show_progress, "Training model for %s", trial_label)
    extractor.fit(X_train_model, y_train_encoded)
    time_train = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    _log_progress(config.show_progress, "Evaluating true model for %s", trial_label)
    predictions = extractor.predict(X_test_model)
    accuracy_true = float(accuracy_score(y_test_encoded, predictions))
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
    s_true, z_true, b_hat, beta = decompose_weight(weight_vector, bias_vector)
    support, s_sigma, s_true = _make_prior_parameters(
        weight_vector,
        bias_vector=bias_vector,
        config=config,
    )
    utility_full = _utility_raw(posterior_s=s_true, s_true=s_true, beta=beta)

    empirical_weight_bank = None
    time_prior_estimate = 0.0
    prior_bank_path: Path | None = None
    prior_bank_cache_hit = False
    if any(_is_empirical_finite_prior(prior_name) for prior_name in config.priors):
        prior_bank_random_state = random_state + 50000
        empirical_weight_bank, time_prior_estimate, prior_bank_path, prior_bank_cache_hit = _estimate_empirical_weight_bank(
            base_weight_vector=weight_vector,
            model_name=model_name,
            X_train=X_train_model,
            y_train=y_train_encoded,
            config=config,
            random_state=prior_bank_random_state,
            progress_label=trial_label,
            cache_metadata={
                "experiment_type": "standard",
                "dataset": dataset.dataset_name,
                "run": int(run_index),
                "representation": "pca" if config.use_pca else "full",
                "pca_dim": int(effective_pca_dim),
                "requested_pca_dim": int(requested_pca_dim),
            },
        )

    prior_bank_files = [prior_bank_path] if prior_bank_path is not None else []

    rows: list[dict[str, object]] = []
    empirical_support_sizes = _empirical_support_grid(config)
    for prior_name in config.priors:
        support_sizes = empirical_support_sizes if _is_empirical_finite_prior(prior_name) else (0,)
        for requested_empirical_support in support_sizes:
            _log_progress(
                config.show_progress,
                "Evaluating prior=%s empirical_support=%s for %s",
                prior_name,
                requested_empirical_support if requested_empirical_support else "n/a",
                trial_label,
            )
            row_prior_estimate_time = time_prior_estimate if _is_empirical_finite_prior(prior_name) else 0.0
            prior_bank = None
            if _is_empirical_finite_prior(prior_name):
                if empirical_weight_bank is None:
                    raise ValueError("empirical finite prior requires an estimated weight bank.")
                prior_bank = empirical_weight_bank[:requested_empirical_support]
            prior_metrics, time_report = _evaluate_prior(
                prior_name,
                weight_vector=weight_vector,
                bias_vector=bias_vector,
                support=support,
                s_sigma=s_sigma,
                config=config,
                random_state=random_state,
                empirical_weight_bank=prior_bank,
            )
            posterior_report_s = float(prior_metrics["posterior_s_mean"])
            prior_mean_s = float(prior_metrics["prior_s_mean"])
            accuracy_report = _accuracy_for_weight(
                extractor,
                X_test_model,
                y_test_encoded,
                np.asarray(prior_metrics["posterior_w_mean"], dtype=float),
            )
            accuracy_babbling = _accuracy_for_weight(
                extractor,
                X_test_model,
                y_test_encoded,
                _posterior_weight(prior_mean_s, b_hat, z_true),
            )
            utility_babbling = _utility_raw(posterior_s=prior_mean_s, s_true=s_true, beta=beta)
            utility_report = _utility_raw(posterior_s=posterior_report_s, s_true=s_true, beta=beta)

            base_row = {
                "dataset": dataset.dataset_name,
                "model": model_name,
                "prior": prior_name,
                "pca_dim": int(effective_pca_dim),
                "requested_pca_dim": requested_pca_dim,
                "representation": "pca" if config.use_pca else "full",
                "requested_empirical_support": int(requested_empirical_support),
                "empirical_support_size": int(prior_metrics["finite_support_size"]),
                "run": run_index,
                "time_preprocess": time_preprocess,
                "time_train": time_train,
                "time_eval": time_eval,
                "time_prior_estimate": row_prior_estimate_time,
                "prior_bank_cache_hit": bool(prior_bank_cache_hit) if _is_empirical_finite_prior(prior_name) else False,
                "prior_bank_path": str(prior_bank_path) if prior_bank_path is not None and _is_empirical_finite_prior(prior_name) else "",
                "accuracy_true": accuracy_true,
                "utility_full_revelation": utility_full,
                "param_dim": int(len(weight_vector)),
                "weight_norm": weight_norm,
                "bias_norm": float(np.linalg.norm(bias_vector)),
                "beta": float(prior_metrics["beta"]),
                "s_true": s_true,
                "prior_s_mean": prior_mean_s,
                "n_intervals": int(prior_metrics["n_intervals"]),
                "report_index": int(prior_metrics["report_index"]),
                "residual_max": float(prior_metrics["residual_max"]),
                "finite_objective": float(prior_metrics["finite_objective"]),
                "empirical_prior_samples": int(len(empirical_weight_bank)) if _is_empirical_finite_prior(prior_name) else 0,
                "support_lo": support[0],
                "support_hi": support[1],
                "source": dataset.metadata.get("source"),
            }
            outcome_rows = (
                ("full_revelation", accuracy_true, utility_full, s_true, 0.0),
                ("babbling", accuracy_babbling, utility_babbling, prior_mean_s, 0.0),
                ("report", accuracy_report, utility_report, posterior_report_s, time_report),
            )
            for outcome, accuracy, utility, posterior_s, outcome_time_report in outcome_rows:
                rows.append(
                    {
                        **base_row,
                        "outcome": outcome,
                        "time_report": outcome_time_report,
                        "time_total": time_preprocess
                        + time_train
                        + time_eval
                        + row_prior_estimate_time
                        + outcome_time_report,
                        "paper_time": time_train + outcome_time_report,
                        "accuracy": accuracy,
                        "accuracy_loss": accuracy_true - accuracy,
                        "utility": utility,
                        "utility_loss_vs_full": utility_full - utility,
                        "posterior_s": posterior_s,
                    }
                )

    _log_progress(config.show_progress, "Finished trial %s", trial_label)
    return rows, prior_bank_files


def _summarize_results(raw_results: pd.DataFrame) -> pd.DataFrame:
    return (
        raw_results.groupby(["dataset", "model", "prior", "pca_dim", "requested_empirical_support", "outcome"])
        .agg(
            time_total_mean=("time_total", "mean"),
            time_total_std=("time_total", "std"),
            paper_time_mean=("paper_time", "mean"),
            paper_time_std=("paper_time", "std"),
            time_preprocess_mean=("time_preprocess", "mean"),
            time_preprocess_std=("time_preprocess", "std"),
            time_train_mean=("time_train", "mean"),
            time_train_std=("time_train", "std"),
            time_prior_estimate_mean=("time_prior_estimate", "mean"),
            time_prior_estimate_std=("time_prior_estimate", "std"),
            prior_bank_cache_hit_rate=("prior_bank_cache_hit", "mean"),
            time_report_mean=("time_report", "mean"),
            time_report_std=("time_report", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            accuracy_loss_mean=("accuracy_loss", "mean"),
            accuracy_loss_std=("accuracy_loss", "std"),
            accuracy_true_mean=("accuracy_true", "mean"),
            accuracy_true_std=("accuracy_true", "std"),
            utility_mean=("utility", "mean"),
            utility_std=("utility", "std"),
            utility_full_revelation_mean=("utility_full_revelation", "mean"),
            utility_full_revelation_std=("utility_full_revelation", "std"),
            utility_loss_vs_full_mean=("utility_loss_vs_full", "mean"),
            utility_loss_vs_full_std=("utility_loss_vs_full", "std"),
            param_dim_mean=("param_dim", "mean"),
            empirical_support_size_mean=("empirical_support_size", "mean"),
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
    run_dir = prepare_run_output_dir(
        config.output_dir,
        experiment_type="standard",
        run_id=config.run_id,
    )
    _log_progress(config.show_progress, "Writing benchmark outputs under %s", run_dir)

    written_files: list[Path] = []
    for (dataset, model), raw_frame in raw_results.groupby(["dataset", "model"]):
        summary_frame = summary_results[
            (summary_results["dataset"] == dataset) & (summary_results["model"] == model)
        ]
        group_dir = run_dir / safe_path_part(dataset) / safe_path_part(model)
        group_dir.mkdir(parents=True, exist_ok=True)

        for fmt in config.output_formats:
            raw_path = group_dir / f"benchmark_raw.{fmt}"
            summary_path = group_dir / f"benchmark_summary.{fmt}"

            if fmt == "csv":
                raw_frame.to_csv(raw_path, index=False)
                summary_frame.to_csv(summary_path, index=False)
            elif fmt == "parquet":
                raw_frame.to_parquet(raw_path, index=False)
                summary_frame.to_parquet(summary_path, index=False)
            else:
                raise ValueError(f"Unsupported output format: {fmt}")

            written_files.extend([raw_path, summary_path])

    plot_files = save_runtime_plots(summary_results, run_dir, config.plot_formats)
    prior_bank_files = sorted({Path(path) for path in raw_results.attrs.get("prior_bank_files", [])})
    metadata_files = write_run_metadata(
        run_dir,
        experiment_type="standard",
        config=config,
        data_files=written_files,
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
        "data_files": written_files,
        "plot_files": plot_files,
        "prior_bank_files": prior_bank_files,
        **metadata_files,
    }


def run_benchmark(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = _normalize_dataset_specs(config.datasets)
    rng = np.random.default_rng(config.seed)
    rows: list[dict[str, object]] = []
    prior_bank_files: list[Path] = []
    completed_trials = 0
    _log_progress(
        config.show_progress,
        "Starting benchmark: datasets=%d models=%d priors=%d k_runs=%d",
        len(specs),
        len(config.models),
        len(config.priors),
        config.k_runs,
    )

    for dataset_index, spec in enumerate(_progress(specs, enabled=config.show_progress, desc="datasets")):
        dataset_name = spec.name
        _log_progress(config.show_progress, "Loading dataset %s", dataset_name)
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
            "Loaded dataset %s: samples=%d features=%d classes=%d",
            dataset.dataset_name,
            dataset.X.shape[0],
            dataset.X.shape[1],
            dataset.y.nunique(),
        )
        if config.use_pca:
            max_dim = _estimate_max_pca_dim(dataset)
            representation_dims: list[int | None] = _resolve_pca_dims(config.pca_dims, max_dim)
            _log_progress(config.show_progress, "Dataset %s PCA dims: %s", dataset.dataset_name, representation_dims)
        else:
            representation_dims = [None]
            _log_progress(config.show_progress, "Dataset %s using full preprocessed representation", dataset.dataset_name)

        for model_index, model_name in enumerate(config.models):
            _log_progress(config.show_progress, "Starting model %s on dataset %s", model_name, dataset.dataset_name)
            model_trials = len(representation_dims) * config.k_runs
            model_iterator = (
                (representation_dim, run_index)
                for representation_dim in representation_dims
                for run_index in range(config.k_runs)
            )
            for representation_dim, run_index in _progress(
                model_iterator,
                enabled=config.show_progress,
                total=model_trials,
                desc=f"{dataset.dataset_name}/{model_name}",
            ):
                dim_component = int(representation_dim or 0)
                random_state = (
                    config.seed
                    + dataset_index * 100000
                    + model_index * 10000
                    + dim_component * 100
                    + run_index
                )
                trial_rows, trial_artifacts = _run_single_trial(
                    dataset,
                    model_name=model_name,
                    pca_dim=representation_dim,
                    run_index=run_index,
                    config=config,
                    rng=rng,
                    random_state=random_state,
                )
                rows.extend(trial_rows)
                prior_bank_files.extend(path for path in trial_artifacts if path is not None)
                completed_trials += 1
            _log_progress(config.show_progress, "Finished model %s on dataset %s", model_name, dataset.dataset_name)
        _log_progress(config.show_progress, "Finished dataset %s", dataset.dataset_name)

    raw_results = pd.DataFrame(rows)
    raw_results.attrs["prior_bank_files"] = prior_bank_files
    summary_results = _summarize_results(raw_results)
    _log_progress(
        config.show_progress,
        "Finished benchmark: trials=%d raw_rows=%d summary_rows=%d",
        completed_trials,
        len(raw_results),
        len(summary_results),
    )
    return raw_results, summary_results
