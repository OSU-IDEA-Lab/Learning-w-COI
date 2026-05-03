from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from learning_w_coi.data.types import DatasetSpec


@runtime_checkable
class WeightExtractor(Protocol):
    name: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        ...

    def extract_weights(self) -> np.ndarray:
        ...

    def predict_with_weights(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        ...


@dataclass
class ExperimentConfig:
    datasets: tuple[str | DatasetSpec, ...] = (
        "credit_approval",
        "adult",
        "prosper",
        "bar_pass_prediction",
    )
    models: tuple[str, ...] = ("linear_svm", "sklearn_mlp")
    priors: tuple[str, ...] = ("uniform", "truncated_gaussian")
    pca_dims: tuple[int, ...] | None = None
    use_pca: bool = True
    k_runs: int = 5
    test_size: float = 0.25
    seed: int = 123
    cache_dir: str | Path = "data/raw"
    output_dir: str | Path = "data/results"
    run_id: str | None = None
    prior_bank_dir: str | Path = "data/prior_banks"
    reuse_prior_banks: bool = True
    save_prior_banks: bool = True
    bias_scale: float = 0.05
    bias_mode: str = "relative_to_weight"
    prior_sigma_scale: float = 1.0
    empirical_prior_samples: int = 25
    empirical_support_sizes: tuple[int, ...] | None = None
    empirical_prior_tol: float = 1e-10
    empirical_prior_round_decimals: int = 12
    support_radius: float = 4.0
    max_intervals: int = 8
    solver_tol: float = 1e-8
    solver_restarts: int = 10
    svm_c: float | None = None
    svm_max_iter: int | None = None
    mlp_hidden_dim: int = 32
    mlp_batch_size: int = 64
    mlp_learning_rate: float = 1e-3
    mlp_max_epochs: int = 100
    mlp_validation_fraction: float = 0.1
    mlp_early_stopping_patience: int = 10
    output_formats: tuple[str, ...] = ("csv", "parquet")
    plot_formats: tuple[str, ...] = ("png",)
    show_progress: bool = True
    extra_metadata: dict[str, object] = field(default_factory=dict)
