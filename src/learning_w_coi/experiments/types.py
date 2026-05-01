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


@dataclass
class ExperimentConfig:
    datasets: tuple[str | DatasetSpec, ...] = (
        "credit_approval",
        "adult",
        "breast_cancer",
        "wine",
    )
    models: tuple[str, ...] = ("linear_svm", "torch_mlp")
    priors: tuple[str, ...] = ("uniform", "truncated_gaussian")
    pca_dims: tuple[int, ...] | None = None
    k_runs: int = 5
    test_size: float = 0.25
    seed: int = 123
    cache_dir: str | Path = "data/raw"
    output_dir: str | Path = "data/results"
    bias_scale: float = 0.05
    bias_mode: str = "relative_to_weight"
    prior_sigma_scale: float = 1.0
    support_radius: float = 4.0
    max_intervals: int = 8
    solver_tol: float = 1e-8
    solver_restarts: int = 10
    svm_c: float = 1.0
    svm_max_iter: int = 20000
    mlp_hidden_dim: int = 32
    mlp_batch_size: int = 64
    mlp_learning_rate: float = 1e-3
    mlp_max_epochs: int = 100
    mlp_validation_fraction: float = 0.1
    mlp_early_stopping_patience: int = 10
    output_formats: tuple[str, ...] = ("csv", "parquet")
    plot_formats: tuple[str, ...] = ("png",)
    extra_metadata: dict[str, object] = field(default_factory=dict)
