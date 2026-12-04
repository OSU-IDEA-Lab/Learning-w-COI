from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class FactorizedUniformReport:
    report_index: int
    s: float
    z: np.ndarray
    s_interval: Tuple[float, float]
    posterior_s_mean: float
    posterior_w_mean: np.ndarray
    cutpoints: np.ndarray
    b_hat: np.ndarray
    beta: float


@dataclass
class GaussianScalarPartition:
    cutpoints: np.ndarray
    posterior_means: np.ndarray
    residual_max: float
    residual_l2: float
    n_intervals: int
    solver_success: bool
    solver_message: str


@dataclass
class FactorizedGaussianReport:
    report_index: int
    s: float
    z: np.ndarray
    s_interval: Tuple[float, float]
    posterior_s_mean: float
    posterior_w_mean: np.ndarray
    cutpoints: np.ndarray
    posterior_s_means: np.ndarray
    b_hat: np.ndarray
    beta: float
    residual_max: float
    n_intervals: int


@dataclass
class FiniteScalarPartition:
    s_values: np.ndarray
    probs: np.ndarray
    blocks: list[tuple[int, int]]
    posterior_means: np.ndarray
    objective: float
    n_intervals: int


@dataclass
class FactorizedFiniteReport:
    report_index: int
    s: float
    z: np.ndarray
    s_interval: Tuple[float, float]
    posterior_s_mean: float
    posterior_w_mean: np.ndarray
    support_index: int
    s_values: np.ndarray
    probs: np.ndarray
    blocks: list[tuple[int, int]]
    posterior_s_means: np.ndarray
    b_hat: np.ndarray
    beta: float
    objective: float
    n_intervals: int


@dataclass
class ICRepairResult:
    """Partition and diagnostics returned by batch-merging IC repair."""

    support: np.ndarray
    probs: np.ndarray
    conflict: np.ndarray
    epsilon: float
    cells: list[tuple[int, ...]]
    masses: np.ndarray
    posterior_means: np.ndarray
    assignment: np.ndarray
    preferred_cells: np.ndarray
    gains: np.ndarray
    max_gain: float
    n_rounds: int
    n_merges: int
    support_index: int | None
    report_index: int | None
    report_cell: tuple[int, ...] | None
    posterior_w_mean: np.ndarray | None


@dataclass
class ReassignThenMergeResult:
    """Result and phase diagnostics for reassign-then-merge IC repair."""

    partition: ICRepairResult
    move_budget: int
    phase1_moves: int
    phase1_converged: bool
    fallback_used: bool
