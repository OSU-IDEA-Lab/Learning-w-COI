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
