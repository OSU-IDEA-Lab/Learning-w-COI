from __future__ import annotations

import numpy as np


def unit_vector(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float)
    norm = np.linalg.norm(b)
    if norm == 0:
        raise ValueError("Bias vector b must be nonzero.")
    return b / norm


def decompose_weight(w: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Decompose a parameter vector into conflict and agreement components."""
    w = np.asarray(w, dtype=float)
    b_hat = unit_vector(b)
    beta = float(np.linalg.norm(b))
    s = float(np.dot(b_hat, w))
    z = w - s * b_hat
    return s, z, b_hat, beta
