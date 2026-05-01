from __future__ import annotations

import numpy as np

from learning_w_coi.priors.geometry import decompose_weight
from learning_w_coi.priors.types import FactorizedUniformReport


def uniform_1d_cutpoints(
    beta: float,
    s_min: float = 0.0,
    s_max: float = 1.0,
    max_reports_if_zero_bias: int = 100,
) -> np.ndarray:
    """User-optimal 1D equilibrium cutpoints for a uniform prior over s."""
    if s_max <= s_min:
        raise ValueError("Require s_max > s_min.")
    if beta < 0:
        raise ValueError("beta must be nonnegative.")

    length = s_max - s_min
    if beta == 0:
        return np.linspace(s_min, s_max, max_reports_if_zero_bias + 1)

    beta_scaled = beta / length
    n_star = 1
    n = 1
    while 2.0 * beta_scaled * n * (n - 1) < 1.0:
        n_star = n
        n += 1

    i = np.arange(n_star + 1, dtype=float)
    x_cutpoints = i / n_star - 2.0 * beta_scaled * i * (n_star - i)
    cutpoints = s_min + length * x_cutpoints
    cutpoints[0] = s_min
    cutpoints[-1] = s_max

    if np.any(np.diff(cutpoints) <= -1e-12):
        raise RuntimeError("Computed cutpoints are not ordered.")

    return cutpoints


def factorized_uniform_report(
    w_l_star: np.ndarray,
    b: np.ndarray,
    s_min: float = 0.0,
    s_max: float = 1.0,
) -> FactorizedUniformReport:
    """Compute the lifted multidimensional report for a factorized uniform prior."""
    s, z, b_hat, beta = decompose_weight(w_l_star, b)

    if not (s_min - 1e-12 <= s <= s_max + 1e-12):
        raise ValueError(
            f"Conflict coordinate s={s:.4f} is outside [{s_min}, {s_max}]. "
            "Either rescale the prior support or check the generated parameter vector."
        )

    cutpoints = uniform_1d_cutpoints(beta, s_min=s_min, s_max=s_max)
    idx = np.searchsorted(cutpoints, s, side="right") - 1
    idx = int(np.clip(idx, 0, len(cutpoints) - 2))
    lo = float(cutpoints[idx])
    hi = float(cutpoints[idx + 1])
    posterior_s_mean = 0.5 * (lo + hi)
    posterior_w_mean = posterior_s_mean * b_hat + z

    return FactorizedUniformReport(
        report_index=idx,
        s=s,
        z=z,
        s_interval=(lo, hi),
        posterior_s_mean=posterior_s_mean,
        posterior_w_mean=posterior_w_mean,
        cutpoints=cutpoints,
        b_hat=b_hat,
        beta=beta,
    )
