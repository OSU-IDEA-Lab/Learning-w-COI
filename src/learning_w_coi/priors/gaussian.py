from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from learning_w_coi.priors.geometry import decompose_weight
from learning_w_coi.priors.types import FactorizedGaussianReport, GaussianScalarPartition


def default_support(mu: float, sigma: float, radius: float = 4.0) -> tuple[float, float]:
    return (mu - radius * sigma, mu + radius * sigma)


def normal_interval_mean(
    a: float,
    b: float,
    mu: float,
    sigma: float,
    min_mass: float = 1e-14,
) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if not a < b:
        raise ValueError("Require a < b.")

    alpha = (a - mu) / sigma
    gamma = (b - mu) / sigma
    cdf_alpha = norm.cdf(alpha)
    cdf_gamma = norm.cdf(gamma)
    mass = cdf_gamma - cdf_alpha
    if mass <= min_mass:
        raise ValueError(f"Interval ({a}, {b}) has numerically zero Gaussian mass.")

    pdf_alpha = norm.pdf(alpha)
    pdf_gamma = norm.pdf(gamma)
    return float(mu + sigma * (pdf_alpha - pdf_gamma) / mass)


def truncated_gaussian_ppf(
    q: np.ndarray,
    mu: float,
    sigma: float,
    support: tuple[float, float],
) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    lo, hi = support
    if not lo < hi:
        raise ValueError("support must satisfy lo < hi.")

    lo_std = (lo - mu) / sigma if np.isfinite(lo) else -np.inf
    hi_std = (hi - mu) / sigma if np.isfinite(hi) else np.inf
    f_lo = norm.cdf(lo_std)
    f_hi = norm.cdf(hi_std)

    q = np.clip(q, 1e-12, 1.0 - 1e-12)
    q_global = f_lo + q * (f_hi - f_lo)
    return mu + sigma * norm.ppf(q_global)


def posterior_means_for_cutpoints(
    cutpoints: np.ndarray,
    mu: float,
    sigma: float,
) -> np.ndarray:
    return np.array(
        [
            normal_interval_mean(cutpoints[i], cutpoints[i + 1], mu, sigma)
            for i in range(len(cutpoints) - 1)
        ]
    )


def cutpoint_residuals(
    cutpoints: np.ndarray,
    beta: float,
    mu: float,
    sigma: float,
) -> np.ndarray:
    n_intervals = len(cutpoints) - 1
    if n_intervals <= 1:
        return np.array([], dtype=float)

    means = posterior_means_for_cutpoints(cutpoints, mu, sigma)
    residuals = []
    for i in range(1, n_intervals):
        lhs = cutpoints[i]
        rhs = 0.5 * (means[i - 1] + means[i]) - beta
        residuals.append(lhs - rhs)
    return np.array(residuals, dtype=float)


def softmax_stable(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    y = y - np.max(y)
    exp_y = np.exp(y)
    return exp_y / np.sum(exp_y)


def cutpoints_from_y(
    y: np.ndarray,
    mu: float,
    sigma: float,
    support: tuple[float, float],
) -> np.ndarray:
    probs = softmax_stable(y)
    cum_probs = np.cumsum(probs)[:-1]
    internal = truncated_gaussian_ppf(cum_probs, mu, sigma, support)
    lo, hi = support
    return np.concatenate([[lo], internal, [hi]]).astype(float)


def solve_gaussian_partition_fixed_n(
    beta: float,
    mu: float = 0.0,
    sigma: float = 1.0,
    n_intervals: int = 2,
    support: Optional[tuple[float, float]] = None,
    tol: float = 1e-8,
    n_restarts: int = 20,
    random_seed: int = 0,
) -> Optional[GaussianScalarPartition]:
    if n_intervals < 1:
        raise ValueError("n_intervals must be at least 1.")
    if beta < 0:
        raise ValueError("beta must be nonnegative.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    if support is None:
        support = default_support(mu, sigma, radius=4.0)

    lo, hi = support
    if not lo < hi:
        raise ValueError("support must satisfy lo < hi.")

    if n_intervals == 1:
        mean = normal_interval_mean(lo, hi, mu, sigma)
        return GaussianScalarPartition(
            cutpoints=np.array([lo, hi], dtype=float),
            posterior_means=np.array([mean], dtype=float),
            residual_max=0.0,
            residual_l2=0.0,
            n_intervals=1,
            solver_success=True,
            solver_message="babbling partition",
        )

    def residuals_y(y: np.ndarray) -> np.ndarray:
        try:
            cutpoints = cutpoints_from_y(y, mu, sigma, support)
            residuals = cutpoint_residuals(cutpoints, beta, mu, sigma)
            if not np.all(np.isfinite(residuals)):
                return 1e6 * np.ones(n_intervals - 1)
            return residuals
        except Exception:
            return 1e6 * np.ones(n_intervals - 1)

    rng = np.random.default_rng(random_seed)
    initializations: list[np.ndarray] = [np.zeros(n_intervals)]
    for scale in [0.1, 0.5, 1.0]:
        initializations.append(scale * rng.normal(size=n_intervals))
    for _ in range(max(0, n_restarts - len(initializations))):
        initializations.append(rng.normal(loc=0.0, scale=2.0, size=n_intervals))

    best_sol = None
    best_obj = np.inf
    best_res = None
    best_cutpoints = None
    best_means = None

    for y0 in initializations:
        sol = least_squares(
            residuals_y,
            y0,
            bounds=(-20.0, 20.0),
            xtol=tol,
            ftol=tol,
            gtol=tol,
            max_nfev=5000,
        )

        cutpoints = cutpoints_from_y(sol.x, mu, sigma, support)
        try:
            means = posterior_means_for_cutpoints(cutpoints, mu, sigma)
            residuals = cutpoint_residuals(cutpoints, beta, mu, sigma)
        except Exception:
            continue

        if not np.all(np.isfinite(residuals)):
            continue

        objective = float(np.sum(residuals**2))
        if objective < best_obj:
            best_obj = objective
            best_sol = sol
            best_res = residuals
            best_cutpoints = cutpoints
            best_means = means

    if best_sol is None or best_res is None or best_cutpoints is None or best_means is None:
        return None

    residual_max = float(np.max(np.abs(best_res)))
    residual_l2 = float(np.linalg.norm(best_res))
    if residual_max > tol or np.any(np.diff(best_cutpoints) <= 1e-10):
        return None

    return GaussianScalarPartition(
        cutpoints=best_cutpoints,
        posterior_means=best_means,
        residual_max=residual_max,
        residual_l2=residual_l2,
        n_intervals=n_intervals,
        solver_success=bool(best_sol.success),
        solver_message=str(best_sol.message),
    )


def find_finest_gaussian_partition(
    beta: float,
    mu: float = 0.0,
    sigma: float = 1.0,
    max_intervals: int = 10,
    support: Optional[tuple[float, float]] = None,
    tol: float = 1e-8,
    n_restarts: int = 20,
    random_seed: int = 0,
) -> GaussianScalarPartition:
    if support is None:
        support = default_support(mu, sigma, radius=4.0)

    best = solve_gaussian_partition_fixed_n(
        beta=beta,
        mu=mu,
        sigma=sigma,
        n_intervals=1,
        support=support,
        tol=tol,
        n_restarts=n_restarts,
        random_seed=random_seed,
    )

    for n_intervals in range(2, max_intervals + 1):
        candidate = solve_gaussian_partition_fixed_n(
            beta=beta,
            mu=mu,
            sigma=sigma,
            n_intervals=n_intervals,
            support=support,
            tol=tol,
            n_restarts=n_restarts,
            random_seed=random_seed + n_intervals,
        )
        if candidate is not None:
            best = candidate

    if best is None:
        raise RuntimeError("No feasible partition found, including n=1.")
    return best


def gaussian_partition_diagnostics(
    beta: float,
    mu: float = 0.0,
    sigma: float = 1.0,
    max_intervals: int = 10,
    support: Optional[tuple[float, float]] = None,
    tol: float = 1e-8,
    n_restarts: int = 20,
    random_seed: int = 0,
) -> dict[str, object]:
    if support is None:
        support = default_support(mu, sigma, radius=4.0)

    rows: list[dict[str, object]] = []
    best_n = 1
    best_partition = None

    for n_intervals in range(1, max_intervals + 1):
        candidate = solve_gaussian_partition_fixed_n(
            beta=beta,
            mu=mu,
            sigma=sigma,
            n_intervals=n_intervals,
            support=support,
            tol=tol,
            n_restarts=n_restarts,
            random_seed=random_seed + n_intervals,
        )
        if candidate is None:
            rows.append(
                {
                    "n": n_intervals,
                    "feasible": False,
                    "residual_max": None,
                    "residual_l2": None,
                }
            )
        else:
            rows.append(
                {
                    "n": n_intervals,
                    "feasible": True,
                    "residual_max": candidate.residual_max,
                    "residual_l2": candidate.residual_l2,
                }
            )
            best_n = n_intervals
            best_partition = candidate

    return {
        "beta": beta,
        "mu": mu,
        "sigma": sigma,
        "support": support,
        "tol": tol,
        "max_intervals": max_intervals,
        "best_n": best_n,
        "best_partition": best_partition,
        "by_n": rows,
    }


def factorized_gaussian_report(
    w_l_star: np.ndarray,
    b: np.ndarray,
    s_mu: float = 0.0,
    s_sigma: float = 1.0,
    max_intervals: int = 10,
    support: Optional[tuple[float, float]] = None,
    tol: float = 1e-8,
    n_restarts: int = 20,
    random_seed: int = 0,
) -> FactorizedGaussianReport:
    if support is None:
        support = default_support(s_mu, s_sigma, radius=4.0)

    s, z, b_hat, beta = decompose_weight(w_l_star, b)
    lo, hi = support
    if not (lo <= s <= hi):
        raise ValueError(
            f"Conflict coordinate s={s:.6f} is outside support {support}. "
            "Use a wider support or check how the parameter vector was generated."
        )

    scalar_partition = find_finest_gaussian_partition(
        beta=beta,
        mu=s_mu,
        sigma=s_sigma,
        max_intervals=max_intervals,
        support=support,
        tol=tol,
        n_restarts=n_restarts,
        random_seed=random_seed,
    )

    cutpoints = scalar_partition.cutpoints
    idx = np.searchsorted(cutpoints, s, side="right") - 1
    idx = int(np.clip(idx, 0, len(cutpoints) - 2))
    interval = (float(cutpoints[idx]), float(cutpoints[idx + 1]))
    posterior_s_mean = float(scalar_partition.posterior_means[idx])
    posterior_w_mean = posterior_s_mean * b_hat + z

    return FactorizedGaussianReport(
        report_index=idx,
        s=s,
        z=z,
        s_interval=interval,
        posterior_s_mean=posterior_s_mean,
        posterior_w_mean=posterior_w_mean,
        cutpoints=cutpoints,
        posterior_s_means=scalar_partition.posterior_means,
        b_hat=b_hat,
        beta=beta,
        residual_max=scalar_partition.residual_max,
        n_intervals=scalar_partition.n_intervals,
    )
