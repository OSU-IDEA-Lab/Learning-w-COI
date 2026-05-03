from __future__ import annotations

import numpy as np

from learning_w_coi.priors.geometry import decompose_weight
from learning_w_coi.priors.types import FactorizedFiniteReport, FiniteScalarPartition


def aggregate_support(
    values: np.ndarray,
    probs: np.ndarray | None = None,
    *,
    decimals: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort a finite scalar prior and merge duplicate rounded support points."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be a one-dimensional array.")
    if len(values) == 0:
        raise ValueError("finite prior support must be nonempty.")
    if not np.all(np.isfinite(values)):
        raise ValueError("finite prior support contains non-finite values.")

    if probs is None:
        probs = np.full(len(values), 1.0 / len(values), dtype=float)
    else:
        probs = np.asarray(probs, dtype=float)
        if probs.shape != values.shape:
            raise ValueError("probs must have the same shape as values.")
        if np.any(probs < 0) or not np.all(np.isfinite(probs)):
            raise ValueError("probs must be finite and nonnegative.")
        prob_sum = float(np.sum(probs))
        if prob_sum <= 0:
            raise ValueError("probs must have positive total mass.")
        probs = probs / prob_sum

    rounded = np.round(values, decimals=decimals)
    unique_values, inverse = np.unique(rounded, return_inverse=True)
    aggregated_probs = np.zeros(len(unique_values), dtype=float)
    np.add.at(aggregated_probs, inverse, probs)

    order = np.argsort(unique_values)
    unique_values = unique_values[order]
    aggregated_probs = aggregated_probs[order]
    return unique_values, aggregated_probs / np.sum(aggregated_probs)


def finite_prior_block_stats(
    s_values: np.ndarray,
    probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute mass, mean, second moment, and variance cost for every block."""
    s_values = np.asarray(s_values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if s_values.ndim != 1 or probs.ndim != 1 or s_values.shape != probs.shape:
        raise ValueError("s_values and probs must be one-dimensional arrays with matching shape.")

    probs = probs / np.sum(probs)
    m = len(s_values)
    prefix_prob = np.zeros(m + 1)
    prefix_sum = np.zeros(m + 1)
    prefix_square = np.zeros(m + 1)
    prefix_prob[1:] = np.cumsum(probs)
    prefix_sum[1:] = np.cumsum(probs * s_values)
    prefix_square[1:] = np.cumsum(probs * s_values**2)

    mass = np.zeros((m, m), dtype=float)
    mean = np.zeros((m, m), dtype=float)
    second = np.zeros((m, m), dtype=float)
    cost = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(i, m):
            block_mass = prefix_prob[j + 1] - prefix_prob[i]
            block_mean = (prefix_sum[j + 1] - prefix_sum[i]) / block_mass
            block_second = (prefix_square[j + 1] - prefix_square[i]) / block_mass
            mass[i, j] = block_mass
            mean[i, j] = block_mean
            second[i, j] = block_second
            cost[i, j] = block_mass * max(block_second - block_mean**2, 0.0)
    return mass, mean, second, cost


def solve_finite_scalar_prior_dp(
    s_values: np.ndarray,
    probs: np.ndarray | None = None,
    *,
    beta: float = 0.0,
    tol: float = 1e-10,
    decimals: int = 12,
) -> FiniteScalarPartition:
    """Solve the most-informative monotone equilibrium for a finite scalar prior."""
    if beta < 0:
        raise ValueError("beta must be nonnegative.")

    s_values, probs = aggregate_support(s_values, probs, decimals=decimals)
    m = len(s_values)
    if m == 1:
        return FiniteScalarPartition(
            s_values=s_values,
            probs=probs,
            blocks=[(0, 0)],
            posterior_means=np.array([s_values[0]], dtype=float),
            objective=0.0,
            n_intervals=1,
        )

    _, mean, _, cost = finite_prior_block_stats(s_values, probs)
    dp = np.full((m, m), np.inf, dtype=float)
    parent = np.full((m, m), -1, dtype=int)

    for j in range(m):
        dp[0, j] = cost[0, j]

    for i in range(1, m):
        for j in range(i, m):
            best_value = np.inf
            best_start = -1
            for h in range(i):
                cutoff = 0.5 * (mean[h, i - 1] + mean[i, j]) - beta
                if s_values[i - 1] <= cutoff + tol and cutoff <= s_values[i] + tol:
                    value = dp[h, i - 1] + cost[i, j]
                    if value < best_value:
                        best_value = value
                        best_start = h
            dp[i, j] = best_value
            parent[i, j] = best_start

    best_i = int(np.argmin(dp[:, m - 1]))
    best_objective = float(dp[best_i, m - 1])
    if not np.isfinite(best_objective):
        best_i = 0
        best_objective = float(cost[0, m - 1])

    blocks: list[tuple[int, int]] = []
    i = best_i
    j = m - 1
    while True:
        blocks.append((i, j))
        if i == 0:
            break
        h = int(parent[i, j])
        if h < 0:
            raise RuntimeError("Invalid DP parent while reconstructing finite-prior partition.")
        j = i - 1
        i = h
    blocks.reverse()

    posterior_means = np.array([mean[i, j] for i, j in blocks], dtype=float)
    return FiniteScalarPartition(
        s_values=s_values,
        probs=probs,
        blocks=blocks,
        posterior_means=posterior_means,
        objective=best_objective,
        n_intervals=len(blocks),
    )


def empirical_s_prior_from_weight_bank(
    weight_bank: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    weight_bank = np.asarray(weight_bank, dtype=float)
    b = np.asarray(b, dtype=float)
    if weight_bank.ndim != 2:
        raise ValueError("weight_bank must have shape (n_samples, param_dim).")
    if len(weight_bank) == 0:
        raise ValueError("weight_bank must contain at least one vector.")
    if b.ndim != 1 or weight_bank.shape[1] != len(b):
        raise ValueError("b must be one-dimensional and match the bank parameter dimension.")

    beta = float(np.linalg.norm(b))
    if beta <= 0:
        raise ValueError("Bias vector b must be nonzero.")
    b_hat = b / beta
    s_values = weight_bank @ b_hat
    probs = np.full(len(s_values), 1.0 / len(s_values), dtype=float)
    return s_values, probs, b_hat, beta


def factorized_finite_report(
    w_l_star: np.ndarray,
    b: np.ndarray,
    weight_bank: np.ndarray,
    *,
    tol: float = 1e-10,
    decimals: int = 12,
) -> FactorizedFiniteReport:
    """Compute a factorized report under an empirical finite prior over weights."""
    w_l_star = np.asarray(w_l_star, dtype=float)
    weight_bank = np.asarray(weight_bank, dtype=float)
    s, z, b_hat, beta = decompose_weight(w_l_star, b)

    s_values_raw, probs_raw, bank_b_hat, bank_beta = empirical_s_prior_from_weight_bank(weight_bank, b)
    if not np.allclose(bank_b_hat, b_hat) or not np.isclose(bank_beta, beta):
        raise RuntimeError("Inconsistent bias decomposition.")

    partition = solve_finite_scalar_prior_dp(
        s_values_raw,
        probs_raw,
        beta=beta,
        tol=tol,
        decimals=decimals,
    )
    rounded_s = float(np.round(s, decimals))
    support_index = int(np.argmin(np.abs(partition.s_values - rounded_s)))
    if not np.isclose(partition.s_values[support_index], rounded_s, atol=10.0 ** (-decimals + 2), rtol=0.0):
        raise ValueError("Realized weight is not represented in the empirical prior bank.")

    report_index = -1
    report_block = (0, 0)
    for idx, block in enumerate(partition.blocks):
        i, j = block
        if i <= support_index <= j:
            report_index = idx
            report_block = block
            break
    if report_index < 0:
        raise RuntimeError("Could not locate realized support point in finite-prior partition.")

    block_lo, block_hi = report_block
    posterior_s_mean = float(partition.posterior_means[report_index])
    posterior_w_mean = posterior_s_mean * b_hat + z
    return FactorizedFiniteReport(
        report_index=report_index,
        s=s,
        z=z,
        s_interval=(float(partition.s_values[block_lo]), float(partition.s_values[block_hi])),
        posterior_s_mean=posterior_s_mean,
        posterior_w_mean=posterior_w_mean,
        support_index=support_index,
        s_values=partition.s_values,
        probs=partition.probs,
        blocks=partition.blocks,
        posterior_s_means=partition.posterior_means,
        b_hat=b_hat,
        beta=beta,
        objective=partition.objective,
        n_intervals=partition.n_intervals,
    )
