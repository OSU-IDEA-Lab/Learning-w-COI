from __future__ import annotations

import numpy as np

from learning_w_coi.priors.gaussian import factorized_gaussian_report, gaussian_partition_diagnostics
from learning_w_coi.priors.finite import factorized_finite_report, solve_finite_scalar_prior_dp
from learning_w_coi.priors.noisy import (
    NoisyGaussianScalarProblem,
    _candidate_jacobian,
    _candidate_residuals,
)
from learning_w_coi.priors.uniform import factorized_uniform_report


def test_uniform_report_matches_notebook_example():
    report = factorized_uniform_report(
        np.array([0.6, 0.4]),
        np.array([0.03, 0.01]),
        s_min=0.0,
        s_max=1.0,
    )
    assert report.report_index == 3
    assert np.allclose(report.cutpoints, [0.0, 0.06026334, 0.24701779, 0.56026334, 1.0], atol=1e-6)
    assert np.allclose(report.s_interval, (0.5602633403898972, 1.0), atol=1e-9)


def test_gaussian_report_smoke():
    report = factorized_gaussian_report(
        w_l_star=np.array([0.6, 0.4]),
        b=np.array([0.05, 0.02]),
        s_mu=0.0,
        s_sigma=1.0,
        support=(-4.0, 4.0),
        max_intervals=6,
        tol=1e-8,
        n_restarts=5,
        random_seed=123,
    )
    assert report.n_intervals >= 1
    assert 0 <= report.report_index < report.n_intervals
    assert report.residual_max <= 1e-8


def test_gaussian_diagnostics_returns_rows():
    diagnostics = gaussian_partition_diagnostics(
        beta=np.linalg.norm(np.array([0.05, 0.02])),
        mu=0.0,
        sigma=1.0,
        support=(-4.0, 4.0),
        max_intervals=4,
        tol=1e-8,
        n_restarts=3,
        random_seed=123,
    )
    assert diagnostics["best_n"] >= 1
    assert len(diagnostics["by_n"]) == 4


def test_finite_scalar_prior_dp_splits_when_bias_is_small():
    partition = solve_finite_scalar_prior_dp(
        np.array([0.0, 1.0]),
        beta=0.0,
    )
    assert partition.blocks == [(0, 0), (1, 1)]
    assert np.allclose(partition.posterior_means, [0.0, 1.0])
    assert partition.objective == 0.0


def test_finite_scalar_prior_dp_babbles_when_bias_is_large():
    partition = solve_finite_scalar_prior_dp(
        np.array([0.0, 1.0]),
        beta=1.0,
    )
    assert partition.blocks == [(0, 1)]
    assert partition.n_intervals == 1


def test_finite_scalar_prior_dp_weakly_dominates_babbling_in_expectation():
    rng = np.random.default_rng(7)

    def expected_utility(s_values, probs, blocks, posterior_means, beta):
        total = 0.0
        for block_index, (lo, hi) in enumerate(blocks):
            block_s = s_values[lo : hi + 1]
            block_probs = probs[lo : hi + 1]
            posterior = posterior_means[block_index]
            total += np.sum(block_probs * (-(posterior - (block_s + beta)) ** 2))
        return float(total)

    for _ in range(200):
        n_support = int(rng.integers(2, 25))
        s_values = np.sort(rng.normal(size=n_support))
        probs = rng.gamma(shape=1.0, scale=1.0, size=n_support)
        probs = probs / probs.sum()
        beta = float(rng.uniform(0.0, 2.0))

        partition = solve_finite_scalar_prior_dp(s_values, probs, beta=beta)
        strategic_utility = expected_utility(
            partition.s_values,
            partition.probs,
            partition.blocks,
            partition.posterior_means,
            beta,
        )
        prior_mean = float(np.sum(partition.probs * partition.s_values))
        babbling_utility = float(
            np.sum(partition.probs * (-(prior_mean - (partition.s_values + beta)) ** 2))
        )

        assert strategic_utility + 1e-10 >= babbling_utility


def test_factorized_finite_report_from_weight_bank():
    weight_bank = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ]
    )
    report = factorized_finite_report(
        w_l_star=weight_bank[1],
        b=np.array([0.01, 0.0]),
        weight_bank=weight_bank,
    )
    assert report.n_intervals == 3
    assert report.report_index == 1
    assert np.allclose(report.posterior_w_mean, weight_bank[1])


def test_noisy_candidate_jacobian_matches_finite_difference():
    support = np.linspace(0.0, 1.0, 6)
    probs = np.full(len(support), 1.0 / len(support))
    problem = NoisyGaussianScalarProblem(
        support,
        probs,
        beta=0.08,
        sigma=0.05,
        quadrature_points=21,
    )
    x = np.array([0.18, 0.34, 0.61, 0.82])
    kwargs = {
        "problem": problem,
        "n": len(support),
        "t": 1,
        "t_prime": 1,
        "monotonic_penalty": 10.0,
    }
    jacobian = _candidate_jacobian(x, **kwargs)
    finite_difference = np.zeros_like(jacobian)
    step = 1e-6
    for index in range(len(x)):
        upper = x.copy()
        lower = x.copy()
        upper[index] += step
        lower[index] -= step
        finite_difference[:, index] = (
            _candidate_residuals(upper, **kwargs) - _candidate_residuals(lower, **kwargs)
        ) / (2.0 * step)

    assert np.allclose(jacobian, finite_difference, atol=1e-6, rtol=1e-6)
