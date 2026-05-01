from __future__ import annotations

import numpy as np

from learning_w_coi.priors.gaussian import factorized_gaussian_report, gaussian_partition_diagnostics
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
