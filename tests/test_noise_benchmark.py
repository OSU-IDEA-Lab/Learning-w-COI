from __future__ import annotations

import numpy as np
import pandas as pd

from learning_w_coi.data import DatasetSpec
from learning_w_coi.experiments.noise_benchmark import (
    NoiseBenchmarkConfig,
    run_noise_benchmark,
    write_noise_benchmark_outputs,
)
from learning_w_coi.priors.noisy import solve_noisy_gaussian_scalar


def test_noisy_scalar_solver_smoke():
    solution = solve_noisy_gaussian_scalar(
        np.array([0.0, 1.0]),
        np.array([0.5, 0.5]),
        beta=0.05,
        sigma=0.1,
        solver_restarts=2,
        quadrature_points=15,
        random_seed=123,
    )
    assert solution.reports.shape == (2,)
    assert solution.solver_attempts >= 1
    assert np.all((0.0 <= solution.reports) & (solution.reports <= 1.0))


def test_noise_benchmark_smoke(tmp_path):
    rng = np.random.default_rng(123)
    frame = pd.DataFrame(rng.normal(size=(72, 6)), columns=[f"x{i}" for i in range(6)])
    frame["segment"] = np.resize(["a", "b", "c"], len(frame))
    frame["label"] = np.resize(["low", "medium", "high"], len(frame))
    path = tmp_path / "noise_local.csv"
    frame.to_csv(path, index=False)

    config = NoiseBenchmarkConfig(
        datasets=(DatasetSpec(name="noise_local", path=str(path), target="label"),),
        model="linear_svm",
        k_runs=1,
        output_dir=tmp_path,
        prior_bank_dir=tmp_path / "prior_banks",
        run_id="noise_test",
        noise_prior_types=("finite_uniform",),
        empirical_prior_samples=4,
        compressed_support=3,
        compressed_supports=(2, 3),
        noise_sigmas=(0.05,),
        solver_restarts=2,
        quadrature_points=15,
        show_progress=False,
    )
    raw, summary = run_noise_benchmark(config)
    assert set(raw["outcome"]) == {"full_revelation", "babbling", "noisy_report"}
    assert set(raw["prior_type"]) == {"finite_uniform"}
    assert set(raw["empirical_prior_samples"]) == {0}
    assert set(raw["requested_compressed_support"]) == {2, 3}
    assert set(
        [
            "accuracy",
            "accuracy_loss",
            "utility",
            "time_solver",
            "paper_time",
            "time_support_prepare",
            "time_prior_total",
            "support_source_dim",
        ]
    ).issubset(raw.columns)
    assert len(summary) == 6

    written = write_noise_benchmark_outputs(raw, summary, config=config)
    assert written["data_files"]
    assert written["config_file"].exists()
    assert written["manifest_file"].exists()
    assert tmp_path.joinpath("noise", "noise_test", "noise_local", "linear_svm", "noise_raw.csv").exists()
