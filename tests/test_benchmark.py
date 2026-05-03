from __future__ import annotations

import numpy as np
import pandas as pd

from learning_w_coi.data import DatasetSpec
from learning_w_coi.experiments.benchmark import ExperimentConfig, run_benchmark, write_benchmark_outputs


def _write_multiclass_dataset(path, *, rows: int = 72, features: int = 8) -> None:
    rng = np.random.default_rng(123)
    frame = pd.DataFrame(rng.normal(size=(rows, features)), columns=[f"x{i}" for i in range(features)])
    frame["employment"] = np.resize(["employed", "self", "other"], rows)
    frame["label"] = np.resize(["low", "medium", "high"], rows)
    frame.to_csv(path, index=False)


def test_run_benchmark_smoke_builtin(tmp_path):
    path = tmp_path / "prosperLoanData.csv"
    frame = pd.DataFrame(
        {
            "LoanOriginalAmount": np.linspace(1000, 12000, 72),
            "BorrowerRate": np.linspace(0.04, 0.32, 72),
            "EmploymentStatus": np.resize(["Employed", "Self-employed", "Other"], 72),
            "ProsperScore": np.resize([1.0, 4.0, 7.0, 11.0], 72),
        }
    )
    frame.to_csv(path, index=False)

    config = ExperimentConfig(
        datasets=("prosper",),
        models=("linear_svm",),
        priors=("uniform", "truncated_gaussian"),
        pca_dims=(2,),
        k_runs=1,
        cache_dir=tmp_path,
        output_dir=tmp_path,
        prior_bank_dir=tmp_path / "prior_banks",
        run_id="standard_test",
        max_intervals=3,
        solver_restarts=1,
    )
    raw_results, summary_results = run_benchmark(config)
    assert set(
        [
            "dataset",
            "model",
            "prior",
            "pca_dim",
            "time_total",
            "accuracy_true",
            "accuracy_reported",
            "utility_loss",
        ]
    ).issubset(raw_results.columns)
    assert set(["accuracy_reported_mean", "utility_loss_mean"]).issubset(summary_results.columns)
    assert len(raw_results) == 2
    assert len(summary_results) == 2

    written = write_benchmark_outputs(raw_results, summary_results, config=config)
    assert written["data_files"]
    assert written["plot_files"]
    assert written["config_file"].exists()
    assert written["manifest_file"].exists()
    assert tmp_path.joinpath("standard", "standard_test", "prosper", "linear_svm", "benchmark_raw.csv").exists()
    assert tmp_path.joinpath("standard", "standard_test", "prosper", "linear_svm", "benchmark_summary.csv").exists()


def test_run_benchmark_smoke_local_dataset(tmp_path):
    path = tmp_path / "loan_local.csv"
    _write_multiclass_dataset(path)

    config = ExperimentConfig(
        datasets=(DatasetSpec(name="loan_local", path=str(path), target="label"),),
        models=("torch_mlp",),
        priors=("uniform",),
        pca_dims=(2,),
        k_runs=1,
        output_dir=tmp_path,
        prior_bank_dir=tmp_path / "prior_banks",
        mlp_hidden_dim=8,
        mlp_max_epochs=5,
        mlp_early_stopping_patience=2,
        max_intervals=3,
        solver_restarts=1,
    )
    raw_results, summary_results = run_benchmark(config)
    assert list(raw_results["dataset"].unique()) == ["loan_local"]
    assert list(summary_results["prior"].unique()) == ["uniform"]


def test_run_benchmark_smoke_real_world_prior(tmp_path):
    path = tmp_path / "loan_local.csv"
    _write_multiclass_dataset(path)

    config = ExperimentConfig(
        datasets=(DatasetSpec(name="loan_local", path=str(path), target="label"),),
        models=("linear_svm",),
        priors=("real_world_prior",),
        pca_dims=(2,),
        k_runs=1,
        output_dir=tmp_path,
        prior_bank_dir=tmp_path / "prior_banks",
        empirical_prior_samples=3,
    )
    raw_results, summary_results = run_benchmark(config)
    assert list(raw_results["prior"].unique()) == ["real_world_prior"]
    assert int(raw_results.loc[0, "empirical_prior_samples"]) >= 1
    assert raw_results.loc[0, "time_prior_estimate"] >= 0.0
    assert 0.0 <= raw_results.loc[0, "accuracy_reported"] <= 1.0
    assert len(summary_results) == 1


def test_run_benchmark_full_representation_support_sweep(tmp_path):
    path = tmp_path / "loan_local.csv"
    _write_multiclass_dataset(path)

    config = ExperimentConfig(
        datasets=(DatasetSpec(name="loan_local", path=str(path), target="label"),),
        models=("linear_svm",),
        priors=("real_world_prior",),
        use_pca=False,
        k_runs=1,
        output_dir=tmp_path,
        prior_bank_dir=tmp_path / "prior_banks",
        empirical_prior_samples=4,
        empirical_support_sizes=(2, 4),
    )
    raw_results, summary_results = run_benchmark(config)
    assert set(raw_results["representation"]) == {"full"}
    assert set(raw_results["requested_pca_dim"]) == {0}
    assert set(raw_results["pca_dim"]) == {0}
    assert set(raw_results["requested_empirical_support"]) == {2, 4}
    assert len(summary_results) == 2


def test_run_benchmark_clamps_pca_dim_to_train_split(tmp_path):
    rng = np.random.default_rng(123)
    frame = pd.DataFrame(rng.normal(size=(60, 50)), columns=[f"x{i}" for i in range(50)])
    frame["label"] = np.tile([0, 1], 30)
    path = tmp_path / "wide_local.csv"
    frame.to_csv(path, index=False)

    config = ExperimentConfig(
        datasets=(DatasetSpec(name="wide_local", path=str(path), target="label"),),
        models=("linear_svm",),
        priors=("uniform",),
        pca_dims=(46,),
        test_size=0.25,
        k_runs=1,
        output_dir=tmp_path,
        prior_bank_dir=tmp_path / "prior_banks",
    )
    raw_results, _ = run_benchmark(config)
    assert int(raw_results.loc[0, "requested_pca_dim"]) == 46
    assert int(raw_results.loc[0, "pca_dim"]) == 45
