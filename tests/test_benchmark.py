from __future__ import annotations

import numpy as np
import pandas as pd

from learning_w_coi.data import DatasetSpec
from learning_w_coi.experiments.benchmark import (
    ExperimentConfig,
    _estimate_empirical_weight_bank,
    _make_extractor,
    run_benchmark,
    write_benchmark_outputs,
)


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
            "outcome",
            "time_total",
            "accuracy",
            "accuracy_loss",
            "utility",
            "utility_loss_vs_full",
        ]
    ).issubset(raw_results.columns)
    assert set(["outcome", "accuracy_mean", "utility_loss_vs_full_mean"]).issubset(summary_results.columns)
    assert set(raw_results["outcome"]) == {"full_revelation", "babbling", "report"}
    assert len(raw_results) == 6
    assert len(summary_results) == 6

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
    report_rows = raw_results[raw_results["outcome"].eq("report")]
    assert int(report_rows.iloc[0]["empirical_prior_samples"]) >= 1
    assert report_rows.iloc[0]["time_prior_estimate"] >= 0.0
    assert 0.0 <= report_rows.iloc[0]["accuracy"] <= 1.0
    assert len(summary_results) == 3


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
    assert set(raw_results["outcome"]) == {"full_revelation", "babbling", "report"}
    assert len(summary_results) == 6


def test_empirical_prior_bank_reuses_shared_larger_bank_across_experiment_types(tmp_path):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(48, 5))
    y = np.resize([0, 1, 2], X.shape[0])
    config_save = ExperimentConfig(
        models=("linear_svm",),
        empirical_prior_samples=5,
        prior_bank_dir=tmp_path / "prior_banks",
        show_progress=False,
    )
    extractor = _make_extractor(
        "linear_svm",
        config=config_save,
        input_dim=X.shape[1],
        output_dim=int(len(np.unique(y))),
        random_state=123,
    )
    extractor.fit(X, y)

    saved_bank, _, saved_path, saved_hit = _estimate_empirical_weight_bank(
        base_weight_vector=extractor.extract_weights(),
        model_name="linear_svm",
        X_train=X,
        y_train=y,
        config=config_save,
        random_state=50123,
        progress_label="local/linear_svm/full/run=0",
        cache_metadata={
            "experiment_type": "standard",
            "dataset": "local",
            "run": 0,
            "representation": "full",
        },
    )

    config_reuse = ExperimentConfig(
        models=("linear_svm",),
        empirical_prior_samples=3,
        prior_bank_dir=tmp_path / "prior_banks",
        show_progress=False,
    )
    loaded_bank, _, loaded_path, loaded_hit = _estimate_empirical_weight_bank(
        base_weight_vector=extractor.extract_weights(),
        model_name="linear_svm",
        X_train=X,
        y_train=y,
        config=config_reuse,
        random_state=50123,
        progress_label="local/linear_svm/full/run=0",
        cache_metadata={
            "experiment_type": "noise",
            "dataset": "local",
            "run": 0,
            "representation": "full",
        },
    )

    assert saved_path is not None
    assert "shared" in saved_path.parts
    assert not saved_hit
    assert loaded_hit
    assert loaded_path == saved_path
    assert loaded_bank.shape[0] == 3
    np.testing.assert_allclose(loaded_bank, saved_bank[:3])


def test_empirical_prior_bank_reuses_legacy_standard_bank_for_noise_request(tmp_path):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(48, 5))
    y = np.resize([0, 1, 2], X.shape[0])
    config_save = ExperimentConfig(
        models=("linear_svm",),
        empirical_prior_samples=5,
        prior_bank_dir=tmp_path / "prior_banks",
        show_progress=False,
    )
    extractor = _make_extractor(
        "linear_svm",
        config=config_save,
        input_dim=X.shape[1],
        output_dim=int(len(np.unique(y))),
        random_state=123,
    )
    extractor.fit(X, y)
    base_weight = extractor.extract_weights()

    saved_bank, _, saved_path, _ = _estimate_empirical_weight_bank(
        base_weight_vector=base_weight,
        model_name="linear_svm",
        X_train=X,
        y_train=y,
        config=config_save,
        random_state=50123,
        progress_label="local/linear_svm/full/run=0",
        cache_metadata={
            "experiment_type": "standard",
            "dataset": "local",
            "run": 0,
            "representation": "full",
        },
    )
    assert saved_path is not None
    legacy_path = tmp_path / "prior_banks" / "standard" / "local" / "linear_svm" / saved_path.name
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.rename(legacy_path)

    config_reuse = ExperimentConfig(
        models=("linear_svm",),
        empirical_prior_samples=3,
        prior_bank_dir=tmp_path / "prior_banks",
        show_progress=False,
    )
    loaded_bank, _, loaded_path, loaded_hit = _estimate_empirical_weight_bank(
        base_weight_vector=base_weight,
        model_name="linear_svm",
        X_train=X,
        y_train=y,
        config=config_reuse,
        random_state=50123,
        progress_label="local/linear_svm/full/run=0",
        cache_metadata={
            "experiment_type": "noise",
            "dataset": "local",
            "run": 0,
            "representation": "full",
        },
    )

    assert loaded_hit
    assert loaded_path == legacy_path
    np.testing.assert_allclose(loaded_bank, saved_bank[:3])


def test_empirical_prior_bank_replaces_stale_first_weight(tmp_path):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(48, 5))
    y = np.resize([0, 1, 2], X.shape[0])
    config_save = ExperimentConfig(
        models=("linear_svm",),
        empirical_prior_samples=5,
        prior_bank_dir=tmp_path / "prior_banks",
        show_progress=False,
    )
    extractor = _make_extractor(
        "linear_svm",
        config=config_save,
        input_dim=X.shape[1],
        output_dim=int(len(np.unique(y))),
        random_state=123,
    )
    extractor.fit(X, y)
    base_weight = extractor.extract_weights()

    saved_bank, _, saved_path, _ = _estimate_empirical_weight_bank(
        base_weight_vector=base_weight,
        model_name="linear_svm",
        X_train=X,
        y_train=y,
        config=config_save,
        random_state=50123,
        progress_label="local/linear_svm/full/run=0",
        cache_metadata={
            "experiment_type": "standard",
            "dataset": "local",
            "run": 0,
            "representation": "full",
        },
    )
    assert saved_path is not None
    legacy_path = tmp_path / "prior_banks" / "standard" / "local" / "linear_svm" / saved_path.name
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.rename(legacy_path)

    stale_base_weight = base_weight.copy()
    stale_base_weight[0] += 1.0
    config_reuse = ExperimentConfig(
        models=("linear_svm",),
        empirical_prior_samples=3,
        prior_bank_dir=tmp_path / "prior_banks",
        show_progress=False,
    )
    loaded_bank, _, loaded_path, loaded_hit = _estimate_empirical_weight_bank(
        base_weight_vector=stale_base_weight,
        model_name="linear_svm",
        X_train=X,
        y_train=y,
        config=config_reuse,
        random_state=50123,
        progress_label="local/linear_svm/full/run=0",
        cache_metadata={
            "experiment_type": "noise",
            "dataset": "local",
            "run": 0,
            "representation": "full",
        },
    )

    assert loaded_hit
    assert loaded_path == legacy_path
    np.testing.assert_allclose(loaded_bank[0], stale_base_weight)
    np.testing.assert_allclose(loaded_bank[1:], saved_bank[1:3])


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
