from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_wine

from learning_w_coi.data import DatasetSpec
from learning_w_coi.experiments.benchmark import ExperimentConfig, run_benchmark, write_benchmark_outputs


def test_run_benchmark_smoke_builtin(tmp_path):
    config = ExperimentConfig(
        datasets=("wine",),
        models=("linear_svm",),
        priors=("uniform", "truncated_gaussian"),
        pca_dims=(2,),
        k_runs=1,
        output_dir=tmp_path,
        max_intervals=3,
        solver_restarts=1,
    )
    raw_results, summary_results = run_benchmark(config)
    assert set(["dataset", "model", "prior", "pca_dim", "time_total", "accuracy"]).issubset(raw_results.columns)
    assert len(raw_results) == 2
    assert len(summary_results) == 2

    written = write_benchmark_outputs(raw_results, summary_results, config=config)
    assert written["data_files"]
    assert written["plot_files"]


def test_run_benchmark_smoke_local_dataset(tmp_path):
    dataset = load_wine(as_frame=True)
    frame = dataset.frame.copy().rename(columns={"target": "label"})
    path = tmp_path / "wine_local.csv"
    frame.to_csv(path, index=False)

    config = ExperimentConfig(
        datasets=(DatasetSpec(name="wine_local", path=str(path), target="label"),),
        models=("torch_mlp",),
        priors=("uniform",),
        pca_dims=(2,),
        k_runs=1,
        output_dir=tmp_path,
        mlp_hidden_dim=8,
        mlp_max_epochs=5,
        mlp_early_stopping_patience=2,
        max_intervals=3,
        solver_restarts=1,
    )
    raw_results, summary_results = run_benchmark(config)
    assert list(raw_results["dataset"].unique()) == ["wine_local"]
    assert list(summary_results["prior"].unique()) == ["uniform"]
