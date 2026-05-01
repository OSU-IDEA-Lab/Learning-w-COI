"""Reusable benchmark framework for learning with COI priors."""

from learning_w_coi.data import DatasetBundle, DatasetSpec, load_dataset
from learning_w_coi.experiments import ExperimentConfig, run_benchmark

__all__ = [
    "DatasetBundle",
    "DatasetSpec",
    "ExperimentConfig",
    "load_dataset",
    "run_benchmark",
]
