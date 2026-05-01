"""Dataset loading and preprocessing utilities."""

from learning_w_coi.data.loaders import load_dataset
from learning_w_coi.data.preprocess import (
    build_preprocessor,
    encode_classification_targets,
    transform_features,
)
from learning_w_coi.data.types import DatasetBundle, DatasetSpec

__all__ = [
    "DatasetBundle",
    "DatasetSpec",
    "build_preprocessor",
    "encode_classification_targets",
    "load_dataset",
    "transform_features",
]
