from __future__ import annotations

import numpy as np
from sklearn.datasets import load_wine, make_classification

from learning_w_coi.experiments.models import LinearSVCWeightExtractor, TorchMLPWeightExtractor


def test_linear_svm_weight_extractor_binary():
    X, y = make_classification(
        n_samples=40,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        random_state=7,
    )
    model = LinearSVCWeightExtractor(random_state=7)
    model.fit(X, y)
    weights = model.extract_weights()
    assert weights.ndim == 1
    assert len(weights) == 6


def test_linear_svm_weight_extractor_multiclass():
    dataset = load_wine()
    X = dataset.data[:90]
    y = dataset.target[:90]
    model = LinearSVCWeightExtractor(random_state=11)
    model.fit(X, y)
    weights = model.extract_weights()
    assert weights.ndim == 1
    assert len(weights) % X.shape[1] == 0


def test_torch_mlp_extractor_returns_flat_parameter_vector():
    X, y = make_classification(
        n_samples=60,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=5,
    )
    model = TorchMLPWeightExtractor(
        input_dim=X.shape[1],
        output_dim=len(np.unique(y)),
        hidden_dim=8,
        max_epochs=5,
        early_stopping_patience=2,
        random_state=5,
    )
    model.fit(X, y)
    predictions = model.predict(X)
    weights = model.extract_weights()
    assert predictions.shape == (len(X),)
    assert weights.ndim == 1
    assert len(weights) > X.shape[1]
