#!/usr/bin/env python3
"""Measure prediction-level changes in the matched support-50 reruns.

The benchmark saved the empirical weight bank, conflict vector, and posterior
conflict coordinate for every outcome.  These artifacts are sufficient to
reconstruct the full reported weight vector without rerunning the reporting
algorithm.  This script rebuilds the original test split and evaluates the
original, non-strategic, and strategic models on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from learning_w_coi.data import (  # noqa: E402
    build_preprocessor,
    encode_classification_targets,
    load_dataset,
    transform_features,
)
from learning_w_coi.experiments.models import (  # noqa: E402
    LinearSVCWeightExtractor,
    TorchMLPWeightExtractor,
)


ANALYSIS_DIR = ROOT / "data" / "results" / "seeded_full_reruns_20261025" / "analysis"
OUTPUT_DIR = ANALYSIS_DIR / "prediction_changes"
RAW_FILES = (
    ANALYSIS_DIR / "svm_full_rerun_raw_combined.csv",
    ANALYSIS_DIR / "mlp_full_rerun_raw_combined.csv",
)
DATASET_INDEX = {
    "credit_approval": 0,
    "adult": 1,
    "prosper": 2,
    "bar_pass_prediction": 3,
}
DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "bar_pass_prediction": "School Admission",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}
FAVORABLE_LABELS = {
    "credit_approval": "+",
    "adult": ">50K",
    "bar_pass_prediction": "1",
}
BASE_SEED = 10123


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _load_bank_base(path: str | Path) -> np.ndarray:
    with np.load(_resolve(path), allow_pickle=False) as payload:
        return np.asarray(payload["weights"][0], dtype=float)


def _load_conflict(path: str | Path) -> np.ndarray:
    with np.load(_resolve(path), allow_pickle=False) as payload:
        return np.asarray(payload["conflict_vector"], dtype=float)


def _reported_weight(base: np.ndarray, conflict: np.ndarray, posterior_s: float) -> np.ndarray:
    beta = float(np.linalg.norm(conflict))
    if beta <= 0.0:
        raise ValueError("Conflict vector must be nonzero.")
    direction = conflict / beta
    residual = base - float(base @ direction) * direction
    return residual + float(posterior_s) * direction


def _prepare_trial(dataset_name: str, model_name: str, run: int, bank_path: str):
    random_state = BASE_SEED + DATASET_INDEX[dataset_name] * 100000 + int(run)
    dataset = load_dataset(dataset_name, cache_dir=ROOT / "data" / "raw")
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=0.25,
        stratify=dataset.y,
        random_state=random_state,
    )
    preprocessor = build_preprocessor(X_train)
    X_train_model, X_test_model = transform_features(preprocessor, X_train, X_test)
    encoder, y_train_encoded, y_test_encoded = encode_classification_targets(y_train, y_test)
    base = _load_bank_base(bank_path)

    if model_name == "linear_svm":
        extractor = LinearSVCWeightExtractor(random_state=random_state)
        extractor.fit(X_train_model, y_train_encoded)
        np.testing.assert_allclose(extractor.extract_weights(), base, rtol=0.0, atol=0.0)
    elif model_name == "torch_mlp":
        extractor = TorchMLPWeightExtractor(
            input_dim=X_train_model.shape[1],
            output_dim=int(len(np.unique(y_train_encoded))),
            hidden_dim=32,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return extractor, X_test_model, y_test_encoded, encoder.classes_, base


def _evaluate_svm(extractor, X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
    coef = np.asarray(weights, dtype=float).reshape(extractor.model.coef_.shape)
    logits = X @ coef.T + np.asarray(extractor.model.intercept_, dtype=float)
    if coef.shape[0] == 1:
        predictions = (logits[:, 0] >= 0.0).astype(int)
    else:
        predictions = np.argmax(logits, axis=1)
    return predictions, logits, None


def _evaluate_mlp(extractor, X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vector = torch.tensor(np.asarray(weights, dtype=float), dtype=torch.float32)
    torch.nn.utils.vector_to_parameters(vector, extractor.model.parameters())
    extractor.model.eval()
    with torch.no_grad():
        logits_tensor = extractor.model(torch.tensor(X, dtype=torch.float32))
        probabilities_tensor = torch.softmax(logits_tensor, dim=1)
    logits = logits_tensor.cpu().numpy().astype(float)
    probabilities = probabilities_tensor.cpu().numpy().astype(float)
    predictions = np.argmax(logits, axis=1)
    return predictions, logits, probabilities


def _evaluate(extractor, model_name: str, X: np.ndarray, weights: np.ndarray):
    if model_name == "linear_svm":
        return _evaluate_svm(extractor, X, weights)
    return _evaluate_mlp(extractor, X, weights)


def _score_scale(logits: np.ndarray) -> np.ndarray:
    scale = np.std(logits, axis=0, ddof=0)
    return np.maximum(scale, 1e-12)


def main() -> None:
    raw = pd.concat([pd.read_csv(path) for path in RAW_FILES], ignore_index=True)
    keys = ["model", "dataset", "run"]
    prepared: dict[tuple[str, str, int], tuple] = {}
    output_rows: list[dict[str, object]] = []

    for key_values, trial_rows in raw.groupby(keys, sort=True):
        model_name, dataset_name, run = key_values
        exemplar = trial_rows.iloc[0]
        trial = _prepare_trial(
            str(dataset_name),
            str(model_name),
            int(run),
            str(exemplar["prior_bank_path"]),
        )
        prepared[(str(model_name), str(dataset_name), int(run))] = trial

    for _, row in raw.iterrows():
        model_name = str(row["model"])
        dataset_name = str(row["dataset"])
        run = int(row["run"])
        extractor, X_test, y_test, class_labels, base = prepared[(model_name, dataset_name, run)]
        conflict = _load_conflict(row["conflict_vector_path"])
        weights = _reported_weight(base, conflict, float(row["posterior_s"]))

        base_predictions, base_logits, base_probabilities = _evaluate(
            extractor, model_name, X_test, base
        )
        predictions, logits, probabilities = _evaluate(extractor, model_name, X_test, weights)
        computed_accuracy = float(accuracy_score(y_test, predictions))
        if not np.isclose(computed_accuracy, float(row["accuracy"]), rtol=0.0, atol=1e-12):
            raise RuntimeError(
                f"Accuracy replay mismatch for {model_name}/{dataset_name}/run={run}/"
                f"bias={row['bias_scale']}/outcome={row['outcome']}: "
                f"saved={row['accuracy']}, replay={computed_accuracy}"
            )

        standardized_change = np.abs(logits - base_logits) / _score_scale(base_logits)
        result: dict[str, object] = {
            "model": model_name,
            "dataset": dataset_name,
            "run": run,
            "bias_scale": float(row["bias_scale"]),
            "outcome": str(row["outcome"]),
            "accuracy": computed_accuracy,
            "accuracy_change_pp": 100.0
            * (computed_accuracy - float(accuracy_score(y_test, base_predictions))),
            "label_flip_rate": float(np.mean(predictions != base_predictions)),
            "standardized_score_change": float(np.mean(standardized_change)),
            "mean_abs_logit_change": float(np.mean(np.abs(logits - base_logits))),
            "approval_score_kind": "",
            "approval_score": np.nan,
            "approval_score_change": np.nan,
            "mean_abs_approval_score_change": np.nan,
            "approval_rate": np.nan,
            "approval_rate_change_pp": np.nan,
            "mean_predicted_prosper_score": np.nan,
            "mean_predicted_prosper_score_change": np.nan,
            "mean_abs_probability_change": np.nan,
        }

        if probabilities is not None and base_probabilities is not None:
            result["mean_abs_probability_change"] = float(
                np.mean(np.abs(probabilities - base_probabilities))
            )

        if dataset_name in FAVORABLE_LABELS:
            favorable_label = FAVORABLE_LABELS[dataset_name]
            matches = np.flatnonzero(np.asarray(class_labels, dtype=str) == favorable_label)
            if len(matches) != 1:
                raise RuntimeError(f"Could not locate favorable label {favorable_label!r}.")
            favorable_index = int(matches[0])
            base_rate = float(np.mean(base_predictions == favorable_index))
            result["approval_rate"] = float(np.mean(predictions == favorable_index))
            result["approval_rate_change_pp"] = 100.0 * (
                float(result["approval_rate"]) - base_rate
            )

            if model_name == "linear_svm":
                sign = 1.0 if favorable_index == 1 else -1.0
                base_scores = sign * base_logits[:, 0]
                scores = sign * logits[:, 0]
                result["approval_score_kind"] = "SVM favorable-class margin"
            else:
                base_scores = base_probabilities[:, favorable_index]
                scores = probabilities[:, favorable_index]
                result["approval_score_kind"] = "MLP favorable-class probability"
            result["approval_score"] = float(np.mean(scores))
            result["approval_score_change"] = float(np.mean(scores - base_scores))
            result["mean_abs_approval_score_change"] = float(
                np.mean(np.abs(scores - base_scores))
            )
        else:
            numeric_labels = np.asarray(class_labels, dtype=float)
            base_values = numeric_labels[base_predictions]
            values = numeric_labels[predictions]
            result["mean_predicted_prosper_score"] = float(np.mean(values))
            result["mean_predicted_prosper_score_change"] = float(
                np.mean(values - base_values)
            )

        output_rows.append(result)

    trial_metrics = pd.DataFrame(output_rows).sort_values(
        ["model", "dataset", "bias_scale", "run", "outcome"]
    )
    summary = (
        trial_metrics.groupby(["model", "dataset", "outcome"], sort=True)
        .agg(
            n_trials=("run", "size"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_change_pp_mean=("accuracy_change_pp", "mean"),
            accuracy_change_pp_std=("accuracy_change_pp", "std"),
            label_flip_rate_mean=("label_flip_rate", "mean"),
            label_flip_rate_std=("label_flip_rate", "std"),
            standardized_score_change_mean=("standardized_score_change", "mean"),
            standardized_score_change_std=("standardized_score_change", "std"),
            approval_score_mean=("approval_score", "mean"),
            approval_score_change_mean=("approval_score_change", "mean"),
            approval_score_change_std=("approval_score_change", "std"),
            mean_abs_approval_score_change_mean=("mean_abs_approval_score_change", "mean"),
            approval_rate_mean=("approval_rate", "mean"),
            approval_rate_change_pp_mean=("approval_rate_change_pp", "mean"),
            approval_rate_change_pp_std=("approval_rate_change_pp", "std"),
            prosper_score_mean=("mean_predicted_prosper_score", "mean"),
            prosper_score_change_mean=("mean_predicted_prosper_score_change", "mean"),
            prosper_score_change_std=("mean_predicted_prosper_score_change", "std"),
            mean_abs_probability_change_mean=("mean_abs_probability_change", "mean"),
        )
        .reset_index()
    )
    summary["model_label"] = summary["model"].map(MODEL_LABELS)
    summary["dataset_label"] = summary["dataset"].map(DATASET_LABELS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trial_metrics.to_csv(OUTPUT_DIR / "prediction_changes_by_trial.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "prediction_changes_summary.csv", index=False)

    strategic = summary[summary["outcome"].eq("report")].copy()
    columns = [
        "model_label",
        "dataset_label",
        "accuracy_change_pp_mean",
        "label_flip_rate_mean",
        "standardized_score_change_mean",
        "approval_score_change_mean",
        "mean_abs_approval_score_change_mean",
        "approval_rate_change_pp_mean",
        "prosper_score_change_mean",
        "mean_abs_probability_change_mean",
    ]
    print(strategic[columns].to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nWrote {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
