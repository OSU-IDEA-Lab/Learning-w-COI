#!/usr/bin/env python3
"""Measure prediction changes for support-10 Greedy at alpha=2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_main_support50_prediction_changes import (  # noqa: E402
    DATASET_LABELS,
    FAVORABLE_LABELS,
    MODEL_LABELS,
    _evaluate,
    _prepare_trial,
    _resolve,
    _score_scale,
)


INPUT_DIR = ROOT / "data" / "results" / "support10_conflict_sweep_20261026"
RAW_PATH = INPUT_DIR / "support10_conflict_sweep_raw.csv"
OUTPUT_DIR = INPUT_DIR / "prediction_changes_alpha2"
ALPHA = 2.0


def _outcome_weights(payload: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    support = np.asarray(payload["support"], dtype=float)
    greedy_assignment = np.asarray(payload["greedy_assignment"], dtype=int)
    greedy_means = np.asarray(payload["greedy_posterior_means"], dtype=float)
    optimal_assignment = np.asarray(payload["optimal_assignment"], dtype=int)
    optimal_means = np.asarray(payload["optimal_posterior_means"], dtype=float)
    uninformative_means = np.asarray(payload["uninformative_posterior_means"], dtype=float)
    return {
        "original": support[0],
        "non_strategic": uninformative_means[0],
        "greedy": greedy_means[int(greedy_assignment[0])],
        "optimal": optimal_means[int(optimal_assignment[0])],
    }


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    raw = raw[np.isclose(raw["alpha"], ALPHA)].copy()
    if len(raw) != 96:
        raise RuntimeError(f"Expected 96 alpha=2 trials, found {len(raw)}.")

    prepared: dict[tuple[str, str, int], tuple] = {}
    for key_values, group in raw.groupby(["model", "dataset", "run"], sort=True):
        model_name, dataset_name, run = key_values
        prepared[(str(model_name), str(dataset_name), int(run))] = _prepare_trial(
            str(dataset_name),
            str(model_name),
            int(run),
            str(group.iloc[0]["prior_bank_path"]),
        )

    rows: list[dict[str, object]] = []
    for trial in raw.itertuples(index=False):
        model_name = str(trial.model)
        dataset_name = str(trial.dataset)
        run = int(trial.run)
        extractor, X_test, y_test, class_labels, saved_base = prepared[
            (model_name, dataset_name, run)
        ]
        with np.load(_resolve(trial.artifact_path), allow_pickle=False) as payload:
            outcome_weights = _outcome_weights(payload)
        np.testing.assert_allclose(outcome_weights["original"], saved_base, rtol=0.0, atol=0.0)

        base_predictions, base_logits, base_probabilities = _evaluate(
            extractor, model_name, X_test, saved_base
        )
        base_accuracy = float(accuracy_score(y_test, base_predictions))
        score_scale = _score_scale(base_logits)

        for outcome, weights in outcome_weights.items():
            predictions, logits, probabilities = _evaluate(
                extractor, model_name, X_test, weights
            )
            result: dict[str, object] = {
                "model": model_name,
                "dataset": dataset_name,
                "run": run,
                "direction_index": int(trial.direction_index),
                "matched_trial": str(trial.matched_trial),
                "alpha": ALPHA,
                "outcome": outcome,
                "accuracy": float(accuracy_score(y_test, predictions)),
                "accuracy_change_pp": 100.0
                * (float(accuracy_score(y_test, predictions)) - base_accuracy),
                "label_flip_rate": float(np.mean(predictions != base_predictions)),
                "standardized_score_change": float(
                    np.mean(np.abs(logits - base_logits) / score_scale)
                ),
                "mean_abs_logit_change": float(np.mean(np.abs(logits - base_logits))),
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
                rate = float(np.mean(predictions == favorable_index))
                result["approval_rate"] = rate
                result["approval_rate_change_pp"] = 100.0 * (rate - base_rate)

                if model_name == "linear_svm":
                    sign = 1.0 if favorable_index == 1 else -1.0
                    base_scores = sign * base_logits[:, 0]
                    scores = sign * logits[:, 0]
                else:
                    base_scores = base_probabilities[:, favorable_index]
                    scores = probabilities[:, favorable_index]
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

            rows.append(result)

    by_trial = pd.DataFrame(rows).sort_values(
        ["model", "dataset", "direction_index", "run", "outcome"]
    )
    summary = (
        by_trial.groupby(["model", "dataset", "outcome"], sort=True)
        .agg(
            n_trials=("run", "size"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_change_pp_mean=("accuracy_change_pp", "mean"),
            accuracy_change_pp_std=("accuracy_change_pp", "std"),
            label_flip_rate_mean=("label_flip_rate", "mean"),
            label_flip_rate_std=("label_flip_rate", "std"),
            label_flip_rate_max=("label_flip_rate", "max"),
            standardized_score_change_mean=("standardized_score_change", "mean"),
            approval_score_change_mean=("approval_score_change", "mean"),
            mean_abs_approval_score_change_mean=("mean_abs_approval_score_change", "mean"),
            approval_rate_mean=("approval_rate", "mean"),
            approval_rate_change_pp_mean=("approval_rate_change_pp", "mean"),
            approval_rate_change_pp_std=("approval_rate_change_pp", "std"),
            prosper_score_mean=("mean_predicted_prosper_score", "mean"),
            prosper_score_change_mean=("mean_predicted_prosper_score_change", "mean"),
            mean_abs_probability_change_mean=("mean_abs_probability_change", "mean"),
        )
        .reset_index()
    )
    summary["model_label"] = summary["model"].map(MODEL_LABELS)
    summary["dataset_label"] = summary["dataset"].map(DATASET_LABELS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    by_trial.to_csv(OUTPUT_DIR / "prediction_changes_by_trial.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "prediction_changes_summary.csv", index=False)

    selected = summary[summary["outcome"].isin(["greedy", "optimal"])].copy()
    print(
        selected[
            [
                "model_label",
                "dataset_label",
                "outcome",
                "accuracy_change_pp_mean",
                "label_flip_rate_mean",
                "label_flip_rate_max",
                "approval_score_change_mean",
                "mean_abs_approval_score_change_mean",
                "approval_rate_change_pp_mean",
                "prosper_score_change_mean",
                "mean_abs_probability_change_mean",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )
    print(f"\nWrote {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
