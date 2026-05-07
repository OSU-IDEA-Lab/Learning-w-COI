#!/usr/bin/env python3
"""Verify empirical finite-prior best-response inequalities.

This script reconstructs the noiseless finite-prior DP partition used in the
absolute-bias support-100 experiment and checks two notions of incentive
compatibility:

1. scalar_lift: the factorized lifted check, where the agreement component z is
   revealed and each atom compares scalar posterior means along b_hat.
2. full_block: a stricter finite empirical check, where each scalar block is
   assigned a single posterior mean vector over all empirical atoms in the block.

The second check is the literal O(nk) inequality over the finite support.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from learning_w_coi.priors.finite import solve_finite_scalar_prior_dp  # noqa: E402


DEFAULT_RAW = (
    ROOT
    / "data"
    / "results"
    / "noiseless"
    / "analysis_bias_sweep_abs_support50"
    / "bias_sweep_abs_support50_raw_combined.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "data"
    / "results"
    / "noiseless"
    / "analysis_bias_sweep_abs_support50"
    / "best_response_verification"
)


def _sample_random_bias(
    rng: np.random.Generator,
    dim: int,
    bias_norm: float,
) -> np.ndarray:
    vector = rng.normal(size=dim)
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm == 0.0:
        vector[0] = 1.0
        vector_norm = 1.0
    return bias_norm * vector / vector_norm


def _load_weight_bank(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=True) as payload:
        if "weights" in payload.files:
            return np.asarray(payload["weights"], dtype=float)
        return np.asarray(payload[payload.files[0]], dtype=float)


def _verify_partition(
    weight_bank: np.ndarray,
    *,
    b_hat: np.ndarray,
    beta: float,
    decimals: int,
    tol: float,
) -> dict[str, float | int]:
    s_raw = weight_bank @ b_hat
    partition = solve_finite_scalar_prior_dp(
        s_raw,
        beta=beta,
        decimals=decimals,
    )

    rounded_s = np.round(s_raw, decimals)
    block_atom_indices: list[np.ndarray] = []
    for lo, hi in partition.blocks:
        block_values = partition.s_values[lo : hi + 1]
        block_atom_indices.append(np.flatnonzero(np.isin(rounded_s, block_values)))

    # Check the factorized scalar lift. This is the condition solved by the DP.
    scalar_max_violation = 0.0
    scalar_bad_atoms = 0
    posterior_s = np.asarray(partition.posterior_means, dtype=float)
    for block_index, atom_indices in enumerate(block_atom_indices):
        targets = s_raw[atom_indices] + beta
        losses = (targets[:, None] - posterior_s[None, :]) ** 2
        violations = losses[:, block_index] - np.min(losses, axis=1)
        scalar_max_violation = max(scalar_max_violation, float(np.max(violations, initial=0.0)))
        scalar_bad_atoms += int(np.sum(violations > tol))

    # Check the stricter finite-support inequality using full vector block means.
    block_means = np.vstack([weight_bank[indices].mean(axis=0) for indices in block_atom_indices])
    bias_vector = beta * b_hat
    full_max_violation = 0.0
    full_bad_atoms = 0
    full_bad_mass = 0.0
    total_atoms = int(len(weight_bank))
    worst_margin = float("inf")
    for block_index, atom_indices in enumerate(block_atom_indices):
        targets = weight_bank[atom_indices] + bias_vector
        losses = np.sum((targets[:, None, :] - block_means[None, :, :]) ** 2, axis=2)
        assigned = losses[:, block_index]
        best = np.min(losses, axis=1)
        violations = assigned - best
        margins = np.partition(losses, kth=min(1, losses.shape[1] - 1), axis=1)
        if losses.shape[1] > 1:
            second_best = margins[:, 1]
            worst_margin = min(worst_margin, float(np.min(second_best - best, initial=np.inf)))
        full_max_violation = max(full_max_violation, float(np.max(violations, initial=0.0)))
        bad = violations > tol
        full_bad_atoms += int(np.sum(bad))
        full_bad_mass += float(np.sum(bad)) / total_atoms

    return {
        "n_atoms": total_atoms,
        "n_blocks": int(len(partition.blocks)),
        "scalar_lift_max_violation": scalar_max_violation,
        "scalar_lift_bad_atoms": int(scalar_bad_atoms),
        "scalar_lift_pass": int(scalar_bad_atoms == 0),
        "full_block_max_violation": full_max_violation,
        "full_block_bad_atoms": int(full_bad_atoms),
        "full_block_bad_mass": full_bad_mass,
        "full_block_pass": int(full_bad_atoms == 0),
        "full_block_worst_margin": worst_margin if np.isfinite(worst_margin) else 0.0,
    }


def _iter_reconstructed_biases(raw_report: pd.DataFrame) -> list[tuple[pd.Series, np.ndarray]]:
    reconstructed: list[tuple[pd.Series, np.ndarray]] = []
    for run_id in sorted(raw_report["run_id"].unique()):
        config_path = ROOT / "data" / "results" / "noiseless" / run_id / "config.json"
        with config_path.open() as handle:
            config = json.load(handle)
        rng = np.random.default_rng(int(config["seed"]))
        for dataset in config["datasets"]:
            for model in config["models"]:
                for run_index in range(int(config["k_runs"])):
                    mask = (
                        (raw_report["run_id"] == run_id)
                        & (raw_report["dataset"] == dataset)
                        & (raw_report["model"] == model)
                        & (raw_report["run"] == run_index)
                    )
                    rows = raw_report.loc[mask]
                    if rows.empty:
                        continue
                    row = rows.iloc[0]
                    bias_vector = _sample_random_bias(
                        rng,
                        int(row["param_dim"]),
                        float(row["beta"]),
                    )
                    reconstructed.append((row, bias_vector))
    return reconstructed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tol", type=float, default=1e-8)
    args = parser.parse_args()

    raw = pd.read_csv(args.raw)
    report = raw[(raw["outcome"] == "report") & (raw["prior"] == "real_world_prior")].copy()
    if report.empty:
        raise SystemExit(f"No empirical report rows found in {args.raw}")

    rows: list[dict[str, object]] = []
    for row, bias_vector in _iter_reconstructed_biases(report):
        beta = float(np.linalg.norm(bias_vector))
        b_hat = bias_vector / beta
        weight_bank = _load_weight_bank(row["prior_bank_path"])[: int(row["requested_empirical_support"])]

        s_true_reconstruction_error = abs(float(weight_bank[0] @ b_hat) - float(row["s_true"]))
        metrics = _verify_partition(
            weight_bank,
            b_hat=b_hat,
            beta=beta,
            decimals=12,
            tol=args.tol,
        )
        rows.append(
            {
                "run_id": row["run_id"],
                "dataset": row["dataset"],
                "model": row["model"],
                "run": int(row["run"]),
                "bias_scale": float(row["bias_scale"]),
                "beta": float(row["beta"]),
                "param_dim": int(row["param_dim"]),
                "s_true_reconstruction_error": s_true_reconstruction_error,
                **metrics,
            }
        )

    result = pd.DataFrame(rows)
    summary = (
        result.groupby(["dataset", "model", "bias_scale"], as_index=False)
        .agg(
            n_trials=("run", "count"),
            n_blocks_mean=("n_blocks", "mean"),
            scalar_lift_pass_rate=("scalar_lift_pass", "mean"),
            scalar_lift_max_violation=("scalar_lift_max_violation", "max"),
            full_block_pass_rate=("full_block_pass", "mean"),
            full_block_bad_atoms_mean=("full_block_bad_atoms", "mean"),
            full_block_bad_mass_mean=("full_block_bad_mass", "mean"),
            full_block_max_violation=("full_block_max_violation", "max"),
            s_true_reconstruction_error_max=("s_true_reconstruction_error", "max"),
        )
        .sort_values(["dataset", "model", "bias_scale"])
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "finite_empirical_best_response_raw.csv"
    summary_path = args.output_dir / "finite_empirical_best_response_summary.csv"
    result.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Saved raw checks to {raw_path}")
    print(f"Saved summary to {summary_path}")
    print()
    print(
        summary[
            [
                "dataset",
                "model",
                "bias_scale",
                "scalar_lift_pass_rate",
                "full_block_pass_rate",
                "full_block_bad_mass_mean",
                "full_block_max_violation",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
