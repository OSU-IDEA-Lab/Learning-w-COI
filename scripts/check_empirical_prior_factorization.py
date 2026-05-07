#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOISE_ROOT = ROOT / "data" / "noise_results" / "noise"
OUT_DIR = NOISE_ROOT / "analysis_factorization"


def load_weights(path: str) -> np.ndarray:
    data = np.load(ROOT / path if not Path(path).is_absolute() else path, allow_pickle=False)
    return np.asarray(data["weights"], dtype=float)


def unit_bias_directions(config: dict, run_dims: dict[int, int]) -> dict[int, np.ndarray]:
    seed = int(config["seed"])
    run_index_offset = int(config.get("run_index_offset", 0))
    rng = np.random.default_rng(seed)
    directions: dict[int, np.ndarray] = {}
    for run in sorted(run_dims):
        local_index = run - run_index_offset
        if local_index < 0:
            raise ValueError(f"Run {run} is below run_index_offset={run_index_offset}.")
        while len(directions) <= local_index:
            next_run = run_index_offset + len(directions)
            dim = run_dims.get(next_run, run_dims[run])
            vector = rng.normal(size=dim)
            norm = np.linalg.norm(vector)
            if norm == 0:
                vector[0] = 1.0
                norm = 1.0
            directions[next_run] = vector / norm
    return {run: directions[run] for run in run_dims}


def factorization_metrics(weights: np.ndarray, b_hat: np.ndarray) -> dict[str, float]:
    support_size, param_dim = weights.shape
    s = weights @ b_hat
    z = weights - s[:, None] * b_hat[None, :]

    s_centered = s - float(np.mean(s))
    z_centered = z - np.mean(z, axis=0, keepdims=True)
    denom = max(support_size - 1, 1)
    cov_sz = (s_centered[:, None] * z_centered).sum(axis=0) / denom
    var_s = float(np.dot(s_centered, s_centered) / denom)
    trace_cov_z = float(np.sum(z_centered * z_centered) / denom)
    cov_norm = float(np.linalg.norm(cov_sz))
    normalized_cov = cov_norm / np.sqrt(max(var_s * trace_cov_z, 1e-300))

    z_std = np.sqrt(np.sum(z_centered * z_centered, axis=0) / denom)
    s_std = np.sqrt(max(var_s, 0.0))
    valid = z_std > 1e-12
    if valid.any() and s_std > 1e-12:
        coord_corr = cov_sz[valid] / (s_std * z_std[valid])
        max_abs_coord_corr = float(np.max(np.abs(coord_corr)))
    else:
        max_abs_coord_corr = float("nan")

    return {
        "support_size": int(support_size),
        "param_dim": int(param_dim),
        "s_std": float(s_std),
        "z_total_std": float(np.sqrt(max(trace_cov_z, 0.0))),
        "cov_sz_l2": cov_norm,
        "normalized_cov_sz": float(normalized_cov),
        "max_abs_coordinate_corr": max_abs_coord_corr,
    }


def analyze_run_dir(run_dir: Path) -> list[dict[str, object]]:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return []
    config = json.loads(config_path.read_text())
    rows: list[dict[str, object]] = []
    raw_paths = sorted(run_dir.glob("*/*/noise_raw.csv"))
    for raw_path in raw_paths:
        raw = pd.read_csv(raw_path)
        report = raw[raw["outcome"].eq("noisy_report")].copy()
        if report.empty:
            continue
        report = report.drop_duplicates(["dataset", "model", "run", "noise_sigma"])
        run_dims = {int(row.run): int(row.param_dim) for row in report.itertuples()}
        directions = unit_bias_directions(config, run_dims)
        for row in report.itertuples():
            weights = load_weights(row.prior_bank_path)
            b_hat = directions[int(row.run)]
            metrics = factorization_metrics(weights, b_hat)
            reconstructed_s_true = float(weights[0] @ b_hat)
            rows.append(
                {
                    "run_dir": str(run_dir.relative_to(ROOT)),
                    "result_file": str(raw_path.relative_to(ROOT)),
                    "dataset": row.dataset,
                    "model": row.model,
                    "run": int(row.run),
                    "noise_sigma": float(row.noise_sigma),
                    "requested_compressed_support": int(row.requested_compressed_support),
                    "compressed_support": int(row.compressed_support),
                    "empirical_prior_samples": int(row.empirical_prior_samples),
                    "bias_norm": float(row.bias_norm),
                    "beta": float(row.beta),
                    "s_true": float(row.s_true),
                    "reconstructed_s_true": reconstructed_s_true,
                    "s_true_abs_error": abs(reconstructed_s_true - float(row.s_true)),
                    "prior_bank_path": row.prior_bank_path,
                    **metrics,
                }
            )
    return rows


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    for run_dir in sorted(NOISE_ROOT.glob("noisy_sigma_sweep_budget_*")):
        all_rows.extend(analyze_run_dir(run_dir))
    if not all_rows:
        raise SystemExit("No noisy sigma sweep rows found.")

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUT_DIR / "factorization_raw.csv", index=False)

    # The same empirical support/direction appears once per sigma. Average after
    # deduplicating by prior bank and run.
    unique = raw.drop_duplicates(["dataset", "model", "run", "prior_bank_path", "bias_norm"])
    summary = (
        unique.groupby(["dataset", "model", "requested_compressed_support"], dropna=False)
        .agg(
            n_supports=("prior_bank_path", "nunique"),
            support_size_mean=("support_size", "mean"),
            param_dim_mean=("param_dim", "mean"),
            normalized_cov_sz_mean=("normalized_cov_sz", "mean"),
            normalized_cov_sz_std=("normalized_cov_sz", "std"),
            normalized_cov_sz_max=("normalized_cov_sz", "max"),
            cov_sz_l2_mean=("cov_sz_l2", "mean"),
            max_abs_coordinate_corr_mean=("max_abs_coordinate_corr", "mean"),
            max_s_true_abs_error=("s_true_abs_error", "max"),
        )
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "factorization_summary.csv", index=False)

    print(f"Wrote {OUT_DIR.relative_to(ROOT)}")
    print("\nSummary:")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
