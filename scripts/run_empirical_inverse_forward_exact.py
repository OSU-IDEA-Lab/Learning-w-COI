#!/usr/bin/env python3
"""Empirical inverse-to-forward benchmark with exact small-support equilibria.

This script uses existing bootstrap prior banks from the real-data experiments,
restricts each bank to a small support, constructs a true finite-prior
equilibrium oracle, and measures how active query budget affects conflict
recovery and downstream equilibrium quality.

The forward equilibrium step is deliberately exact over arbitrary partitions of
the small support. This is intended as a gold-standard inverse benchmark, not a
scalable replacement for the factorized algorithms used in the main empirical
experiments.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Callable, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/learning_w_coi_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


DATASET_LABELS = {
    "credit_approval": "Credit Approval",
    "adult": "Census",
    "bar_pass_prediction": "School Admission",
    "prosper": "Prosper Loan",
}
MODEL_LABELS = {"linear_svm": "Linear SVM", "torch_mlp": "MLP"}
DEFAULT_PRIOR_RUN_DIR = ROOT / "data" / "results" / "noiseless" / "bias_sweep_abs005_support50_svm_mlp"
TOL = 1e-9


@dataclass(frozen=True)
class ReducedSupport:
    """Empirical support projected to its affine span."""

    coords: np.ndarray
    basis: np.ndarray
    center: np.ndarray
    singular_values: np.ndarray


@dataclass(frozen=True)
class ExactEquilibrium:
    """User-optimal exact finite-prior equilibrium for a fixed bias."""

    labels: np.ndarray
    means: np.ndarray
    utility: float
    epsilon_ic: float
    n_cells: int
    n_partitions_checked: int
    solve_time: float
    timed_out: bool


@dataclass(frozen=True)
class Slab:
    """One active-query slab constraint on the hidden bias."""

    query_count: int
    normal_unit: np.ndarray
    midpoint: float
    width: float


def _load_weight_bank(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=True) as payload:
        key = "weights" if "weights" in payload.files else payload.files[0]
        return np.asarray(payload[key], dtype=float)


def _prior_bank_path(dataset: str, model: str, run: int, prior_run_dir: Path) -> Path:
    raw_path = prior_run_dir / dataset / model / "benchmark_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing benchmark raw file: {raw_path}")
    raw = pd.read_csv(raw_path)
    rows = raw[(raw["outcome"] == "report") & (raw["run"] == run)]
    if rows.empty:
        raise ValueError(f"No report row for run={run} in {raw_path}")
    path = ROOT / str(rows.iloc[0]["prior_bank_path"])
    if not path.exists():
        raise FileNotFoundError(f"Prior bank does not exist: {path}")
    return path


def _reduce_support(weights: np.ndarray, *, tol: float = 1e-10) -> ReducedSupport:
    center = np.mean(weights, axis=0)
    centered = weights - center
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) == 0:
        raise ValueError("Support is empty.")
    cutoff = max(tol * singular_values[0], tol)
    rank = int(np.sum(singular_values > cutoff))
    if rank < 1:
        raise ValueError("Empirical support has rank zero.")
    basis = vt[:rank]
    coords = centered @ basis.T
    return ReducedSupport(coords=coords, basis=basis, center=center, singular_values=singular_values[:rank])


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero vector.")
    return vector / norm


def _direction(
    reduced: ReducedSupport,
    *,
    kind: str,
    rng: np.random.Generator,
    ambient_dim: int,
) -> np.ndarray:
    if kind == "pc1":
        return reduced.basis[0].copy()
    if kind == "pclow":
        return reduced.basis[-1].copy()
    if kind == "random":
        return _unit(rng.normal(size=ambient_dim))
    if kind == "random_span":
        coeffs = _unit(rng.normal(size=reduced.basis.shape[0]))
        return coeffs @ reduced.basis
    raise ValueError(f"Unsupported direction: {kind}")


def _interquantile_spread(values: np.ndarray) -> float:
    q05, q95 = np.quantile(values, [0.05, 0.95])
    spread = float(q95 - q05)
    if spread <= 0.0:
        spread = float(np.max(values) - np.min(values))
    return spread


def _restricted_growth_partitions(n_items: int) -> Iterable[np.ndarray]:
    labels = np.zeros(n_items, dtype=np.int16)

    def _recurse(index: int, max_label: int) -> Iterable[np.ndarray]:
        if index == n_items:
            yield labels.copy()
            return
        for label in range(max_label + 2):
            labels[index] = label
            yield from _recurse(index + 1, max(max_label, label))

    labels[0] = 0
    yield from _recurse(1, 0)


def _partition_means(coords: np.ndarray, labels: np.ndarray) -> np.ndarray:
    n_cells = int(np.max(labels)) + 1
    sums = np.zeros((n_cells, coords.shape[1]), dtype=float)
    np.add.at(sums, labels, coords)
    counts = np.bincount(labels, minlength=n_cells).astype(float)
    return sums / counts[:, None]


def _partition_user_utility(coords: np.ndarray, labels: np.ndarray, means: np.ndarray) -> float:
    residuals = coords - means[labels]
    return -float(np.mean(np.sum(residuals**2, axis=1)))


def _ic_violation(coords: np.ndarray, labels: np.ndarray, means: np.ndarray, bias: np.ndarray) -> float:
    targets = coords + bias[None, :]
    losses = np.sum((targets[:, None, :] - means[None, :, :]) ** 2, axis=2)
    assigned = losses[np.arange(len(coords)), labels]
    best = np.min(losses, axis=1)
    return max(0.0, float(np.max(assigned - best)))


def solve_exact_equilibrium(
    coords: np.ndarray,
    bias: np.ndarray,
    *,
    tol: float = 1e-8,
    max_seconds: float | None = None,
) -> ExactEquilibrium:
    """Exhaustively search arbitrary partitions and keep the user-optimal IC one."""
    started = time.perf_counter()
    n_items = len(coords)
    best_labels = np.zeros(n_items, dtype=np.int16)
    best_means = _partition_means(coords, best_labels)
    best_utility = _partition_user_utility(coords, best_labels, best_means)
    best_epsilon = _ic_violation(coords, best_labels, best_means, bias)
    checked = 0
    timed_out = False

    for labels in _restricted_growth_partitions(n_items):
        if max_seconds is not None and time.perf_counter() - started >= max_seconds:
            timed_out = True
            break
        checked += 1
        means = _partition_means(coords, labels)
        utility = _partition_user_utility(coords, labels, means)
        if utility <= best_utility + 1e-14:
            continue
        epsilon = _ic_violation(coords, labels, means, bias)
        if epsilon <= tol:
            best_labels = labels.copy()
            best_means = means
            best_utility = utility
            best_epsilon = epsilon

    return ExactEquilibrium(
        labels=best_labels,
        means=best_means,
        utility=best_utility,
        epsilon_ic=best_epsilon,
        n_cells=int(np.max(best_labels)) + 1,
        n_partitions_checked=checked,
        solve_time=float(time.perf_counter() - started),
        timed_out=timed_out,
    )


def _make_oracle(equilibrium: ExactEquilibrium, bias: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    means = np.asarray(equilibrium.means, dtype=float)

    def _oracle(report: np.ndarray) -> np.ndarray:
        target = np.asarray(report, dtype=float) + bias
        losses = np.sum((means - target[None, :]) ** 2, axis=1)
        return means[int(np.argmin(losses))].copy()

    return _oracle


def _same_response(left: np.ndarray, right: np.ndarray, *, tol: float = 1e-9) -> bool:
    return bool(np.allclose(left, right, atol=tol, rtol=0.0))


def _slab_from_bracket(
    m_left: np.ndarray,
    a_left: np.ndarray,
    m_right: np.ndarray,
    a_right: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    normal = a_right - a_left
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= TOL:
        raise ValueError("Cannot build slab from identical responses.")
    constant = 0.5 * (float(np.dot(a_right, a_right)) - float(np.dot(a_left, a_left)))
    lower = constant - float(np.dot(normal, m_right))
    upper = constant - float(np.dot(normal, m_left))
    lower, upper = min(lower, upper), max(lower, upper)
    return normal / normal_norm, 0.5 * (lower + upper) / normal_norm, (upper - lower) / normal_norm


def _find_slab_on_chord(
    oracle: Callable[[np.ndarray], np.ndarray],
    left: np.ndarray,
    right: np.ndarray,
    *,
    bisection_steps: int,
) -> tuple[Slab | None, int]:
    a_left = oracle(left)
    a_right = oracle(right)
    query_count = 2
    if _same_response(a_left, a_right):
        return None, query_count

    m_left = left.copy()
    m_right = right.copy()
    for _ in range(bisection_steps):
        midpoint = 0.5 * (m_left + m_right)
        a_mid = oracle(midpoint)
        query_count += 1
        if _same_response(a_mid, a_left):
            m_left = midpoint
            a_left = a_mid
        else:
            m_right = midpoint
            a_right = a_mid

    normal_unit, midpoint_value, width = _slab_from_bracket(m_left, a_left, m_right, a_right)
    return (
        Slab(
            query_count=query_count,
            normal_unit=normal_unit,
            midpoint=midpoint_value,
            width=width,
        ),
        query_count,
    )


def _query_directions(rank: int, rng: np.random.Generator, n_random: int) -> list[np.ndarray]:
    directions = [np.eye(rank)[i] for i in range(rank)]
    for _ in range(n_random):
        directions.append(_unit(rng.normal(size=rank)))
    return directions


def collect_slabs(
    oracle: Callable[[np.ndarray], np.ndarray],
    coords: np.ndarray,
    *,
    max_queries: int,
    bisection_steps: int,
    n_random_chords: int,
    query_radius_scale: float,
    seed: int,
) -> list[Slab]:
    rng = np.random.default_rng(seed)
    rank = coords.shape[1]
    radius = query_radius_scale * max(float(np.max(np.linalg.norm(coords, axis=1))), 1e-6)
    slabs: list[Slab] = []
    used_queries = 0
    for direction in _query_directions(rank, rng, n_random_chords):
        if used_queries + 2 > max_queries:
            break
        left = -radius * direction
        right = radius * direction
        slab, query_count = _find_slab_on_chord(
            oracle,
            left,
            right,
            bisection_steps=bisection_steps,
        )
        used_queries += query_count
        if slab is not None and used_queries <= max_queries:
            slabs.append(
                Slab(
                    query_count=used_queries,
                    normal_unit=slab.normal_unit,
                    midpoint=slab.midpoint,
                    width=slab.width,
                )
            )
    return slabs


def estimate_bias_from_slabs(slabs: list[Slab], rank: int, query_budget: int) -> dict[str, object]:
    available = [slab for slab in slabs if slab.query_count <= query_budget]
    if not available:
        return {
            "b_hat": np.zeros(rank, dtype=float),
            "rank_A": 0,
            "sigma_min_A_unit": 0.0,
            "sigma_min_nonzero": 0.0,
            "slabs_used": 0,
            "mean_slab_width": float("nan"),
            "max_slab_width": float("nan"),
            "slab_width_l2": float("nan"),
            "certificate_bound_l2": float("nan"),
            "certificate_bound_max": float("nan"),
        }

    matrix = np.vstack([slab.normal_unit for slab in available])
    rhs = np.array([slab.midpoint for slab in available], dtype=float)
    b_hat, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    rank_A = int(np.linalg.matrix_rank(matrix, tol=1e-8))
    sigma_min_full = float(singular_values[-1]) if rank_A == rank else 0.0
    sigma_min_nonzero = float(singular_values[rank_A - 1]) if rank_A > 0 else 0.0
    widths = np.array([slab.width for slab in available], dtype=float)
    slab_width_l2 = float(np.linalg.norm(widths))
    max_slab_width = float(np.max(widths))
    if sigma_min_full > 0.0:
        certificate_bound_l2 = 0.5 * slab_width_l2 / sigma_min_full
        certificate_bound_max = 0.5 * np.sqrt(len(available)) * max_slab_width / sigma_min_full
    else:
        certificate_bound_l2 = float("nan")
        certificate_bound_max = float("nan")
    return {
        "b_hat": b_hat,
        "rank_A": rank_A,
        "sigma_min_A_unit": sigma_min_full,
        "sigma_min_nonzero": sigma_min_nonzero,
        "slabs_used": len(available),
        "mean_slab_width": float(np.mean(widths)),
        "max_slab_width": max_slab_width,
        "slab_width_l2": slab_width_l2,
        "certificate_bound_l2": certificate_bound_l2,
        "certificate_bound_max": certificate_bound_max,
    }


def _run_configuration(
    *,
    dataset: str,
    model: str,
    support_size: int,
    direction_name: str,
    direction_repeat: int,
    c_value: float,
    bias_scale_mode: str,
    q_values: list[int],
    prior_run_dir: Path,
    run_index: int,
    seed: int,
    bisection_steps: int,
    n_random_chords: int,
    query_radius_scale: float,
    config_timeout_minutes: float | None,
) -> list[dict[str, object]]:
    config_started = time.perf_counter()
    config_deadline = (
        config_started + 60.0 * float(config_timeout_minutes)
        if config_timeout_minutes is not None and config_timeout_minutes > 0.0
        else None
    )

    def _remaining_seconds() -> float | None:
        if config_deadline is None:
            return None
        return max(0.0, config_deadline - time.perf_counter())

    bank_path = _prior_bank_path(dataset, model, run_index, prior_run_dir)
    weights = _load_weight_bank(bank_path)[:support_size]
    reduced = _reduce_support(weights)
    coords = reduced.coords
    rank = coords.shape[1]

    rng = np.random.default_rng(seed)
    direction_full = _direction(
        reduced,
        kind=direction_name,
        rng=rng,
        ambient_dim=weights.shape[1],
    )
    projections = weights @ direction_full
    rho = _interquantile_spread(projections)
    if rho <= 0.0:
        raise ValueError(f"Nonpositive interquantile spread for {dataset}/{model}/{direction_name}.")
    direction_coords = reduced.basis @ direction_full
    if bias_scale_mode == "spread_relative":
        b_full = float(c_value) * rho * direction_full
        b_coords = reduced.basis @ b_full
    elif bias_scale_mode == "constant_full_norm":
        b_full = float(c_value) * direction_full
        b_coords = reduced.basis @ b_full
    elif bias_scale_mode == "constant_span_norm":
        direction_span_norm = float(np.linalg.norm(direction_coords))
        if direction_span_norm <= 0.0:
            raise ValueError(f"Direction has zero span component for {dataset}/{model}/{direction_name}.")
        b_coords = float(c_value) * direction_coords / direction_span_norm
        b_full = reduced.basis.T @ b_coords
    else:
        raise ValueError(f"Unsupported bias scale mode: {bias_scale_mode}")
    b_span_norm = float(np.linalg.norm(b_coords))
    b_full_norm = float(np.linalg.norm(b_full))
    span_fraction = b_span_norm / b_full_norm if b_full_norm > 0 else 0.0
    direction_component_true = float(np.dot(b_full, direction_full))

    print(
        f"Solving true equilibrium {dataset}/{model} n={support_size} "
        f"dir={direction_name} repeat={direction_repeat} c={c_value:g} "
        f"bias_mode={bias_scale_mode} rank={rank}",
        flush=True,
    )
    true_equilibrium = solve_exact_equilibrium(coords, b_coords, max_seconds=_remaining_seconds())
    if true_equilibrium.epsilon_ic > 1e-7:
        raise AssertionError("True oracle equilibrium failed IC verification.")
    oracle = _make_oracle(true_equilibrium, b_coords)
    slabs = collect_slabs(
        oracle,
        coords,
        max_queries=max(q_values),
        bisection_steps=bisection_steps,
        n_random_chords=n_random_chords,
        query_radius_scale=query_radius_scale,
        seed=seed + 17,
    )

    rows: list[dict[str, object]] = []
    estimated_cache: dict[tuple[float, ...], ExactEquilibrium] = {}
    for query_budget in q_values:
        estimate = estimate_bias_from_slabs(slabs, rank, query_budget)
        b_hat = np.asarray(estimate["b_hat"], dtype=float)
        cache_key = tuple(np.round(b_hat, 10))
        if cache_key not in estimated_cache:
            estimated_cache[cache_key] = solve_exact_equilibrium(
                coords,
                b_hat,
                max_seconds=_remaining_seconds(),
            )
        estimated_equilibrium = estimated_cache[cache_key]
        epsilon_under_true = _ic_violation(
            coords,
            estimated_equilibrium.labels,
            estimated_equilibrium.means,
            b_coords,
        )
        utility_gap = estimated_equilibrium.utility - true_equilibrium.utility
        b_hat_full = reduced.basis.T @ b_hat
        direction_component_hat = float(np.dot(b_hat_full, direction_full))
        b_error_span = float(np.linalg.norm(b_hat - b_coords))
        certificate_bound_l2 = float(estimate["certificate_bound_l2"])
        certificate_valid_l2 = bool(
            int(estimate["rank_A"]) == rank
            and np.isfinite(certificate_bound_l2)
            and b_error_span <= certificate_bound_l2 + 1e-9
        )
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "run": run_index,
                "support_size": support_size,
                "support_rank": rank,
                "direction": direction_name,
                "direction_repeat": int(direction_repeat),
                "bias_scale_mode": bias_scale_mode,
                "c": float(c_value),
                "rho_interquantile": rho,
                "relative_span_bias": b_span_norm / rho,
                "b_norm": b_full_norm,
                "b_span_norm": b_span_norm,
                "b_span_fraction": span_fraction,
                "Q": int(query_budget),
                "rank_A": int(estimate["rank_A"]),
                "sigma_min_A_unit": float(estimate["sigma_min_A_unit"]),
                "sigma_min_nonzero": float(estimate["sigma_min_nonzero"]),
                "slabs_used": int(estimate["slabs_used"]),
                "mean_slab_width": float(estimate["mean_slab_width"]),
                "max_slab_width": float(estimate["max_slab_width"]),
                "slab_width_l2": float(estimate["slab_width_l2"]),
                "certificate_bound_l2": certificate_bound_l2,
                "certificate_bound_max": float(estimate["certificate_bound_max"]),
                "certificate_valid_l2": certificate_valid_l2,
                "b_error_full": float(np.linalg.norm(b_hat_full - b_full)),
                "b_error_span": b_error_span,
                "direction_component_true": direction_component_true,
                "direction_component_hat": direction_component_hat,
                "direction_component_error": abs(direction_component_hat - direction_component_true),
                "known_n_cells": int(true_equilibrium.n_cells),
                "pooled": bool(true_equilibrium.n_cells < support_size),
                "estimated_n_cells": int(estimated_equilibrium.n_cells),
                "partition_count_match": bool(estimated_equilibrium.n_cells == true_equilibrium.n_cells),
                "utility_known": float(true_equilibrium.utility),
                "utility_estimated_under_estimated_b": float(estimated_equilibrium.utility),
                "utility_gap_signed": float(utility_gap),
                "utility_gap_abs": abs(float(utility_gap)),
                "epsilon_IC_under_true": float(epsilon_under_true),
                "known_solve_time": float(true_equilibrium.solve_time),
                "estimated_solve_time": float(estimated_equilibrium.solve_time),
                "true_solve_timed_out": bool(true_equilibrium.timed_out),
                "estimated_solve_timed_out": bool(estimated_equilibrium.timed_out),
                "config_timed_out": bool(
                    true_equilibrium.timed_out
                    or estimated_equilibrium.timed_out
                    or (config_deadline is not None and time.perf_counter() >= config_deadline)
                ),
                "n_partitions_checked": int(true_equilibrium.n_partitions_checked),
                "estimated_n_partitions_checked": int(estimated_equilibrium.n_partitions_checked),
                "prior_bank_path": str(bank_path.relative_to(ROOT)),
            }
        )
    return rows


def _plot_rank(raw: pd.DataFrame, output_dir: Path) -> None:
    if raw.empty:
        return
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
        }
    )
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for direction, group in raw.groupby("direction"):
        agg = group.groupby("Q", as_index=False)["rank_A"].mean()
        ax.plot(agg["Q"], agg["rank_A"], marker="o", linewidth=2, label=direction)
    ax.set_xlabel("Active Query Budget $Q$", fontweight="bold")
    ax.set_ylabel("Recovered Rank", fontweight="bold")
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "rank_vs_queries.png", dpi=300)
    fig.savefig(output_dir / "rank_vs_queries.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    plot_frame = raw.copy()
    plot_frame["epsilon_plot"] = np.maximum(plot_frame["epsilon_IC_under_true"], 1e-12)
    for direction, group in plot_frame.groupby("direction"):
        agg = group.groupby("Q", as_index=False)["epsilon_plot"].median()
        ax.plot(agg["Q"], agg["epsilon_plot"], marker="o", linewidth=2, label=direction)
    ax.set_yscale("log")
    ax.set_xlabel("Active Query Budget $Q$", fontweight="bold")
    ax.set_ylabel(r"Median $\varepsilon_{\mathrm{IC}}$", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "epsilon_ic_vs_queries.png", dpi=300)
    fig.savefig(output_dir / "epsilon_ic_vs_queries.pdf")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["credit_approval", "adult"],
        choices=list(DATASET_LABELS),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["linear_svm"],
        choices=list(MODEL_LABELS),
    )
    parser.add_argument("--support-sizes", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--directions", nargs="+", default=["pc1", "pclow", "random"])
    parser.add_argument(
        "--direction-repeats",
        type=int,
        default=1,
        help="Number of independent random direction draws for stochastic directions.",
    )
    parser.add_argument(
        "--bias-scale-mode",
        choices=["spread_relative", "constant_full_norm", "constant_span_norm"],
        default="spread_relative",
        help=(
            "How c-values are converted to a bias vector. "
            "spread_relative uses ||b|| proportional to the direction's empirical spread; "
            "constant_span_norm uses c as the effective norm in the support affine span."
        ),
    )
    parser.add_argument("--c-values", nargs="+", type=float, default=[0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--q-values", nargs="+", type=int, default=[10, 20, 40, 80, 120])
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--bisection-steps", type=int, default=8)
    parser.add_argument("--n-random-chords", type=int, default=16)
    parser.add_argument("--query-radius-scale", type=float, default=3.0)
    parser.add_argument(
        "--config-timeout-minutes",
        type=float,
        default=None,
        help="Optional wall-clock cap per dataset/model/support/direction/bias configuration.",
    )
    parser.add_argument("--prior-run-dir", type=Path, default=DEFAULT_PRIOR_RUN_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "results" / "inverse_forward" / "empirical_exact",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, object]] = []
    for dataset in args.datasets:
        for model in args.models:
            for support_size in args.support_sizes:
                if support_size < 2:
                    raise ValueError("support sizes must be at least 2.")
                for direction in args.directions:
                    for direction_repeat in range(args.direction_repeats):
                        repeat_seed = args.seed + 1009 * direction_repeat
                        for c_value in args.c_values:
                            rows = _run_configuration(
                                dataset=dataset,
                                model=model,
                                support_size=support_size,
                                direction_name=direction,
                                direction_repeat=direction_repeat,
                                c_value=c_value,
                                bias_scale_mode=args.bias_scale_mode,
                                q_values=args.q_values,
                                prior_run_dir=args.prior_run_dir,
                                run_index=args.run_index,
                                seed=repeat_seed,
                                bisection_steps=args.bisection_steps,
                                n_random_chords=args.n_random_chords,
                                query_radius_scale=args.query_radius_scale,
                                config_timeout_minutes=args.config_timeout_minutes,
                            )
                            all_rows.extend(rows)

    raw = pd.DataFrame(all_rows)
    raw_path = output_dir / "empirical_inverse_forward_raw.csv"
    summary_path = output_dir / "empirical_inverse_forward_summary.csv"
    config_path = output_dir / "config.json"
    raw.to_csv(raw_path, index=False)
    summary = (
        raw.groupby(["dataset", "model", "support_size", "direction", "Q"], as_index=False)
        .agg(
            configs=("c", "count"),
            rank_A_mean=("rank_A", "mean"),
            sigma_min_A_unit_mean=("sigma_min_A_unit", "mean"),
            known_n_cells_mean=("known_n_cells", "mean"),
            known_n_cells_min=("known_n_cells", "min"),
            pooled_rate=("pooled", "mean"),
            relative_span_bias_mean=("relative_span_bias", "mean"),
            epsilon_IC_median=("epsilon_IC_under_true", "median"),
            utility_gap_abs_mean=("utility_gap_abs", "mean"),
            partition_match_rate=("partition_count_match", "mean"),
            b_error_span_mean=("b_error_span", "mean"),
            true_timeout_rate=("true_solve_timed_out", "mean"),
            estimated_timeout_rate=("estimated_solve_timed_out", "mean"),
            config_timeout_rate=("config_timed_out", "mean"),
        )
        .sort_values(["dataset", "model", "support_size", "direction", "Q"])
    )
    summary.to_csv(summary_path, index=False)
    _plot_rank(raw, output_dir)

    config = {
        "datasets": args.datasets,
        "models": args.models,
        "support_sizes": args.support_sizes,
        "directions": args.directions,
        "direction_repeats": args.direction_repeats,
        "bias_scale_mode": args.bias_scale_mode,
        "c_values": args.c_values,
        "q_values": args.q_values,
        "run_index": args.run_index,
        "seed": args.seed,
        "bisection_steps": args.bisection_steps,
        "n_random_chords": args.n_random_chords,
        "query_radius_scale": args.query_radius_scale,
        "config_timeout_minutes": args.config_timeout_minutes,
        "prior_run_dir": str(args.prior_run_dir),
        "n_rows": int(len(raw)),
        "raw_csv": str(raw_path.relative_to(ROOT)),
        "summary_csv": str(summary_path.relative_to(ROOT)),
    }
    with config_path.open("w") as handle:
        json.dump(config, handle, indent=2)

    print(f"Saved raw results to {raw_path.relative_to(ROOT)}")
    print(f"Saved summary to {summary_path.relative_to(ROOT)}")
    print(f"Saved plots to {output_dir.relative_to(ROOT)}")
    print()
    print(
        summary[
            [
                "dataset",
                "model",
                "support_size",
                "direction",
                "Q",
                "rank_A_mean",
                "epsilon_IC_median",
                "utility_gap_abs_mean",
                "partition_match_rate",
                "config_timeout_rate",
            ]
        ]
        .tail(30)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
