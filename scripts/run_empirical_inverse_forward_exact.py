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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import itertools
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


@dataclass(frozen=True)
class QuerySnapshot:
    """Cumulative grid-query diagnostics at a particular query count."""

    query_count: int
    search_queries: int
    bisection_queries: int
    response_change_pairs: int
    independent_change_pairs: int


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


def find_uninfluential_threshold(
    coords: np.ndarray,
    bias_per_unit_scale: np.ndarray,
    *,
    tol: float = 1e-8,
) -> dict[str, float | int | bool]:
    """Find the scale above which no informative finite-support equilibrium exists.

    For a fixed partition, every IC inequality is affine in the nonnegative
    scale lambda when b(lambda) = lambda * bias_per_unit_scale. Intersecting
    those inequalities gives the exact feasible interval for that partition.
    The largest finite upper endpoint over informative partitions is therefore
    the boundary above which only the one-response equilibrium remains.
    """
    coords = np.asarray(coords, dtype=float)
    bias_per_unit_scale = np.asarray(bias_per_unit_scale, dtype=float)
    if coords.ndim != 2 or bias_per_unit_scale.shape != (coords.shape[1],):
        raise ValueError("bias_per_unit_scale must match the reduced support dimension.")

    one_cell_labels = np.zeros(len(coords), dtype=np.int16)
    one_cell_means = _partition_means(coords, one_cell_labels)
    one_cell_utility = _partition_user_utility(coords, one_cell_labels, one_cell_means)

    checked = 0
    informative = 0
    feasible = 0
    unbounded = False
    critical_scale = 0.0
    critical_n_cells = 1

    for labels in _restricted_growth_partitions(len(coords)):
        checked += 1
        n_cells = int(np.max(labels)) + 1
        if n_cells == 1:
            continue

        means = _partition_means(coords, labels)
        utility = _partition_user_utility(coords, labels, means)
        if utility <= one_cell_utility + 1e-14:
            continue
        informative += 1

        lower = 0.0
        upper = float("inf")
        partition_feasible = True
        targets_without_bias = coords
        for atom_index, assigned_index in enumerate(labels):
            assigned_mean = means[int(assigned_index)]
            assigned_base_loss = float(
                np.sum((assigned_mean - targets_without_bias[atom_index]) ** 2)
            )
            for alternative_index, alternative_mean in enumerate(means):
                if alternative_index == int(assigned_index):
                    continue
                intercept = assigned_base_loss - float(
                    np.sum((alternative_mean - targets_without_bias[atom_index]) ** 2)
                )
                slope = -2.0 * float(
                    np.dot(bias_per_unit_scale, assigned_mean - alternative_mean)
                )
                rhs = tol - intercept
                if abs(slope) <= 1e-14:
                    if intercept > tol:
                        partition_feasible = False
                        break
                elif slope > 0.0:
                    upper = min(upper, rhs / slope)
                else:
                    lower = max(lower, rhs / slope)
            if not partition_feasible:
                break

        lower = max(0.0, lower)
        if not partition_feasible or upper < lower - 1e-12 or upper < 0.0:
            continue
        feasible += 1
        if np.isinf(upper):
            unbounded = True
            critical_scale = float("inf")
            critical_n_cells = n_cells
            continue
        if not unbounded and upper > critical_scale:
            critical_scale = max(0.0, float(upper))
            critical_n_cells = n_cells

    return {
        "critical_scale": critical_scale,
        "eventually_uninfluential": not unbounded,
        "critical_partition_cells": critical_n_cells,
        "partitions_checked": checked,
        "informative_partitions": informative,
        "feasible_informative_partitions": feasible,
    }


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


def _grid_bounds(coords: np.ndarray, query_radius_scale: float) -> tuple[np.ndarray, np.ndarray]:
    lo = np.min(coords, axis=0)
    hi = np.max(coords, axis=0)
    center = 0.5 * (lo + hi)
    half_width = 0.5 * np.maximum(hi - lo, 1e-6)
    scale = max(float(query_radius_scale), 1.0)
    return center - scale * half_width, center + scale * half_width


def _grid_values(lo: float, hi: float, delta: float) -> np.ndarray:
    if delta <= 0.0:
        raise ValueError("grid_delta must be positive.")
    n_steps = int(np.floor((hi - lo) / delta))
    values = lo + delta * np.arange(n_steps + 1, dtype=float)
    if len(values) == 0 or values[-1] < hi - 1e-10:
        values = np.append(values, hi)
    return values


def _iter_grid_points(
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    delta: float,
    order: str,
) -> Iterable[np.ndarray]:
    axes = [_grid_values(float(lo), float(hi), delta) for lo, hi in zip(bounds_lo, bounds_hi)]
    if order == "center_out":
        for axis_index, values in enumerate(axes):
            center = 0.5 * (float(bounds_lo[axis_index]) + float(bounds_hi[axis_index]))
            axes[axis_index] = values[np.argsort(np.abs(values - center), kind="stable")]
    elif order != "lexicographic":
        raise ValueError(f"Unsupported grid order: {order}")
    for point in itertools.product(*axes):
        yield np.asarray(point, dtype=float)


def _orthogonal_complement(row_matrix: np.ndarray, rank: int) -> np.ndarray:
    if len(row_matrix) == 0:
        return np.eye(rank, dtype=float)
    _, singular_values, vt = np.linalg.svd(row_matrix, full_matrices=True)
    cutoff = max(1e-8, 1e-8 * float(singular_values[0]) if len(singular_values) else 0.0)
    row_rank = int(np.sum(singular_values > cutoff))
    return vt[row_rank:].copy()


def _inside_bounds(point: np.ndarray, bounds_lo: np.ndarray, bounds_hi: np.ndarray) -> bool:
    return bool(np.all(point >= bounds_lo - 1e-10) and np.all(point <= bounds_hi + 1e-10))


def _grid_point_count(bounds_lo: np.ndarray, bounds_hi: np.ndarray, delta: float) -> int:
    count = 1
    for lo, hi in zip(bounds_lo, bounds_hi):
        count *= len(_grid_values(float(lo), float(hi), delta))
    return int(count)


def _rank_increases(row_matrix: np.ndarray, diff: np.ndarray) -> bool:
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= TOL:
        return False
    current_rank = int(np.linalg.matrix_rank(row_matrix, tol=1e-8))
    candidate = np.vstack([row_matrix, (diff / diff_norm)[None, :]])
    return bool(np.linalg.matrix_rank(candidate, tol=1e-8) > current_rank)


def collect_grid_slabs(
    oracle: Callable[[np.ndarray], np.ndarray],
    coords: np.ndarray,
    *,
    max_queries: int,
    bisection_steps: int,
    grid_delta: float,
    grid_delta_mode: str,
    grid_order: str,
    query_radius_scale: float,
    max_grid_points: int,
) -> tuple[list[Slab], list[QuerySnapshot]]:
    """Collect slabs using the theorem-style grid search over unconstrained directions."""
    rank = coords.shape[1]
    bounds_lo, bounds_hi = _grid_bounds(coords, query_radius_scale)
    if grid_delta_mode == "absolute":
        effective_grid_delta = float(grid_delta)
    elif grid_delta_mode == "relative_box":
        effective_grid_delta = float(grid_delta) * max(float(np.max(bounds_hi - bounds_lo)), 1e-6)
    else:
        raise ValueError(f"Unsupported grid_delta_mode: {grid_delta_mode}")
    grid_points = _grid_point_count(bounds_lo, bounds_hi, effective_grid_delta)
    if grid_points > max_grid_points:
        raise ValueError(
            f"Grid has {grid_points} points, exceeding max_grid_points={max_grid_points}. "
            "Increase --grid-delta or --max-grid-points."
        )

    slabs: list[Slab] = []
    row_matrix = np.empty((0, rank), dtype=float)
    response_cache: dict[tuple[float, ...], np.ndarray] = {}
    used_queries = 0
    search_queries = 0
    bisection_queries = 0
    response_change_pairs = 0
    independent_change_pairs = 0
    snapshots: list[QuerySnapshot] = []

    def _record_snapshot() -> None:
        snapshots.append(
            QuerySnapshot(
                query_count=used_queries,
                search_queries=search_queries,
                bisection_queries=bisection_queries,
                response_change_pairs=response_change_pairs,
                independent_change_pairs=independent_change_pairs,
            )
        )

    def _query(point: np.ndarray, phase: str) -> np.ndarray | None:
        nonlocal used_queries, search_queries, bisection_queries
        key = tuple(np.round(point, 12))
        if key not in response_cache:
            if used_queries >= max_queries:
                return None
            response_cache[key] = oracle(point)
            used_queries += 1
            if phase == "search":
                search_queries += 1
            elif phase == "bisect":
                bisection_queries += 1
            else:
                raise ValueError(f"Unsupported query phase: {phase}")
            _record_snapshot()
        return response_cache[key]

    while int(np.linalg.matrix_rank(row_matrix, tol=1e-8)) < rank:
        complement = _orthogonal_complement(row_matrix, rank)
        accepted: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        for direction in complement:
            direction = _unit(direction)
            step = effective_grid_delta * direction
            for left in _iter_grid_points(
                bounds_lo,
                bounds_hi,
                effective_grid_delta,
                grid_order,
            ):
                right = left + step
                if not _inside_bounds(right, bounds_lo, bounds_hi):
                    continue
                left_response = _query(left, "search")
                if left_response is None:
                    return slabs, snapshots
                right_response = _query(right, "search")
                if right_response is None:
                    return slabs, snapshots
                response_changed = not _same_response(left_response, right_response)
                rank_changed = _rank_increases(row_matrix, right_response - left_response)
                if response_changed:
                    response_change_pairs += 1
                    if rank_changed:
                        independent_change_pairs += 1
                    _record_snapshot()
                if rank_changed:
                    accepted = (left, left_response, right, right_response)
                    break
            if accepted is not None:
                break

        if accepted is None:
            return slabs, snapshots

        left, left_response, right, right_response = accepted
        for _ in range(bisection_steps):
            midpoint = 0.5 * (left + right)
            midpoint_response = _query(midpoint, "bisect")
            if midpoint_response is None:
                return slabs, snapshots
            if _rank_increases(row_matrix, midpoint_response - left_response):
                right = midpoint
                right_response = midpoint_response
            else:
                left = midpoint
                left_response = midpoint_response

        if not _rank_increases(row_matrix, right_response - left_response):
            return slabs
        normal_unit, midpoint_value, width = _slab_from_bracket(left, left_response, right, right_response)
        row_matrix = np.vstack([row_matrix, normal_unit[None, :]])
        slabs.append(
            Slab(
                query_count=used_queries,
                normal_unit=normal_unit,
                midpoint=midpoint_value,
                width=width,
            )
        )

    return slabs, snapshots


def estimate_bias_from_slabs(slabs: list[Slab], rank: int, query_budget: int) -> dict[str, object]:
    available = [slab for slab in slabs if slab.query_count <= query_budget]
    if not available:
        return {
            "b_hat": np.zeros(rank, dtype=float),
            "rank_A": 0,
            "identification_status": "unidentified",
            "point_identified": False,
            "queries_used": 0,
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
    point_identified = bool(rank_A == rank)
    return {
        "b_hat": b_hat,
        "rank_A": rank_A,
        "identification_status": "full" if point_identified else "partial",
        "point_identified": point_identified,
        "queries_used": int(max(slab.query_count for slab in available)),
        "sigma_min_A_unit": sigma_min_full,
        "sigma_min_nonzero": sigma_min_nonzero,
        "slabs_used": len(available),
        "mean_slab_width": float(np.mean(widths)),
        "max_slab_width": max_slab_width,
        "slab_width_l2": slab_width_l2,
        "certificate_bound_l2": certificate_bound_l2,
        "certificate_bound_max": certificate_bound_max,
    }


def _null_bias_estimate(
    b_hat: np.ndarray,
    *,
    rank: int,
    query_budget: int,
    status: str,
) -> dict[str, object]:
    return {
        "b_hat": np.asarray(b_hat, dtype=float),
        "rank_A": 0,
        "identification_status": status,
        "point_identified": False,
        "queries_used": 0,
        "sigma_min_A_unit": 0.0,
        "sigma_min_nonzero": 0.0,
        "slabs_used": 0,
        "mean_slab_width": float("nan"),
        "max_slab_width": float("nan"),
        "slab_width_l2": float("nan"),
        "certificate_bound_l2": float("nan"),
        "certificate_bound_max": float("nan"),
    }


def _query_diagnostics_at_budget(
    snapshots: list[QuerySnapshot],
    query_budget: int,
) -> dict[str, float | int]:
    eligible = [snapshot for snapshot in snapshots if snapshot.query_count <= query_budget]
    if not eligible:
        return {
            "query_search_used": 0,
            "query_bisect_used": 0,
            "response_change_pairs": 0,
            "independent_change_pairs": 0,
        }
    snapshot = eligible[-1]
    return {
        "query_search_used": int(snapshot.search_queries),
        "query_bisect_used": int(snapshot.bisection_queries),
        "response_change_pairs": int(snapshot.response_change_pairs),
        "independent_change_pairs": int(snapshot.independent_change_pairs),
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
    query_strategy: str,
    bisection_steps: int,
    n_random_chords: int,
    grid_delta: float,
    grid_delta_mode: str,
    grid_order: str,
    max_grid_points: int,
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
    grid_bounds_lo, grid_bounds_hi = _grid_bounds(coords, query_radius_scale)
    if grid_delta_mode == "absolute":
        effective_grid_delta = float(grid_delta)
    elif grid_delta_mode == "relative_box":
        effective_grid_delta = float(grid_delta) * max(float(np.max(grid_bounds_hi - grid_bounds_lo)), 1e-6)
    else:
        raise ValueError(f"Unsupported grid_delta_mode: {grid_delta_mode}")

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
    query_snapshots: list[QuerySnapshot] = []
    if query_strategy in {"null", "random_null"}:
        slabs = []
    elif query_strategy == "chord":
        slabs = collect_slabs(
            oracle,
            coords,
            max_queries=max(q_values),
            bisection_steps=bisection_steps,
            n_random_chords=n_random_chords,
            query_radius_scale=query_radius_scale,
            seed=seed + 17,
        )
    elif query_strategy == "grid":
        slabs, query_snapshots = collect_grid_slabs(
            oracle,
            coords,
            max_queries=max(q_values),
            bisection_steps=bisection_steps,
            grid_delta=grid_delta,
            grid_delta_mode=grid_delta_mode,
            grid_order=grid_order,
            query_radius_scale=query_radius_scale,
            max_grid_points=max_grid_points,
        )
    else:
        raise ValueError(f"Unsupported query strategy: {query_strategy}")

    rows: list[dict[str, object]] = []
    estimated_cache: dict[tuple[float, ...], ExactEquilibrium] = {}
    for query_budget in q_values:
        if query_strategy == "null":
            estimate = _null_bias_estimate(
                np.zeros(rank, dtype=float),
                rank=rank,
                query_budget=query_budget,
                status="null_zero",
            )
        elif query_strategy == "random_null":
            random_guess_rng = np.random.default_rng(seed + 7919)
            random_guess = _unit(random_guess_rng.normal(size=rank)) * b_span_norm
            estimate = _null_bias_estimate(
                random_guess,
                rank=rank,
                query_budget=query_budget,
                status="null_random",
            )
        else:
            estimate = estimate_bias_from_slabs(slabs, rank, query_budget)
        query_diagnostics = _query_diagnostics_at_budget(query_snapshots, query_budget)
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
                "query_strategy": query_strategy,
                "bias_scale_mode": bias_scale_mode,
                "c": float(c_value),
                "grid_delta": float(grid_delta) if query_strategy == "grid" else float("nan"),
                "grid_delta_mode": grid_delta_mode if query_strategy == "grid" else "",
                "grid_order": grid_order if query_strategy == "grid" else "",
                "effective_grid_delta": effective_grid_delta if query_strategy == "grid" else float("nan"),
                "grid_refinement_steps": int(bisection_steps) if query_strategy == "grid" else 0,
                "grid_refinement_tolerance": (
                    effective_grid_delta / float(2**bisection_steps)
                    if query_strategy == "grid"
                    else float("nan")
                ),
                "rho_interquantile": rho,
                "relative_span_bias": b_span_norm / rho,
                "b_norm": b_full_norm,
                "b_span_norm": b_span_norm,
                "b_span_fraction": span_fraction,
                "Q": int(query_budget),
                "rank_A": int(estimate["rank_A"]),
                "identification_status": str(estimate["identification_status"]),
                "point_identified": bool(estimate["point_identified"]),
                "queries_used": int(estimate["queries_used"]),
                "query_search_used": int(query_diagnostics["query_search_used"]),
                "query_bisect_used": int(query_diagnostics["query_bisect_used"]),
                "response_change_pairs": int(query_diagnostics["response_change_pairs"]),
                "independent_change_pairs": int(query_diagnostics["independent_change_pairs"]),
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
    group_keys = ["direction"]
    if "query_strategy" in raw.columns:
        group_keys.append("query_strategy")
    for key, group in raw.groupby(group_keys):
        label = " / ".join(str(part) for part in (key if isinstance(key, tuple) else (key,)))
        agg = group.groupby("Q", as_index=False)["rank_A"].mean()
        ax.plot(agg["Q"], agg["rank_A"], marker="o", linewidth=2, label=label)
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
    for key, group in plot_frame.groupby(group_keys):
        label = " / ".join(str(part) for part in (key if isinstance(key, tuple) else (key,)))
        agg = group.groupby("Q", as_index=False)["epsilon_plot"].median()
        ax.plot(agg["Q"], agg["epsilon_plot"], marker="o", linewidth=2, label=label)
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
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--query-strategy",
        choices=["chord", "grid", "null", "random_null"],
        default="chord",
        help=(
            "chord keeps the old randomized chord-bisection implementation; "
            "grid uses the theorem-style delta-grid search followed by active-slab refinement; "
            "null skips recovery and evaluates the forward solver at c_hat=0; "
            "random_null skips recovery and evaluates a random support-span conflict with "
            "the same norm as the true conflict."
        ),
    )
    parser.add_argument(
        "--bisection-steps",
        type=int,
        default=8,
        help=(
            "Number of midpoint refinements after a boundary pair is found. "
            "For grid, this gives h = effective_grid_delta / 2**bisection_steps."
        ),
    )
    parser.add_argument("--n-random-chords", type=int, default=16)
    parser.add_argument("--grid-delta", type=float, default=0.5)
    parser.add_argument(
        "--grid-delta-mode",
        choices=["absolute", "relative_box"],
        default="absolute",
        help=(
            "absolute uses grid_delta in support-span coordinates; relative_box uses "
            "grid_delta times the largest side length of the support-span query box."
        ),
    )
    parser.add_argument(
        "--grid-order",
        choices=["lexicographic", "center_out"],
        default="lexicographic",
        help="Order used to visit the same deterministic delta-grid.",
    )
    parser.add_argument("--max-grid-points", type=int, default=200000)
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


def _run_configuration_task(task: dict[str, object]) -> list[dict[str, object]]:
    return _run_configuration(**task)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.jobs < 1:
        raise ValueError("jobs must be at least 1.")
    if args.bisection_steps < 0:
        raise ValueError("bisection_steps must be nonnegative.")

    tasks: list[dict[str, object]] = []
    for dataset in args.datasets:
        for model in args.models:
            for support_size in args.support_sizes:
                if support_size < 2:
                    raise ValueError("support sizes must be at least 2.")
                for direction in args.directions:
                    for direction_repeat in range(args.direction_repeats):
                        repeat_seed = args.seed + 1009 * direction_repeat
                        for c_value in args.c_values:
                            tasks.append(
                                {
                                    "dataset": dataset,
                                    "model": model,
                                    "support_size": support_size,
                                    "direction_name": direction,
                                    "direction_repeat": direction_repeat,
                                    "c_value": c_value,
                                    "bias_scale_mode": args.bias_scale_mode,
                                    "q_values": args.q_values,
                                    "prior_run_dir": args.prior_run_dir,
                                    "run_index": args.run_index,
                                    "seed": repeat_seed,
                                    "query_strategy": args.query_strategy,
                                    "bisection_steps": args.bisection_steps,
                                    "n_random_chords": args.n_random_chords,
                                    "grid_delta": args.grid_delta,
                                    "grid_delta_mode": args.grid_delta_mode,
                                    "grid_order": args.grid_order,
                                    "max_grid_points": args.max_grid_points,
                                    "query_radius_scale": args.query_radius_scale,
                                    "config_timeout_minutes": args.config_timeout_minutes,
                                }
                            )

    if args.jobs == 1:
        grouped_rows = [_run_configuration_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as executor:
            grouped_rows = list(executor.map(_run_configuration_task, tasks))
    all_rows = [row for group in grouped_rows for row in group]

    raw = pd.DataFrame(all_rows)
    raw_path = output_dir / "empirical_inverse_forward_raw.csv"
    summary_path = output_dir / "empirical_inverse_forward_summary.csv"
    config_path = output_dir / "config.json"
    raw.to_csv(raw_path, index=False)
    summary = (
        raw.groupby(
            [
                "dataset",
                "model",
                "support_size",
                "direction",
                "query_strategy",
                "grid_delta_mode",
                "grid_order",
                "Q",
            ],
            as_index=False,
        )
        .agg(
            configs=("c", "count"),
            grid_delta_mean=("grid_delta", "mean"),
            effective_grid_delta_mean=("effective_grid_delta", "mean"),
            grid_refinement_tolerance_mean=("grid_refinement_tolerance", "mean"),
            rank_A_mean=("rank_A", "mean"),
            point_identified_rate=("point_identified", "mean"),
            query_search_used_mean=("query_search_used", "mean"),
            query_bisect_used_mean=("query_bisect_used", "mean"),
            response_change_pairs_mean=("response_change_pairs", "mean"),
            independent_change_pairs_mean=("independent_change_pairs", "mean"),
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
        .sort_values(
            [
                "dataset",
                "model",
                "support_size",
                "direction",
                "query_strategy",
                "grid_delta_mode",
                "grid_order",
                "Q",
            ]
        )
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
        "jobs": args.jobs,
        "query_strategy": args.query_strategy,
        "bisection_steps": args.bisection_steps,
        "n_random_chords": args.n_random_chords,
        "grid_delta": args.grid_delta,
        "grid_delta_mode": args.grid_delta_mode,
        "grid_order": args.grid_order,
        "grid_refinement_tolerance": (
            float(args.grid_delta) / float(2**args.bisection_steps)
            if args.grid_delta_mode == "absolute"
            else "effective_grid_delta / 2**bisection_steps"
        ),
        "max_grid_points": args.max_grid_points,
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
