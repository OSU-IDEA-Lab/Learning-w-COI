#!/usr/bin/env python3
"""Random-query baseline for inverse conflict recovery."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from run_empirical_inverse_forward_exact import (
    _direction,
    _grid_bounds,
    _ic_violation,
    _interquantile_spread,
    _load_weight_bank,
    _orthogonal_complement,
    _prior_bank_path,
    _rank_increases,
    _reduce_support,
    _same_response,
    _slab_from_bracket,
    QuerySnapshot,
    Slab,
    estimate_bias_from_slabs,
    solve_exact_equilibrium,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR_RUN_DIR = ROOT / "data" / "results" / "noiseless" / "bias_sweep_abs005_support50_svm_mlp"
DEFAULT_GRID_SUMMARY = (
    ROOT
    / "data"
    / "results"
    / "inverse_forward"
    / "paper"
    / "query_breakdown"
    / "query_breakdown_summary.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["credit_approval", "adult", "prosper", "bar_pass_prediction"],
    )
    parser.add_argument("--models", nargs="+", default=["linear_svm", "torch_mlp"])
    parser.add_argument("--support-size", type=int, default=10)
    parser.add_argument("--direction-repeats", type=int, default=5)
    parser.add_argument("--random-query-repeats", type=int, default=1)
    parser.add_argument("--c-values", nargs="+", type=float, default=[0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--q-values", nargs="+", type=int, default=[100, 2000, 10000, 100000])
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--query-radius-scale", type=float, default=1.0)
    parser.add_argument(
        "--certified",
        action="store_true",
        help="Bisect random response-changing pairs and report certified slab rank.",
    )
    parser.add_argument(
        "--certified-detection",
        choices=["complement_chord", "response_pair"],
        default="complement_chord",
        help=(
            "complement_chord samples an anchor and a random direction in the current "
            "unidentified subspace; response_pair pairs random reports by observed label."
        ),
    )
    parser.add_argument("--bisection-steps", type=int, default=8)
    parser.add_argument(
        "--candidate-pair-window",
        type=int,
        default=500,
        help="Number of previous random reports considered when pairing a new response.",
    )
    parser.add_argument(
        "--min-random-step-frac",
        type=float,
        default=0.5,
        help="Minimum fraction of the feasible chord length used by complement_chord detection.",
    )
    parser.add_argument("--prior-run-dir", type=Path, default=DEFAULT_PRIOR_RUN_DIR)
    parser.add_argument("--grid-summary", type=Path, default=DEFAULT_GRID_SUMMARY)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "results" / "inverse_forward" / "paper" / "random_query_baseline",
    )
    return parser.parse_args()


def _rank_of_means(means: np.ndarray) -> int:
    if len(means) <= 1:
        return 0
    centered = means - np.mean(means, axis=0, keepdims=True)
    return int(np.linalg.matrix_rank(centered, tol=1e-8))


def _oracle_labels_for_reports(means: np.ndarray, bias: np.ndarray, reports: np.ndarray) -> np.ndarray:
    targets = reports + bias[None, :]
    losses = np.sum((targets[:, None, :] - means[None, :, :]) ** 2, axis=2)
    return np.argmin(losses, axis=1)


def _oracle_label(means: np.ndarray, bias: np.ndarray, report: np.ndarray) -> int:
    target = report + bias
    losses = np.sum((means - target[None, :]) ** 2, axis=1)
    return int(np.argmin(losses))


def _random_direction_in_subspace(subspace_basis: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if len(subspace_basis) == 0:
        raise ValueError("Cannot sample from the zero-dimensional subspace.")
    coeffs = rng.normal(size=len(subspace_basis))
    direction = coeffs @ subspace_basis
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        direction = subspace_basis[0].copy()
        norm = float(np.linalg.norm(direction))
    return direction / norm


def _feasible_step_interval(
    anchor: np.ndarray,
    direction: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
) -> tuple[float, float]:
    lower = -float("inf")
    upper = float("inf")
    for value, slope, lo, hi in zip(anchor, direction, bounds_lo, bounds_hi):
        if abs(float(slope)) <= 1e-14:
            continue
        t1 = (float(lo) - float(value)) / float(slope)
        t2 = (float(hi) - float(value)) / float(slope)
        lower = max(lower, min(t1, t2))
        upper = min(upper, max(t1, t2))
    return lower, upper


def _sample_complement_chord_pair(
    row_matrix: np.ndarray,
    rank: int,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    rng: np.random.Generator,
    *,
    min_random_step_frac: float,
    max_attempts: int = 100,
) -> tuple[np.ndarray, np.ndarray] | None:
    complement = _orthogonal_complement(row_matrix, rank)
    if len(complement) == 0:
        return None
    min_frac = min(max(float(min_random_step_frac), 0.0), 1.0)
    for _ in range(max_attempts):
        anchor = rng.uniform(bounds_lo, bounds_hi)
        direction = _random_direction_in_subspace(complement, rng)
        lower, upper = _feasible_step_interval(anchor, direction, bounds_lo, bounds_hi)
        candidates: list[tuple[float, float]] = []
        if upper > 1e-12:
            candidates.append((min_frac * upper, upper))
        if lower < -1e-12:
            candidates.append((lower, min_frac * lower))
        if not candidates:
            continue
        lo, hi = candidates[int(rng.integers(len(candidates)))]
        step = rng.uniform(lo, hi)
        if abs(float(step)) <= 1e-12:
            continue
        return anchor, anchor + step * direction
    return None


def _collect_certified_complement_chord_slabs(
    means: np.ndarray,
    bias: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    *,
    max_queries: int,
    bisection_steps: int,
    target_rank: int,
    min_random_step_frac: float,
    seed: int,
) -> tuple[list[Slab], list[QuerySnapshot], int]:
    rank = means.shape[1]
    query_rng = np.random.default_rng(seed)
    observed_labels: set[int] = set()
    slabs: list[Slab] = []
    row_matrix = np.empty((0, rank), dtype=float)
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

    def _query(report: np.ndarray, phase: str) -> int | None:
        nonlocal used_queries, search_queries, bisection_queries
        if used_queries >= max_queries:
            return None
        label = _oracle_label(means, bias, report)
        observed_labels.add(label)
        used_queries += 1
        if phase == "search":
            search_queries += 1
        elif phase == "bisect":
            bisection_queries += 1
        else:
            raise ValueError(f"Unsupported query phase: {phase}")
        _record_snapshot()
        return label

    while used_queries + 2 <= max_queries and int(np.linalg.matrix_rank(row_matrix, tol=1e-8)) < target_rank:
        pair = _sample_complement_chord_pair(
            row_matrix,
            rank,
            bounds_lo,
            bounds_hi,
            query_rng,
            min_random_step_frac=min_random_step_frac,
        )
        if pair is None:
            break
        left, right = pair
        left_label = _query(left, "search")
        if left_label is None:
            break
        right_label = _query(right, "search")
        if right_label is None:
            break
        left_response = means[int(left_label)].copy()
        right_response = means[int(right_label)].copy()
        if _same_response(left_response, right_response):
            continue

        response_change_pairs += 1
        rank_changed = _rank_increases(row_matrix, right_response - left_response)
        if rank_changed:
            independent_change_pairs += 1
        _record_snapshot()
        if not rank_changed:
            continue

        for _ in range(bisection_steps):
            midpoint = 0.5 * (left + right)
            midpoint_label = _query(midpoint, "bisect")
            if midpoint_label is None:
                return slabs, snapshots, len(observed_labels)
            midpoint_response = means[int(midpoint_label)].copy()
            if _same_response(midpoint_response, left_response):
                left = midpoint
                left_label = midpoint_label
                left_response = midpoint_response
            else:
                right = midpoint
                right_label = midpoint_label
                right_response = midpoint_response

        if not _rank_increases(row_matrix, right_response - left_response):
            continue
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

    return slabs, snapshots, len(observed_labels)


def _collect_certified_random_slabs(
    means: np.ndarray,
    bias: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    *,
    max_queries: int,
    bisection_steps: int,
    candidate_pair_window: int,
    target_rank: int,
    seed: int,
) -> tuple[list[Slab], list[QuerySnapshot], int]:
    rank = means.shape[1]
    query_rng = np.random.default_rng(seed)
    representative_by_label: dict[int, np.ndarray] = {}
    slabs: list[Slab] = []
    row_matrix = np.empty((0, rank), dtype=float)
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

    def _query_search() -> tuple[np.ndarray, int] | None:
        nonlocal used_queries, search_queries
        if used_queries >= max_queries:
            return None
        report = query_rng.uniform(bounds_lo, bounds_hi)
        label = _oracle_label(means, bias, report)
        used_queries += 1
        search_queries += 1
        _record_snapshot()
        return report, label

    def _query_bisect(report: np.ndarray) -> int | None:
        nonlocal used_queries, bisection_queries
        if used_queries >= max_queries:
            return None
        label = _oracle_label(means, bias, report)
        used_queries += 1
        bisection_queries += 1
        _record_snapshot()
        return label

    while used_queries < max_queries and int(np.linalg.matrix_rank(row_matrix, tol=1e-8)) < target_rank:
        queried = _query_search()
        if queried is None:
            break
        report, label = queried

        candidate_items = [
            (candidate_label, candidate_report)
            for candidate_label, candidate_report in representative_by_label.items()
            if candidate_label != label
        ]
        if label not in representative_by_label:
            representative_by_label[label] = report.copy()
        if not candidate_items:
            continue

        best_label = None
        best_report = None
        best_diff = None
        for candidate_label, candidate_report in candidate_items:
            diff = means[label] - means[candidate_label]
            if _rank_increases(row_matrix, diff):
                best_label = candidate_label
                best_report = candidate_report
                best_diff = diff
                break
        response_change_pairs += 1
        rank_changed = best_label is not None and best_report is not None and best_diff is not None
        if rank_changed:
            independent_change_pairs += 1
        _record_snapshot()
        if not rank_changed:
            continue

        left = best_report.copy()
        right = report.copy()
        left_label = int(best_label)
        right_label = label
        left_response = means[left_label].copy()
        right_response = means[right_label].copy()
        if _same_response(left_response, right_response):
            continue

        for _ in range(bisection_steps):
            midpoint = 0.5 * (left + right)
            midpoint_label = _query_bisect(midpoint)
            if midpoint_label is None:
                return slabs, snapshots, len(representative_by_label)
            midpoint_response = means[midpoint_label].copy()
            if _same_response(midpoint_response, left_response):
                left = midpoint
                left_label = midpoint_label
                left_response = midpoint_response
            else:
                right = midpoint
                right_label = midpoint_label
                right_response = midpoint_response

        if not _rank_increases(row_matrix, right_response - left_response):
            continue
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

    return slabs, snapshots, len(representative_by_label)


def _task(task: dict[str, object]) -> list[dict[str, object]]:
    dataset = str(task["dataset"])
    model = str(task["model"])
    support_size = int(task["support_size"])
    direction_repeat = int(task["direction_repeat"])
    random_repeat = int(task["random_repeat"])
    c_value = float(task["c_value"])
    q_values = list(task["q_values"])
    prior_run_dir = Path(task["prior_run_dir"])
    run_index = int(task["run_index"])
    seed = int(task["seed"])
    query_radius_scale = float(task["query_radius_scale"])
    certified = bool(task["certified"])
    certified_detection = str(task["certified_detection"])
    bisection_steps = int(task["bisection_steps"])
    candidate_pair_window = int(task["candidate_pair_window"])
    min_random_step_frac = float(task["min_random_step_frac"])

    weights = _load_weight_bank(_prior_bank_path(dataset, model, run_index, prior_run_dir))[:support_size]
    reduced = _reduce_support(weights)
    coords = reduced.coords
    direction_rng = np.random.default_rng(seed + 1009 * direction_repeat)
    direction_full = _direction(
        reduced,
        kind="random_span",
        rng=direction_rng,
        ambient_dim=weights.shape[1],
    )
    rho = _interquantile_spread(weights @ direction_full)
    b_full = c_value * rho * direction_full
    b_coords = reduced.basis @ b_full

    true_equilibrium = solve_exact_equilibrium(coords, b_coords)
    oracle_rank = _rank_of_means(true_equilibrium.means)
    bounds_lo, bounds_hi = _grid_bounds(coords, query_radius_scale)
    query_rng = np.random.default_rng(seed + 1009 * direction_repeat + 104729 * random_repeat + 1000003)
    reports = query_rng.uniform(bounds_lo, bounds_hi, size=(max(q_values), coords.shape[1]))
    labels = _oracle_labels_for_reports(true_equilibrium.means, b_coords, reports)
    certified_slabs: list[Slab] = []
    certified_snapshots: list[QuerySnapshot] = []
    certified_observed_responses = 0
    if certified:
        if certified_detection == "response_pair":
            certified_slabs, certified_snapshots, certified_observed_responses = _collect_certified_random_slabs(
                true_equilibrium.means,
                b_coords,
                bounds_lo,
                bounds_hi,
                max_queries=max(q_values),
                bisection_steps=bisection_steps,
                candidate_pair_window=candidate_pair_window,
                target_rank=oracle_rank,
                seed=seed + 1009 * direction_repeat + 104729 * random_repeat + 1000003,
            )
        elif certified_detection == "complement_chord":
            certified_slabs, certified_snapshots, certified_observed_responses = (
                _collect_certified_complement_chord_slabs(
                    true_equilibrium.means,
                    b_coords,
                    bounds_lo,
                    bounds_hi,
                    max_queries=max(q_values),
                    bisection_steps=bisection_steps,
                    target_rank=oracle_rank,
                    min_random_step_frac=min_random_step_frac,
                    seed=seed + 1009 * direction_repeat + 104729 * random_repeat + 1000003,
                )
            )
        else:
            raise ValueError(f"Unsupported certified detection mode: {certified_detection}")

    rows: list[dict[str, object]] = []
    estimated_cache: dict[tuple[float, ...], object] = {}
    for query_budget in q_values:
        observed_labels = np.unique(labels[: int(query_budget)])
        observed_rank = _rank_of_means(true_equilibrium.means[observed_labels])
        certified_estimate = estimate_bias_from_slabs(certified_slabs, coords.shape[1], int(query_budget))
        certified_rank = int(certified_estimate["rank_A"])
        snapshot = [item for item in certified_snapshots if item.query_count <= int(query_budget)]
        if snapshot:
            latest = snapshot[-1]
            certified_search = latest.search_queries
            certified_bisect = latest.bisection_queries
            certified_boundaries = latest.response_change_pairs
            certified_independent = latest.independent_change_pairs
        else:
            certified_search = certified_bisect = certified_boundaries = certified_independent = 0
        rank_A = certified_rank if certified else observed_rank
        b_hat = np.asarray(certified_estimate["b_hat"], dtype=float) if certified else np.zeros(coords.shape[1])
        if certified:
            cache_key = tuple(np.round(b_hat, 10))
            if cache_key not in estimated_cache:
                estimated_cache[cache_key] = solve_exact_equilibrium(coords, b_hat)
            estimated_equilibrium = estimated_cache[cache_key]
            epsilon_under_true = _ic_violation(
                coords,
                estimated_equilibrium.labels,
                estimated_equilibrium.means,
                b_coords,
            )
            utility_gap = float(estimated_equilibrium.utility - true_equilibrium.utility)
            estimated_n_cells = int(estimated_equilibrium.n_cells)
            estimated_solve_time = float(estimated_equilibrium.solve_time)
            estimated_n_partitions_checked = int(estimated_equilibrium.n_partitions_checked)
        else:
            epsilon_under_true = float("nan")
            utility_gap = float("nan")
            estimated_n_cells = 0
            estimated_solve_time = float("nan")
            estimated_n_partitions_checked = 0
        normalizer = rho * rho if rho > 0.0 else float("nan")
        utility_gap_abs = abs(utility_gap) if np.isfinite(utility_gap) else float("nan")
        epsilon_normalized = (
            float(epsilon_under_true) / normalizer
            if np.isfinite(epsilon_under_true) and np.isfinite(normalizer) and normalizer > 0.0
            else float("nan")
        )
        utility_gap_abs_normalized = (
            utility_gap_abs / normalizer
            if np.isfinite(utility_gap_abs) and np.isfinite(normalizer) and normalizer > 0.0
            else float("nan")
        )
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "run": run_index,
                "support_size": support_size,
                "direction": "random_span",
                "direction_repeat": direction_repeat,
                "random_query_repeat": random_repeat,
                "c": c_value,
                "rho_interquantile": float(rho),
                "Q": int(query_budget),
                "support_rank": int(coords.shape[1]),
                "oracle_rank": oracle_rank,
                "observed_responses": int(certified_observed_responses if certified else len(observed_labels)),
                "random_observed_responses": int(len(observed_labels)),
                "random_response_rank": observed_rank,
                "rank_A": rank_A,
                "rank_coverage": rank_A / oracle_rank if oracle_rank > 0 else float("nan"),
                "certified": certified,
                "certified_detection": certified_detection if certified else "",
                "query_search_used": certified_search,
                "query_bisect_used": certified_bisect,
                "response_change_pairs": certified_boundaries,
                "independent_change_pairs": certified_independent,
                "slabs_used": int(certified_estimate["slabs_used"] if certified else 0),
                "mean_slab_width": float(certified_estimate["mean_slab_width"] if certified else float("nan")),
                "max_slab_width": float(certified_estimate["max_slab_width"] if certified else float("nan")),
                "b_error_span": float(np.linalg.norm(b_hat - b_coords)) if certified else float("nan"),
                "known_n_cells": int(true_equilibrium.n_cells),
                "estimated_n_cells": estimated_n_cells,
                "partition_count_match": bool(estimated_n_cells == true_equilibrium.n_cells) if certified else False,
                "utility_known": float(true_equilibrium.utility),
                "utility_gap_signed": utility_gap,
                "utility_gap_abs": utility_gap_abs,
                "utility_gap_abs_normalized": utility_gap_abs_normalized,
                "epsilon_IC_under_true": float(epsilon_under_true),
                "epsilon_IC_normalized": epsilon_normalized,
                "true_solve_time": float(true_equilibrium.solve_time),
                "estimated_solve_time": estimated_solve_time,
                "estimated_n_partitions_checked": estimated_n_partitions_checked,
            }
        )
    return rows


def _fmt(mean: float, std: float) -> str:
    if not np.isfinite(std):
        std = 0.0
    return f"\\({mean:.2f} \\pm {std:.2f}\\)"


def _q_label(query: int) -> str:
    labels = {100: "100", 2000: r"2\mathrm{k}", 10000: r"10\mathrm{k}", 100000: r"100\mathrm{k}"}
    return labels.get(query, str(query))


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be positive.")
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for dataset in args.datasets:
        for model in args.models:
            for direction_repeat in range(args.direction_repeats):
                for random_repeat in range(args.random_query_repeats):
                    for c_value in args.c_values:
                        tasks.append(
                            {
                                "dataset": dataset,
                                "model": model,
                                "support_size": args.support_size,
                                "direction_repeat": direction_repeat,
                                "random_repeat": random_repeat,
                                "c_value": c_value,
                                "q_values": args.q_values,
                                "prior_run_dir": args.prior_run_dir,
                                "run_index": args.run_index,
                                "seed": args.seed,
                                "query_radius_scale": args.query_radius_scale,
                                "certified": args.certified,
                                "certified_detection": args.certified_detection,
                                "bisection_steps": args.bisection_steps,
                                "candidate_pair_window": args.candidate_pair_window,
                                "min_random_step_frac": args.min_random_step_frac,
                            }
                        )

    if args.jobs == 1:
        grouped = [_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks))) as executor:
            grouped = list(executor.map(_task, tasks))
    raw = pd.DataFrame([row for rows in grouped for row in rows])
    raw_path = output_dir / "random_query_baseline_raw.csv"
    summary_path = output_dir / "random_query_baseline_summary.csv"
    comparison_path = output_dir / "random_vs_grid_rank_coverage.csv"
    raw.to_csv(raw_path, index=False)

    summary = (
        raw.groupby("Q", as_index=False)
        .agg(
            configs=("rank_A", "count"),
            observed_responses_mean=("observed_responses", "mean"),
            observed_responses_std=("observed_responses", "std"),
            rank_A_mean=("rank_A", "mean"),
            rank_A_std=("rank_A", "std"),
            rank_coverage_mean=("rank_coverage", "mean"),
            rank_coverage_std=("rank_coverage", "std"),
            query_search_mean=("query_search_used", "mean"),
            query_bisect_mean=("query_bisect_used", "mean"),
            response_change_mean=("response_change_pairs", "mean"),
            independent_change_mean=("independent_change_pairs", "mean"),
            epsilon_IC_mean=("epsilon_IC_under_true", "mean"),
            epsilon_IC_std=("epsilon_IC_under_true", "std"),
            epsilon_IC_normalized_mean=("epsilon_IC_normalized", "mean"),
            epsilon_IC_normalized_std=("epsilon_IC_normalized", "std"),
            utility_gap_abs_mean=("utility_gap_abs", "mean"),
            utility_gap_abs_std=("utility_gap_abs", "std"),
            utility_gap_abs_normalized_mean=("utility_gap_abs_normalized", "mean"),
            utility_gap_abs_normalized_std=("utility_gap_abs_normalized", "std"),
            partition_match_rate=("partition_count_match", "mean"),
            b_error_span_mean=("b_error_span", "mean"),
            b_error_span_std=("b_error_span", "std"),
        )
        .sort_values("Q")
    )
    summary.to_csv(summary_path, index=False)

    comparison = summary[["Q", "rank_coverage_mean", "rank_coverage_std"]].copy()
    if args.certified:
        comparison["method"] = (
            "Certified random search"
            if args.certified_detection == "complement_chord"
            else "Certified random response-pair search"
        )
    else:
        comparison["method"] = "Random queries"
    if args.grid_summary.exists():
        grid = pd.read_csv(args.grid_summary)
        grid_comparison = grid[["Q", "rank_coverage_mean", "rank_coverage_std"]].copy()
        grid_comparison["method"] = "Grid active search"
        comparison = pd.concat([comparison, grid_comparison], ignore_index=True)
    comparison.to_csv(comparison_path, index=False)

    print(f"Saved raw random baseline to {raw_path.relative_to(ROOT)}")
    print(f"Saved summary to {summary_path.relative_to(ROOT)}")
    print(f"Saved comparison to {comparison_path.relative_to(ROOT)}")
    print()
    print(comparison.sort_values(["method", "Q"]).to_string(index=False))
    print()
    print("LaTeX comparison rows:")
    for method, group in comparison.groupby("method", sort=False):
        cells = []
        for query in args.q_values:
            row = group[group["Q"] == query]
            if row.empty:
                cells.append("--")
            else:
                cells.append(_fmt(float(row.iloc[0]["rank_coverage_mean"]), float(row.iloc[0]["rank_coverage_std"])))
        print(f"{method} & " + " & ".join(cells) + r" \\")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
