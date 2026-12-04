from __future__ import annotations

import numpy as np

from learning_w_coi.priors.types import ICRepairResult, ReassignThenMergeResult


def _validate_inputs(
    support: np.ndarray,
    conflict: np.ndarray,
    probs: np.ndarray | None,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    support = np.asarray(support, dtype=float)
    conflict = np.asarray(conflict, dtype=float)
    if support.ndim != 2 or len(support) == 0:
        raise ValueError("support must have shape (n, d) with n >= 1.")
    if conflict.shape != (support.shape[1],):
        raise ValueError("conflict must be one-dimensional and match the support dimension.")
    if not np.all(np.isfinite(support)) or not np.all(np.isfinite(conflict)):
        raise ValueError("support and conflict must contain only finite values.")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative.")

    if probs is None:
        probs = np.full(len(support), 1.0 / len(support), dtype=float)
    else:
        probs = np.asarray(probs, dtype=float)
        if probs.shape != (len(support),):
            raise ValueError("probs must have one positive weight per support point.")
        if not np.all(np.isfinite(probs)) or np.any(probs <= 0):
            raise ValueError("probs must be finite and strictly positive.")
        probs = probs / float(np.sum(probs))
    return support, conflict, probs


def _cell_statistics(
    support: np.ndarray,
    probs: np.ndarray,
    cells: list[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    masses = np.empty(len(cells), dtype=float)
    means = np.empty((len(cells), support.shape[1]), dtype=float)
    assignment = np.empty(len(support), dtype=int)
    for cell_index, cell in enumerate(cells):
        indices = np.asarray(cell, dtype=int)
        cell_probs = probs[indices]
        masses[cell_index] = float(np.sum(cell_probs))
        means[cell_index] = np.average(support[indices], axis=0, weights=cell_probs)
        assignment[indices] = cell_index
    return masses, means, assignment


def _best_response_diagnostics(
    support: np.ndarray,
    conflict: np.ndarray,
    posterior_means: np.ndarray,
    assignment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    targets = support + conflict
    losses = (
        np.sum(targets**2, axis=1)[:, None]
        + np.sum(posterior_means**2, axis=1)[None, :]
        - 2.0 * (targets @ posterior_means.T)
    )
    preferred = np.argmin(losses, axis=1)
    assigned_losses = np.sum((posterior_means[assignment] - targets) ** 2, axis=1)
    preferred_losses = np.sum((posterior_means[preferred] - targets) ** 2, axis=1)
    gains = assigned_losses - preferred_losses
    gains = np.maximum(gains, 0.0)
    return preferred, gains, float(np.max(gains, initial=0.0))


def batch_merge_ic_repair(
    support: np.ndarray,
    conflict: np.ndarray,
    probs: np.ndarray | None = None,
    *,
    epsilon: float = 0.0,
    support_index: int | None = None,
    initial_cells: list[tuple[int, ...]] | None = None,
) -> ICRepairResult:
    """Repair full revelation by batch-merging cells with profitable deviations.

    At each round, every support point is assigned its best-response cell. The
    resulting violating cell pairs are ordered by Ward cost, and a deterministic
    greedy matching is merged in parallel. The returned partition is certified
    to have maximum deviation gain at most ``epsilon``.

    ``initial_cells`` defaults to full revelation. Supplying another partition,
    such as a factorized scalar partition, repairs that partition by coarsening
    it. ``support_index`` optionally identifies the realized user model.
    """
    support, conflict, probs = _validate_inputs(support, conflict, probs, epsilon)
    if support_index is not None:
        if isinstance(support_index, (bool, np.bool_)) or not isinstance(
            support_index, (int, np.integer)
        ):
            raise ValueError("support_index must be an integer or None.")
        support_index = int(support_index)
        if not 0 <= support_index < len(support):
            raise ValueError("support_index is outside the support.")

    if initial_cells is None:
        cells = [(index,) for index in range(len(support))]
    else:
        cells = [tuple(sorted(int(index) for index in cell)) for cell in initial_cells]
        if not cells or any(not cell for cell in cells):
            raise ValueError("initial_cells must contain nonempty cells.")
        flattened = [index for cell in cells for index in cell]
        if sorted(flattened) != list(range(len(support))):
            raise ValueError("initial_cells must partition every support index exactly once.")
        cells = sorted(cells, key=lambda cell: cell[0])
    n_rounds = 0
    n_merges = 0

    while True:
        masses, means, assignment = _cell_statistics(support, probs, cells)
        preferred, gains, max_gain = _best_response_diagnostics(
            support,
            conflict,
            means,
            assignment,
        )
        violating_atoms = np.flatnonzero(gains > epsilon)
        if len(violating_atoms) == 0:
            break

        violating_pairs = {
            tuple(sorted((int(assignment[atom]), int(preferred[atom]))))
            for atom in violating_atoms
        }
        ordered_pairs: list[tuple[float, int, int]] = []
        for first, second in violating_pairs:
            ward_cost = (
                masses[first]
                * masses[second]
                / (masses[first] + masses[second])
                * float(np.sum((means[first] - means[second]) ** 2))
            )
            ordered_pairs.append((ward_cost, first, second))
        ordered_pairs.sort(key=lambda item: (item[0], cells[item[1]], cells[item[2]]))

        merged_indices: set[int] = set()
        selected_pairs: list[tuple[int, int]] = []
        for _, first, second in ordered_pairs:
            if first not in merged_indices and second not in merged_indices:
                selected_pairs.append((first, second))
                merged_indices.update((first, second))

        merged_partner = {first: second for first, second in selected_pairs}
        merged_partner.update({second: first for first, second in selected_pairs})
        next_cells: list[tuple[int, ...]] = []
        emitted: set[int] = set()
        for cell_index, cell in enumerate(cells):
            if cell_index in emitted:
                continue
            partner = merged_partner.get(cell_index)
            if partner is None:
                next_cells.append(cell)
            else:
                next_cells.append(tuple(sorted(cell + cells[partner])))
                emitted.add(partner)
            emitted.add(cell_index)

        cells = sorted(next_cells, key=lambda cell: cell[0])
        n_rounds += 1
        n_merges += len(selected_pairs)

    report_index = None if support_index is None else int(assignment[support_index])
    return ICRepairResult(
        support=support,
        probs=probs,
        conflict=conflict,
        epsilon=float(epsilon),
        cells=cells,
        masses=masses,
        posterior_means=means,
        assignment=assignment,
        preferred_cells=preferred,
        gains=gains,
        max_gain=max_gain,
        n_rounds=n_rounds,
        n_merges=n_merges,
        support_index=support_index,
        report_index=report_index,
        report_cell=None if report_index is None else cells[report_index],
        posterior_w_mean=None if report_index is None else means[report_index].copy(),
    )


def reassign_then_merge_ic_repair(
    support: np.ndarray,
    conflict: np.ndarray,
    probs: np.ndarray | None = None,
    *,
    move_budget: int | None = None,
    epsilon: float = 0.0,
    support_index: int | None = None,
) -> ReassignThenMergeResult:
    """Run maximum-gain point moves, then certify IC with merge fallback."""
    support, conflict, probs = _validate_inputs(support, conflict, probs, epsilon)
    if move_budget is None:
        move_budget = 10 * len(support)
    if isinstance(move_budget, (bool, np.bool_)) or not isinstance(
        move_budget, (int, np.integer)
    ):
        raise ValueError("move_budget must be a nonnegative integer or None.")
    move_budget = int(move_budget)
    if move_budget < 0:
        raise ValueError("move_budget must be nonnegative.")
    if support_index is not None:
        if isinstance(support_index, (bool, np.bool_)) or not isinstance(
            support_index, (int, np.integer)
        ):
            raise ValueError("support_index must be an integer or None.")
        support_index = int(support_index)
        if not 0 <= support_index < len(support):
            raise ValueError("support_index is outside the support.")

    cells = [(index,) for index in range(len(support))]
    phase1_moves = 0
    for _ in range(move_budget):
        _, means, assignment = _cell_statistics(support, probs, cells)
        preferred, gains, _ = _best_response_diagnostics(
            support,
            conflict,
            means,
            assignment,
        )
        most_tempted = int(np.argmax(gains))
        if gains[most_tempted] <= epsilon:
            partition = batch_merge_ic_repair(
                support,
                conflict,
                probs,
                epsilon=epsilon,
                support_index=support_index,
                initial_cells=cells,
            )
            return ReassignThenMergeResult(
                partition=partition,
                move_budget=move_budget,
                phase1_moves=phase1_moves,
                phase1_converged=True,
                fallback_used=False,
            )

        source = int(assignment[most_tempted])
        destination = int(preferred[most_tempted])
        next_cells = [list(cell) for cell in cells]
        next_cells[source].remove(most_tempted)
        next_cells[destination].append(most_tempted)
        cells = sorted(
            [tuple(sorted(cell)) for cell in next_cells if cell],
            key=lambda cell: cell[0],
        )
        phase1_moves += 1

    partition = batch_merge_ic_repair(
        support,
        conflict,
        probs,
        epsilon=epsilon,
        support_index=support_index,
        initial_cells=cells,
    )
    return ReassignThenMergeResult(
        partition=partition,
        move_budget=move_budget,
        phase1_moves=phase1_moves,
        phase1_converged=partition.n_merges == 0,
        fallback_used=True,
    )
