from __future__ import annotations

import numpy as np
import pytest

from learning_w_coi.priors import batch_merge_ic_repair, reassign_then_merge_ic_repair


def test_ic_repair_preserves_ic_full_revelation():
    support = np.array([[0.0], [2.0], [5.0]])
    result = batch_merge_ic_repair(support, np.array([0.2]))

    assert result.cells == [(0,), (1,), (2,)]
    assert result.n_rounds == 0
    assert result.n_merges == 0
    assert result.max_gain == pytest.approx(0.0)


def test_ic_repair_merges_a_violating_pair_and_certifies_result():
    support = np.array([[0.0], [1.0]])
    result = batch_merge_ic_repair(
        support,
        np.array([1.0]),
        probs=np.array([0.25, 0.75]),
        support_index=1,
    )

    assert result.cells == [(0, 1)]
    assert result.n_rounds == 1
    assert result.n_merges == 1
    assert result.max_gain == pytest.approx(0.0)
    assert result.report_index == 0
    assert result.report_cell == (0, 1)
    assert np.allclose(result.posterior_w_mean, [0.75])


def test_ic_repair_batch_merges_disjoint_pairs():
    support = np.array([[0.0], [1.0], [10.0], [11.0]])
    result = batch_merge_ic_repair(support, np.array([1.0]))

    assert result.cells == [(0, 1), (2, 3)]
    assert result.n_rounds == 1
    assert result.n_merges == 2
    assert result.max_gain <= result.epsilon


def test_ic_repair_epsilon_allows_small_deviation():
    support = np.array([[0.0], [1.0]])
    result = batch_merge_ic_repair(support, np.array([0.6]), epsilon=0.21)

    assert result.cells == [(0,), (1,)]
    assert result.max_gain == pytest.approx(0.2)


def test_ic_repair_certifies_random_instances():
    rng = np.random.default_rng(17)
    for _ in range(25):
        support = rng.normal(size=(12, 4))
        conflict = rng.normal(size=4)
        probs = rng.uniform(0.1, 1.0, size=12)
        result = batch_merge_ic_repair(support, conflict, probs)

        assert result.max_gain == pytest.approx(0.0)
        assert result.n_merges == len(support) - len(result.cells)
        assert sorted(index for cell in result.cells for index in cell) == list(range(12))


def test_ic_repair_coarsens_supplied_partition():
    support = np.array([[0.0], [1.0], [10.0], [11.0]])
    result = batch_merge_ic_repair(
        support,
        np.array([10.0]),
        initial_cells=[(0, 1), (2, 3)],
    )

    assert result.cells == [(0, 1, 2, 3)]
    assert result.n_merges == 1
    assert result.max_gain == pytest.approx(0.0)


def test_ic_repair_rejects_invalid_initial_partition():
    with pytest.raises(ValueError, match="partition every support index"):
        batch_merge_ic_repair(
            np.array([[0.0], [1.0], [2.0]]),
            np.array([0.0]),
            initial_cells=[(0, 1), (1, 2)],
        )


def test_reassign_then_merge_stops_when_full_revelation_is_ic():
    result = reassign_then_merge_ic_repair(
        np.array([[0.0], [2.0], [5.0]]),
        np.array([0.2]),
    )

    assert result.partition.cells == [(0,), (1,), (2,)]
    assert result.phase1_moves == 0
    assert result.phase1_converged
    assert not result.fallback_used


def test_reassign_then_merge_moves_most_tempted_type():
    result = reassign_then_merge_ic_repair(
        np.array([[0.0], [1.0]]),
        np.array([1.0]),
    )

    assert result.partition.cells == [(0, 1)]
    assert result.phase1_moves == 1
    assert result.phase1_converged
    assert not result.fallback_used
    assert result.partition.max_gain == pytest.approx(0.0)


def test_reassign_then_merge_uses_fallback_after_budget():
    result = reassign_then_merge_ic_repair(
        np.array([[0.0], [1.0], [10.0], [11.0]]),
        np.array([1.0]),
        move_budget=0,
    )

    assert result.fallback_used
    assert result.phase1_moves == 0
    assert result.partition.max_gain == pytest.approx(0.0)
    assert result.partition.n_merges == 2


def test_reassign_then_merge_certifies_random_instances():
    rng = np.random.default_rng(31)
    for _ in range(10):
        result = reassign_then_merge_ic_repair(
            rng.normal(size=(10, 3)),
            rng.normal(size=3),
            move_budget=30,
        )
        assert result.partition.max_gain == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("support", "conflict", "probs", "epsilon"),
    [
        (np.empty((0, 1)), np.array([0.0]), None, 0.0),
        (np.array([[0.0]]), np.array([0.0, 1.0]), None, 0.0),
        (np.array([[0.0], [1.0]]), np.array([0.0]), np.array([1.0, 0.0]), 0.0),
        (np.array([[0.0]]), np.array([0.0]), None, -1.0),
    ],
)
def test_ic_repair_rejects_invalid_inputs(support, conflict, probs, epsilon):
    with pytest.raises(ValueError):
        batch_merge_ic_repair(support, conflict, probs, epsilon=epsilon)
