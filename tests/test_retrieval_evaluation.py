import pytest
from App.retrieval_evaluation import recall_at_k, precision_at_k
from App.retrieval_evaluation import recall_at_k


def test_recall_at_k_returns_100_percent():
    exact = [1, 2, 3]
    retrieved = [1, 2, 3]

    assert recall_at_k(exact, retrieved, 3) == 1.0


def test_recall_at_k_returns_partial_recall():
    exact = [1, 2, 3]
    retrieved = [1, 3, 4]

    assert recall_at_k(exact, retrieved, 3) == pytest.approx(2 / 3)


def test_recall_at_k_returns_zero():
    exact = [1, 2, 3]
    retrieved = [4, 5, 6]

    assert recall_at_k(exact, retrieved, 3) == 0.0


def test_recall_at_k_uses_only_top_k():
    exact = [1, 2, 3, 4]
    retrieved = [1, 2, 4, 3]

    assert recall_at_k(exact, retrieved, 2) == 1.0


def test_recall_at_k_handles_fewer_results_than_k():
    exact = [1, 2]
    retrieved = [1, 2]

    assert recall_at_k(exact, retrieved, 5) == 1.0

@pytest.mark.parametrize("k", [0, -1, -5])
def test_recall_at_k_rejects_non_positive_k(k):
    with pytest.raises(ValueError):
        recall_at_k([1, 2], [1, 2], k)


@pytest.mark.parametrize("k", [1.5, "3", None, True, False])
def test_recall_at_k_rejects_invalid_k_types(k):
    with pytest.raises(TypeError):
        recall_at_k([1, 2], [1, 2], k)


def test_recall_at_k_rejects_non_list_exact_results():
    with pytest.raises(TypeError):
        recall_at_k((1, 2), [1, 2], 2)


def test_recall_at_k_rejects_non_list_retrieved_results():
    with pytest.raises(TypeError):
        recall_at_k([1, 2], (1, 2), 2)


def test_recall_at_k_rejects_empty_exact_results():
    with pytest.raises(ValueError):
        recall_at_k([], [1, 2], 2)


def test_recall_at_k_handles_empty_retrieved_results():
    assert recall_at_k([1, 2], [], 2) == 0.0


def test_recall_at_k_rejects_duplicate_exact_results():
    with pytest.raises(ValueError):
        recall_at_k([1, 1, 2], [1, 2], 3)


def test_recall_at_k_rejects_duplicate_retrieved_results():
    with pytest.raises(ValueError):
        recall_at_k([1, 2], [1, 1], 2)

def test_precision_at_k_identical_results():
    assert precision_at_k([1, 2, 3], [1, 2, 3], 3) == 1.0


def test_precision_at_k_partial_overlap():
    assert precision_at_k([1, 2, 3], [1, 4, 5], 3) == pytest.approx(1 / 3)


def test_precision_at_k_no_overlap():
    assert precision_at_k([1, 2, 3], [4, 5, 6], 3) == 0.0


def test_precision_at_k_only_considers_top_k():
    assert precision_at_k([1, 2, 3], [4, 5, 1, 2], 2) == 0.0


def test_precision_at_k_fewer_retrieved_results():
    assert precision_at_k([1, 2, 3], [1, 2], 3) == pytest.approx(2 / 3)


def test_precision_at_k_empty_retrieved_results():
    assert precision_at_k([1, 2, 3], [], 3) == 0.0

from App.retrieval_evaluation import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)
# Reciprocal Rank tests

def test_reciprocal_rank_first_position():
    assert reciprocal_rank([1, 2, 3], {1}) == 1.0


def test_reciprocal_rank_second_position():
    assert reciprocal_rank([1, 2, 3], {2}) == 0.5


def test_reciprocal_rank_fourth_position():
    assert reciprocal_rank([1, 2, 3, 4], {4}) == 0.25


def test_reciprocal_rank_no_relevant_result():
    assert reciprocal_rank([1, 2, 3], {4}) == 0.0


def test_reciprocal_rank_multiple_relevant_ids():
    assert reciprocal_rank([1, 2, 3], {2, 3}) == 0.5


def test_reciprocal_rank_rejects_invalid_inputs():
    with pytest.raises(TypeError):
        reciprocal_rank((1, 2), {1})

    with pytest.raises(TypeError):
        reciprocal_rank([1, 2], [1])

    with pytest.raises(ValueError):
        reciprocal_rank([1, 2], set())


def test_reciprocal_rank_rejects_duplicates():
    with pytest.raises(ValueError):
        reciprocal_rank([1, 1, 2], {1})


# Mean Reciprocal Rank tests

def test_mrr_all_first_positions():
    results = [[1, 2], [3, 4]]
    relevant = [{1}, {3}]

    assert mean_reciprocal_rank(results, relevant) == 1.0


def test_mrr_multiple_queries():
    results = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ]

    relevant = [
        {1},
        {5},
        {10}
    ]

    expected = (1 + 0.5 + 0) / 3

    assert mean_reciprocal_rank(results, relevant) == pytest.approx(expected)


def test_mrr_rejects_empty_queries():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([], [])


def test_mrr_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([[1, 2]], [{1}, {2}])


def test_mrr_rejects_invalid_input_types():
    with pytest.raises(TypeError):
        mean_reciprocal_rank(([1, 2],), [])

    with pytest.raises(TypeError):
        mean_reciprocal_rank([[1]], ({1},))