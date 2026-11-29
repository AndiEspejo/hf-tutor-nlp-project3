import pytest

from hf_tutor.evals.metrics import (
    QueryOutcome,
    first_relevant_rank,
    hit_at_k,
    precision_at_k,
    reciprocal_rank_at_k,
    summarize,
    summarize_by_course,
)

# Flags de relevancia ordenados por rank de los chunks recuperados, una lista por consulta.
RANK_2 = [False, True, False, False, False]
RANK_1 = [True, False, False, False, False]
NO_HIT = [False] * 5
TIED_3_AND_4 = [False, False, True, True, False]  # two relevant chunks with the same score

OUTCOMES = [
    QueryOutcome("a", "x", RANK_2),
    QueryOutcome("b", "x", RANK_1),
    QueryOutcome("c", "y", NO_HIT),
    QueryOutcome("d", "y", TIED_3_AND_4),
]


def test_first_relevant_rank_is_one_based_and_none_without_a_hit() -> None:
    assert first_relevant_rank(RANK_2) == 2
    assert first_relevant_rank(TIED_3_AND_4) == 3
    assert first_relevant_rank(NO_HIT) is None
    assert first_relevant_rank([]) is None


def test_hit_at_k_only_counts_relevant_chunks_inside_the_cutoff() -> None:
    assert hit_at_k(RANK_2, 1) is False
    assert hit_at_k(RANK_2, 2) is True
    assert hit_at_k(NO_HIT, 5) is False


def test_reciprocal_rank_at_k_is_zero_beyond_the_cutoff_and_uses_the_first_hit_only() -> None:
    assert reciprocal_rank_at_k(RANK_1, 1) == 1.0
    assert reciprocal_rank_at_k(RANK_2, 5) == 0.5
    assert reciprocal_rank_at_k(TIED_3_AND_4, 5) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(TIED_3_AND_4, 2) == 0.0
    assert reciprocal_rank_at_k(NO_HIT, 5) == 0.0


def test_precision_at_k_is_the_share_of_relevant_chunks_in_the_top_k() -> None:
    assert precision_at_k(TIED_3_AND_4, 5) == pytest.approx(0.4)
    assert precision_at_k(TIED_3_AND_4, 3) == pytest.approx(1 / 3)
    assert precision_at_k(NO_HIT, 3) == 0.0


def test_precision_at_k_divides_by_the_chunks_actually_retrieved() -> None:
    assert precision_at_k([True], 3) == 1.0
    assert precision_at_k([], 3) == 0.0


def test_summarize_averages_every_metric_and_counts_zero_hit_queries() -> None:
    summary = summarize(OUTCOMES, [1, 3, 5])

    assert summary["queries"] == 4
    at_1, at_3, at_5 = (summary["at_k"][k] for k in (1, 3, 5))
    assert at_1 == {"hit": 0.25, "mrr": 0.25, "precision": 0.25, "zero_hit_queries": 3}
    assert at_3["hit"] == 0.75
    assert at_3["mrr"] == pytest.approx(11 / 24)
    assert at_3["precision"] == pytest.approx(0.25)
    assert at_3["zero_hit_queries"] == 1
    assert at_5["hit"] == 0.75
    assert at_5["mrr"] == pytest.approx(11 / 24)
    assert at_5["precision"] == pytest.approx(0.2)
    assert at_5["zero_hit_queries"] == 1


def test_summarize_by_course_splits_the_outcomes() -> None:
    by_course = summarize_by_course(OUTCOMES, [1, 3])

    assert set(by_course) == {"x", "y"}
    assert by_course["x"]["queries"] == 2
    assert by_course["x"]["at_k"][1]["hit"] == 0.5
    assert by_course["x"]["at_k"][3]["hit"] == 1.0
    assert by_course["x"]["at_k"][3]["mrr"] == pytest.approx(0.75)
    assert by_course["x"]["at_k"][3]["precision"] == pytest.approx(1 / 3)
    assert by_course["y"]["at_k"][1] == {"hit": 0.0, "mrr": 0.0, "precision": 0.0, "zero_hit_queries": 2}
    assert by_course["y"]["at_k"][3]["hit"] == 0.5
    assert by_course["y"]["at_k"][3]["mrr"] == pytest.approx(1 / 6)
    assert by_course["y"]["at_k"][3]["zero_hit_queries"] == 1


def test_summarize_of_no_queries_is_all_zero() -> None:
    assert summarize([], [3]) == {
        "queries": 0,
        "at_k": {3: {"hit": 0.0, "mrr": 0.0, "precision": 0.0, "zero_hit_queries": 0}},
    }
