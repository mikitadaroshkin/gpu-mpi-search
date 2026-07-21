"""Tests for the offline retrieval metrics."""

import pytest

from search.metrics import (
    evaluate,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_hit_at_k():
    ranking = ["a", "b", "c", "d"]
    assert hit_at_k(ranking, {"c"}, k=3) == 1.0
    assert hit_at_k(ranking, {"c"}, k=2) == 0.0
    assert hit_at_k(ranking, {"z"}, k=4) == 0.0


def test_recall_at_k():
    ranking = ["a", "b", "c", "d"]
    assert recall_at_k(ranking, {"a", "c"}, k=3) == pytest.approx(1.0)
    assert recall_at_k(ranking, {"a", "z"}, k=3) == pytest.approx(0.5)
    assert recall_at_k(ranking, set(), k=3) == 0.0


def test_reciprocal_rank():
    ranking = ["a", "b", "c"]
    assert reciprocal_rank(ranking, {"a"}) == pytest.approx(1.0)
    assert reciprocal_rank(ranking, {"b"}) == pytest.approx(0.5)
    assert reciprocal_rank(ranking, {"c"}) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(ranking, {"z"}) == 0.0


def test_evaluate_aggregates():
    rankings = {
        "q1": ["a", "b", "c"],  # relevant a -> rr 1.0, hit 1
        "q2": ["x", "y", "z"],  # relevant y -> rr 0.5, hit 1
    }
    qrels = {"q1": ["a"], "q2": ["y"]}
    m = evaluate(rankings, qrels, k=3)
    assert m["hit@3"] == pytest.approx(1.0)
    assert m["mrr"] == pytest.approx(0.75)
    assert m["num_queries"] == 2.0


def test_evaluate_rejects_empty():
    with pytest.raises(ValueError):
        evaluate({}, {}, k=3)
