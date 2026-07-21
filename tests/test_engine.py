"""Tests for the end-to-end search engine over the real toy corpus."""

import pytest

from search.engine import SearchEngine


@pytest.fixture(scope="module")
def engine() -> SearchEngine:
    return SearchEngine.from_corpus_dir()


def test_corpus_loaded(engine):
    assert len(engine.documents) >= 20


def test_search_returns_k_results(engine):
    results = engine.search("shared memory tiling on the gpu", k=5)
    assert len(results) == 5
    # Scores are non-increasing.
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "query,expected_top",
    [
        ("staging tiles in shared memory on the gpu", "cuda_shared_memory"),
        ("rank web pages by the importance of incoming links", "pagerank"),
        ("collective communication between distributed processes", "mpi_collectives"),
        ("measure the angle between two vectors", "cosine_similarity"),
    ],
)
def test_expected_document_ranks_first(engine, query, expected_top):
    results = engine.search(query, k=3)
    assert results[0].doc_id == expected_top


def test_results_have_titles_and_snippets(engine):
    results = engine.search("bm25 ranking", k=1)
    r = results[0]
    assert r.title
    assert r.snippet
