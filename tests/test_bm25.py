"""Unit tests for the from-scratch BM25 index."""

import math

import pytest

from search.bm25 import BM25Index, tokenize

DOCS = {
    "cats": "the cat sat on the mat the cat purred",
    "dogs": "the dog ran in the park the dog barked",
    "mixed": "the cat and the dog are friends",
    "unrelated": "quantum chromodynamics describes the strong force",
}


@pytest.fixture
def index() -> BM25Index:
    return BM25Index.build(list(DOCS.keys()), list(DOCS.values()))


def test_tokenize_lowercases_and_splits():
    assert tokenize("The CAT, sat! on-the MAT.") == [
        "the", "cat", "sat", "on", "the", "mat",
    ]


def test_search_ranks_most_relevant_first(index):
    ranking = index.search("cat", k=4)
    assert ranking[0][0] == "cats"  # 'cat' twice -> highest tf
    returned = {doc_id for doc_id, _ in ranking}
    assert "unrelated" not in returned or dict(ranking)["unrelated"] == 0.0


def test_rare_term_outranks_common_term(index):
    # 'quantum' appears in one document; 'the' appears in all -> near-zero IDF.
    quantum = index.search("quantum", k=1)
    assert quantum[0][0] == "unrelated"
    assert quantum[0][1] > 0.0


def test_common_term_has_low_idf(index):
    # 'the' is in every document, so its IDF is ~0 and scores are tiny.
    the_scores = [s for _, s in index.search("the", k=4)]
    assert max(the_scores) < 0.5


def test_scores_are_deterministic(index):
    assert index.search("cat dog", k=4) == index.search("cat dog", k=4)


def test_length_normalisation_penalises_long_docs():
    # Two docs, same count of the query term, different lengths. BM25's length
    # normalisation should rank the shorter (denser) document higher.
    idx = BM25Index.build(
        ["short", "long"],
        ["alpha beta", "alpha " + "filler " * 40],
    )
    ranking = dict(idx.search("alpha", k=2))
    assert ranking["short"] > ranking["long"]


def test_idf_formula_matches_reference(index):
    # IDF(t) = ln(1 + (N - df + 0.5)/(df + 0.5)); 'quantum' is in 1 of 4 docs.
    n, df = 4, 1
    expected = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
    assert index._idf["quantum"] == pytest.approx(expected)


def test_empty_query_scores_zero(index):
    assert all(score == 0.0 for _, score in index.search("", k=4))


def test_build_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        BM25Index.build(["a", "b"], ["only one doc"])
