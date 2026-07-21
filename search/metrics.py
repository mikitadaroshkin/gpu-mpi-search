"""Offline retrieval metrics computed against labelled queries.

Every metric takes a ranking (an ordered list of ``doc_id`` strings, best
first) and the set of relevant ``doc_id`` strings for that query. All are pure
functions with no model calls, so they are fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def hit_at_k(ranking: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant document appears in the top-``k``, else 0.0."""
    relevant = set(relevant)
    return 1.0 if any(doc_id in relevant for doc_id in ranking[:k]) else 0.0


def recall_at_k(ranking: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant documents that appear in the top-``k``."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    found = sum(1 for doc_id in ranking[:k] if doc_id in relevant)
    return found / len(relevant)


def reciprocal_rank(ranking: Sequence[str], relevant: Iterable[str]) -> float:
    """Reciprocal of the rank (1-based) of the first relevant document."""
    relevant = set(relevant)
    for i, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def evaluate(
    rankings: dict[str, Sequence[str]],
    qrels: dict[str, Iterable[str]],
    k: int = 5,
) -> dict[str, float]:
    """Aggregate hit@k, recall@k and MRR over a set of queries.

    ``rankings`` maps a query id to its ranked ``doc_id`` list; ``qrels`` maps
    the same query ids to their relevant ``doc_id`` sets.
    """
    if not qrels:
        raise ValueError("qrels is empty")

    hits, recalls, rrs = [], [], []
    for qid, relevant in qrels.items():
        ranking = rankings[qid]
        hits.append(hit_at_k(ranking, relevant, k))
        recalls.append(recall_at_k(ranking, relevant, k))
        rrs.append(reciprocal_rank(ranking, relevant))

    n = len(qrels)
    return {
        f"hit@{k}": sum(hits) / n,
        f"recall@{k}": sum(recalls) / n,
        "mrr": sum(rrs) / n,
        "num_queries": float(n),
    }
