"""Framework-agnostic BM25 scoring core used by both parallel backends.

The point of the parallel modules is to show a clean *data-parallel
decomposition*: the document collection is sharded across workers, each worker
scores its shard against every query using a shared (broadcast) IDF table, and
the per-shard partial top-k lists are merged at the root. That is exactly the
scatter -> local-score -> gather pattern of a distributed retrieval system.

The synthetic corpus is generated deterministically from a seed so that a
serial run and any P-way parallel run produce bit-identical rankings, which is
what the correctness check in `mp_score` asserts. Scoring is deliberately
implemented in plain Python (not vectorised) so the work is CPU-bound and the
speedup from real parallelism is visible rather than hidden behind NumPy's own
threading.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

K1 = 1.5
B = 0.75


@dataclass
class WorkloadConfig:
    num_docs: int = 40000
    vocab_size: int = 5000
    mean_doc_len: int = 60
    num_queries: int = 40
    query_len: int = 6
    seed: int = 1234

    def as_tuple(self) -> tuple:
        return (
            self.num_docs,
            self.vocab_size,
            self.mean_doc_len,
            self.num_queries,
            self.query_len,
            self.seed,
        )


def _zipf_weights(vocab_size: int) -> np.ndarray:
    """A Zipf-like token distribution so document frequencies are realistically skewed."""
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    weights = 1.0 / ranks
    return weights / weights.sum()


def make_corpus(cfg: WorkloadConfig) -> list[np.ndarray]:
    """Deterministically generate ``num_docs`` documents as token-id arrays."""
    rng = np.random.default_rng(cfg.seed)
    weights = _zipf_weights(cfg.vocab_size)
    lengths = np.clip(rng.poisson(cfg.mean_doc_len, size=cfg.num_docs), 5, None)
    total = int(lengths.sum())
    flat = rng.choice(cfg.vocab_size, size=total, p=weights)
    docs, start = [], 0
    for length in lengths:
        docs.append(flat[start : start + length])
        start += length
    return docs


def make_queries(cfg: WorkloadConfig) -> list[list[int]]:
    """Deterministically generate the query set (biased to frequent-ish terms)."""
    rng = np.random.default_rng(cfg.seed + 1)
    weights = _zipf_weights(cfg.vocab_size)
    return [
        [int(t) for t in rng.choice(cfg.vocab_size, size=cfg.query_len, p=weights)]
        for _ in range(cfg.num_queries)
    ]


@dataclass
class Index:
    """A BM25 index: per-document term frequencies plus a global IDF table."""

    tf: list[dict[int, int]]
    doc_len: list[int]
    idf: dict[int, float]
    avgdl: float

    @property
    def num_docs(self) -> int:
        return len(self.tf)


def build_index(docs: list[np.ndarray]) -> Index:
    """Build per-doc term frequencies and the global IDF table (the broadcast state)."""
    tf: list[dict[int, int]] = []
    doc_len: list[int] = []
    df: Counter = Counter()
    for doc in docs:
        counts = Counter(int(t) for t in doc)
        tf.append(dict(counts))
        doc_len.append(int(doc.shape[0]))
        for term in counts:
            df[term] += 1
    n = len(docs)
    avgdl = sum(doc_len) / n if n else 0.0
    idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    return Index(tf=tf, doc_len=doc_len, idf=idf, avgdl=avgdl)


def score_doc(index: Index, query: list[int], doc_pos: int) -> float:
    """Okapi BM25 score of one document against one query."""
    tf = index.tf[doc_pos]
    denom_norm = K1 * (1.0 - B + B * index.doc_len[doc_pos] / index.avgdl)
    score = 0.0
    for term in query:
        f = tf.get(term)
        if not f:
            continue
        idf = index.idf.get(term, 0.0)
        score += idf * (f * (K1 + 1.0)) / (f + denom_norm)
    return score


def score_shard(
    index: Index,
    queries: list[list[int]],
    lo: int,
    hi: int,
    top_k: int,
) -> list[list[tuple[float, int]]]:
    """Score documents ``[lo, hi)`` for every query; return per-query local top-k.

    Each entry is a list of ``(score, global_doc_id)`` for one query. This is the
    partial result a single rank/worker produces from its shard.

    The heap key is ``(score, -doc_id)`` so the retained top-k is exactly the k
    best documents under the total order "score descending, doc_id ascending" --
    independent of which shard a document lands in or the order it is scored.
    That total order is what makes a sharded run produce bit-identical rankings
    to the serial reference (see ``merge_topk``), even when scores tie at the
    top-k boundary.
    """
    results: list[list[tuple[float, int]]] = []
    for query in queries:
        heap: list[tuple[float, int]] = []  # min-heap of (score, -doc_id)
        for doc_pos in range(lo, hi):
            key = (score_doc(index, query, doc_pos), -doc_pos)
            if len(heap) < top_k:
                heapq.heappush(heap, key)
            elif key > heap[0]:  # more relevant than the current worst kept
                heapq.heapreplace(heap, key)
        results.append([(score, -neg_id) for score, neg_id in heap])
    return results


def merge_topk(
    partials: list[list[list[tuple[float, int]]]],
    top_k: int,
) -> list[list[tuple[float, int]]]:
    """Merge per-shard partial top-k lists into a global top-k per query.

    ``partials`` is indexed ``[shard][query] -> list of (score, doc_id)``.
    """
    num_queries = len(partials[0])
    merged: list[list[tuple[float, int]]] = []
    for q in range(num_queries):
        combined: list[tuple[float, int]] = []
        for shard in partials:
            combined.extend(shard[q])
        # Sort by score desc, break ties by doc id for determinism.
        combined.sort(key=lambda pair: (-pair[0], pair[1]))
        merged.append(combined[:top_k])
    return merged


def even_shards(num_docs: int, num_shards: int) -> list[tuple[int, int]]:
    """Split ``[0, num_docs)`` into ``num_shards`` contiguous, near-equal ranges."""
    base, extra = divmod(num_docs, num_shards)
    shards, start = [], 0
    for i in range(num_shards):
        length = base + (1 if i < extra else 0)
        shards.append((start, start + length))
        start += length
    return shards


def serial_topk(
    index: Index, queries: list[list[int]], top_k: int
) -> list[list[tuple[float, int]]]:
    """Single-process reference: score the whole corpus for every query."""
    return score_shard(index, queries, 0, index.num_docs, top_k)
