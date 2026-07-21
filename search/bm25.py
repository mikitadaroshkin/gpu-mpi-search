"""Okapi BM25, implemented from scratch on the standard library.

The scoring function follows the standard Okapi BM25 formulation. For a query
``Q`` and document ``D`` with length ``|D|`` and collection average length
``avgdl``:

    score(D, Q) = sum_{t in Q} IDF(t) * ( f(t, D) * (k1 + 1) )
                                        / ( f(t, D) + k1 * (1 - b + b * |D| / avgdl) )

where ``f(t, D)`` is the term frequency of ``t`` in ``D`` and the inverse
document frequency uses the standard "plus one" smoothing that keeps IDF
non-negative:

    IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )

``k1`` tunes how quickly term frequency saturates; ``b`` tunes the strength of
the document-length normalisation. The defaults (k1=1.5, b=0.75) are the values
that work well across most TREC collections.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric tokens.

    Deliberately simple: no stemming or stopword removal, so the ranking is
    transparent and reproducible. Stemming would help recall but is orthogonal
    to demonstrating the scoring function.
    """
    return _TOKEN_RE.findall(text.lower())


@dataclass
class BM25Index:
    """An in-memory BM25 index over a fixed collection of documents."""

    k1: float = 1.5
    b: float = 0.75

    doc_ids: list[str] = field(default_factory=list)
    _tf: list[Counter] = field(default_factory=list)  # per-doc term -> frequency
    _doc_len: list[int] = field(default_factory=list)
    _df: Counter = field(default_factory=Counter)  # term -> document frequency
    _idf: dict[str, float] = field(default_factory=dict)
    _avgdl: float = 0.0

    @property
    def num_docs(self) -> int:
        return len(self.doc_ids)

    @classmethod
    def build(
        cls,
        doc_ids: list[str],
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Index":
        """Tokenize the corpus and precompute document frequencies and IDF."""
        if len(doc_ids) != len(documents):
            raise ValueError("doc_ids and documents must have the same length")

        index = cls(k1=k1, b=b)
        index.doc_ids = list(doc_ids)

        total_len = 0
        for text in documents:
            tokens = tokenize(text)
            tf = Counter(tokens)
            index._tf.append(tf)
            index._doc_len.append(len(tokens))
            total_len += len(tokens)
            for term in tf:  # each term counted once per document
                index._df[term] += 1

        n = len(documents)
        index._avgdl = total_len / n if n else 0.0
        for term, df in index._df.items():
            index._idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        return index

    def score(self, query_tokens: list[str], doc_pos: int) -> float:
        """BM25 score of one document (by position) against tokenized query."""
        tf = self._tf[doc_pos]
        dl = self._doc_len[doc_pos]
        denom_norm = self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
        score = 0.0
        for term in query_tokens:
            f = tf.get(term)
            if not f:
                continue
            idf = self._idf.get(term, 0.0)
            score += idf * (f * (self.k1 + 1.0)) / (f + denom_norm)
        return score

    def scores(self, query: str) -> list[float]:
        """BM25 score of every document against the query, in corpus order."""
        query_tokens = tokenize(query)
        return [self.score(query_tokens, i) for i in range(self.num_docs)]

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Return the top-``k`` ``(doc_id, score)`` pairs, highest score first.

        Ties are broken by corpus order so results are fully deterministic.
        """
        query_tokens = tokenize(query)
        scored = [
            (i, self.doc_ids[i], self.score(query_tokens, i))
            for i in range(self.num_docs)
        ]
        # Sort by score descending, breaking ties by corpus position so that
        # results are fully deterministic.
        scored.sort(key=lambda row: (-row[2], row[0]))
        return [(doc_id, score) for _, doc_id, score in scored[:k]]
