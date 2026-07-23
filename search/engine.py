"""The end-to-end search engine: BM25 retrieval with optional neural reranking."""

from __future__ import annotations

from dataclasses import dataclass

from .bm25 import BM25Index
from .corpus import Document, load_corpus


@dataclass
class SearchResult:
    """A single ranked result."""

    doc_id: str
    title: str
    score: float
    snippet: str

    def __str__(self) -> str:
        return f"{self.score:6.3f}  {self.doc_id:<22}  {self.title}"


def _snippet(document: Document, width: int = 140) -> str:
    body = " ".join(document.body.split())
    return body[:width] + ("..." if len(body) > width else "")


class SearchEngine:
    """BM25-first search with an optional cross-encoder second stage.

    The retrieve-then-rerank pattern: BM25 selects a small candidate pool
    cheaply from the whole corpus, and (optionally) a cross-encoder reorders
    just those candidates for precision at the top.
    """

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self._by_id = {doc.doc_id: doc for doc in documents}
        self.index = BM25Index.build(
            doc_ids=[doc.doc_id for doc in documents],
            documents=[doc.text for doc in documents],
            k1=k1,
            b=b,
        )
        self._reranker = None  # created lazily on first reranked query

    @classmethod
    def from_corpus_dir(cls, corpus_dir=None, **kwargs) -> "SearchEngine":
        documents = load_corpus(corpus_dir) if corpus_dir else load_corpus()
        return cls(documents, **kwargs)

    def _get_reranker(self, model_name: str | None):
        from .rerank import CrossEncoderReranker, DEFAULT_MODEL

        name = model_name or DEFAULT_MODEL
        if self._reranker is None or self._reranker.model_name != name:
            self._reranker = CrossEncoderReranker(model_name=name)
        return self._reranker

    def search(
        self,
        query: str,
        k: int = 5,
        rerank: bool = False,
        rerank_candidates: int = 20,
        rerank_model: str | None = None,
    ) -> list[SearchResult]:
        """Return the top-``k`` results for ``query``.

        When ``rerank`` is true, BM25 first selects ``rerank_candidates``
        documents and a cross-encoder reorders them; the top ``k`` are returned.
        """
        if rerank:
            pool = self.index.search(query, k=rerank_candidates)
            candidates = [
                (doc_id, self._by_id[doc_id].text) for doc_id, _ in pool
            ]
            ranked = self._get_reranker(rerank_model).rerank(query, candidates)
        else:
            ranked = self.index.search(query, k=k)

        results = []
        for doc_id, score in ranked[:k]:
            doc = self._by_id[doc_id]
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=doc.title,
                    score=score,
                    snippet=_snippet(doc),
                )
            )
        return results
