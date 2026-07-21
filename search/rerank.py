"""Optional neural reranking with a cross-encoder.

A cross-encoder reads a ``(query, document)`` pair jointly through a transformer
and emits a single relevance logit. It is far more accurate than a bag-of-words
model but too expensive to run over a whole collection, so it is used as a
second stage that reorders the top candidates from BM25.

torch and transformers are imported lazily so the retrieval core has no heavy
dependencies. If they are missing, constructing a :class:`CrossEncoderReranker`
raises a clear :class:`RerankerUnavailable` error rather than failing at import.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankerUnavailable(RuntimeError):
    """Raised when torch/transformers or the model cannot be loaded."""


@dataclass
class CrossEncoderReranker:
    """Reranks candidate documents for a query with a cross-encoder model."""

    model_name: str = DEFAULT_MODEL
    max_length: int = 384

    def __post_init__(self) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:  # torch / transformers not installed
            raise RerankerUnavailable(
                "cross-encoder reranking requires torch and transformers; "
                "install them with `pip install -r requirements-rerank.txt`"
            ) from exc

        try:
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            self._model.eval()
        except Exception as exc:  # model download / load failure
            raise RerankerUnavailable(
                f"could not load reranker model '{self.model_name}': {exc}"
            ) from exc

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        """Relevance logit for each ``(query, document)`` pair."""
        if not documents:
            return []
        features = self._tokenizer(
            [query] * len(documents),
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self._torch.no_grad():
            logits = self._model(**features).logits.squeeze(-1)
        return [float(x) for x in logits]

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str]],
    ) -> list[tuple[str, float]]:
        """Reorder ``(doc_id, text)`` candidates by cross-encoder relevance.

        Returns ``(doc_id, score)`` pairs sorted by score, highest first.
        """
        if not candidates:
            return []
        doc_ids = [doc_id for doc_id, _ in candidates]
        texts = [text for _, text in candidates]
        scores = self.score_pairs(query, texts)
        ranked = sorted(zip(doc_ids, scores), key=lambda pair: -pair[1])
        return ranked
