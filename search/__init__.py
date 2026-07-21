"""A compact BM25 search engine with an optional cross-encoder reranker.

The package is intentionally dependency-light: the retrieval core (`bm25`,
`corpus`, `metrics`, `engine`) runs on the standard library alone. The neural
reranker (`rerank`) is imported lazily and only requires torch + transformers
when it is actually used.
"""

from .bm25 import BM25Index, tokenize
from .corpus import Document, load_corpus
from .engine import SearchEngine, SearchResult

__all__ = [
    "BM25Index",
    "tokenize",
    "Document",
    "load_corpus",
    "SearchEngine",
    "SearchResult",
]
