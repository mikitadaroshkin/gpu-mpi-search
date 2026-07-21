"""Command-line search over the toy corpus.

Examples
--------
    python -m search.cli "shared memory tiling on the gpu"
    python -m search.cli "rerank results with a neural model" --rerank -k 5
"""

from __future__ import annotations

import argparse

from .engine import SearchEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="BM25 search over the toy corpus.")
    parser.add_argument("query", help="the search query")
    parser.add_argument("-k", type=int, default=5, help="number of results to show")
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="rerank the BM25 candidates with a cross-encoder (needs torch + transformers)",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=20,
        help="BM25 candidate pool size passed to the reranker",
    )
    args = parser.parse_args()

    engine = SearchEngine.from_corpus_dir()
    results = engine.search(
        args.query,
        k=args.k,
        rerank=args.rerank,
        rerank_candidates=args.candidates,
    )

    stage = "BM25 + cross-encoder" if args.rerank else "BM25"
    print(f'Query: "{args.query}"   ({stage}, top {args.k})')
    print(f"{'score':>7}  {'doc_id':<22}  title")
    print("-" * 78)
    for r in results:
        print(f"{r.score:7.3f}  {r.doc_id:<22}  {r.title}")


if __name__ == "__main__":
    main()
