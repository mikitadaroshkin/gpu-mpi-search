"""Evaluate BM25 (and optionally the reranker) on the labelled query set."""

from __future__ import annotations

import argparse
import json
import pathlib

from .corpus import DEFAULT_CORPUS_DIR
from .engine import SearchEngine
from .metrics import evaluate

DEFAULT_QRELS = pathlib.Path(__file__).resolve().parent.parent / "data" / "qrels.json"


def load_qrels(path=DEFAULT_QRELS) -> list[dict]:
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return data["queries"]


def run(
    k: int = 5,
    rerank: bool = False,
    corpus_dir=DEFAULT_CORPUS_DIR,
    qrels_path=DEFAULT_QRELS,
) -> dict[str, float]:
    """Build the engine, rank every labelled query, and aggregate metrics."""
    engine = SearchEngine.from_corpus_dir(corpus_dir)
    queries = load_qrels(qrels_path)

    rankings: dict[str, list[str]] = {}
    qrels: dict[str, list[str]] = {}
    for q in queries:
        results = engine.search(q["query"], k=max(k, 10), rerank=rerank)
        rankings[q["qid"]] = [r.doc_id for r in results]
        qrels[q["qid"]] = q["relevant"]

    return evaluate(rankings, qrels, k=k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on labelled queries.")
    parser.add_argument("-k", type=int, default=5, help="cutoff for hit@k / recall@k")
    parser.add_argument("--rerank", action="store_true", help="evaluate the reranked pipeline")
    args = parser.parse_args()

    metrics = run(k=args.k, rerank=args.rerank)
    stage = "BM25 + cross-encoder rerank" if args.rerank else "BM25"
    print(f"Retrieval metrics over {int(metrics['num_queries'])} labelled queries ({stage}):")
    print(f"  hit@{args.k}     {metrics[f'hit@{args.k}']:.3f}")
    print(f"  recall@{args.k}  {metrics[f'recall@{args.k}']:.3f}")
    print(f"  MRR        {metrics['mrr']:.3f}")


if __name__ == "__main__":
    main()
