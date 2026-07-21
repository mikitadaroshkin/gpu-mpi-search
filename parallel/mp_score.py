"""Data-parallel BM25 scoring with the standard-library ``multiprocessing``.

This is the always-runnable parallel backend. It benchmarks serial scoring
against P-way parallel scoring of the same synthetic workload and reports the
speedup, then asserts that the parallel rankings are identical to the serial
ones (correctness of the shard-and-merge decomposition).

Each worker rebuilds the deterministic corpus + index once in an initializer,
so only tiny shard ranges cross the process boundary per task -- the analogue of
each MPI rank holding its own shard rather than shipping documents around.

    python -m parallel.mp_score --docs 40000 --queries 40 --workers 1,2,4,8
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

from .workload import (
    Index,
    WorkloadConfig,
    build_index,
    even_shards,
    make_corpus,
    make_queries,
    merge_topk,
    score_shard,
    serial_topk,
)

# Per-worker globals, populated once by the pool initializer.
_INDEX: Index | None = None
_QUERIES: list[list[int]] | None = None


def _init_worker(cfg: WorkloadConfig) -> None:
    """Rebuild the (deterministic) corpus + index inside each worker process."""
    global _INDEX, _QUERIES
    _INDEX = build_index(make_corpus(cfg))
    _QUERIES = make_queries(cfg)


def _score_range(args: tuple[int, int, int]):
    lo, hi, top_k = args
    assert _INDEX is not None and _QUERIES is not None
    return score_shard(_INDEX, _QUERIES, lo, hi, top_k)


def _noop(_: int) -> int:
    """Warm-up task: forces a worker to finish its initializer before timing."""
    return 0


def run_parallel(cfg: WorkloadConfig, num_workers: int, top_k: int):
    """Score the workload across ``num_workers`` processes; return (rankings, seconds).

    Only the scoring phase is timed. Each worker builds its resident index in the
    pool initializer, and a warm-up map forces that to complete before the clock
    starts -- so the measurement is scoring throughput against an already-resident
    index, the same thing the serial baseline measures.
    """
    shards = even_shards(cfg.num_docs, num_workers)
    tasks = [(lo, hi, top_k) for (lo, hi) in shards]
    with Pool(
        processes=num_workers, initializer=_init_worker, initargs=(cfg,)
    ) as pool:
        pool.map(_noop, range(num_workers))  # ensure every worker is initialized
        start = time.perf_counter()
        partials = pool.map(_score_range, tasks)
        elapsed = time.perf_counter() - start
    return merge_topk(partials, top_k), elapsed, shards


def _rankings_ids(rankings):
    return [[doc_id for _, doc_id in row] for row in rankings]


def main() -> None:
    parser = argparse.ArgumentParser(description="Multiprocessing BM25 scoring benchmark.")
    parser.add_argument("--docs", type=int, default=40000)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--vocab", type=int, default=5000)
    parser.add_argument("--doc-len", type=int, default=60)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument(
        "--workers",
        type=str,
        default="1,2,4,8",
        help="comma-separated worker counts to benchmark",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="runs per configuration; the best (minimum) time is reported, "
        "which suppresses noise from other load on a shared machine",
    )
    args = parser.parse_args()

    cfg = WorkloadConfig(
        num_docs=args.docs,
        vocab_size=args.vocab,
        mean_doc_len=args.doc_len,
        num_queries=args.queries,
    )
    worker_counts = [int(w) for w in args.workers.split(",") if w]

    print(
        f"BM25 data-parallel scoring | {cfg.num_docs} docs x {cfg.num_queries} queries "
        f"| vocab {cfg.vocab_size} | top-{args.topk}"
    )

    # Serial reference (single process, in-process -- no pool overhead).
    index = build_index(make_corpus(cfg))
    queries = make_queries(cfg)
    serial_secs = float("inf")
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        serial = serial_topk(index, queries, args.topk)
        serial_secs = min(serial_secs, time.perf_counter() - t0)
    # Sort with the same rule used to merge parallel partials, so the two
    # rankings are directly comparable for the correctness check.
    serial_ids = _rankings_ids(merge_topk([serial], args.topk))
    print(f"\nbest of {args.repeat} runs per configuration (min time):")

    print(f"\n{'workers':>8}  {'seconds':>8}  {'speedup':>8}  {'docs/worker':>12}  correct")
    print("-" * 56)
    print(f"{'serial':>8}  {serial_secs:8.2f}  {1.0:8.2f}  {cfg.num_docs:>12}  {'ref':>7}")
    for w in worker_counts:
        best_secs = float("inf")
        rankings = None
        shards = None
        for _ in range(args.repeat):
            rankings, secs, shards = run_parallel(cfg, w, args.topk)
            best_secs = min(best_secs, secs)
        speedup = serial_secs / best_secs
        per_worker = shards[0][1] - shards[0][0]
        correct = _rankings_ids(rankings) == serial_ids
        print(
            f"{w:>8}  {best_secs:8.2f}  {speedup:8.2f}  {per_worker:>12}  "
            f"{'yes' if correct else 'NO':>7}"
        )
        if not correct:
            raise SystemExit("parallel rankings diverged from the serial reference")


if __name__ == "__main__":
    main()
