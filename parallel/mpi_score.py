"""Data-parallel BM25 scoring with mpi4py (distributed-memory ranks).

This is the MPI equivalent of ``mp_score``. It is the same scatter -> local
score -> gather decomposition, expressed with real MPI collectives so it scales
across nodes, not just cores:

  * every rank deterministically rebuilds the corpus + index (a stand-in for a
    broadcast of the shared IDF table -- ``comm.bcast`` would do the same);
  * rank 0 computes the shard boundaries and ``comm.scatter``s one ``(lo, hi)``
    range to each rank;
  * each rank scores its own shard and produces per-query partial top-k lists;
  * ``comm.gather`` collects the partials at rank 0, which merges them into the
    global top-k.

Run it (requires an MPI runtime + mpi4py):

    mpirun -n 4 python -m parallel.mpi_score --docs 40000 --queries 40

If mpi4py or an MPI runtime is not installed, use ``parallel.mp_score`` (or
``parallel.run_parallel``) for the multiprocessing equivalent instead.
"""

from __future__ import annotations

import argparse

from .workload import (
    WorkloadConfig,
    build_index,
    even_shards,
    make_corpus,
    make_queries,
    merge_topk,
    score_shard,
)


def main() -> None:
    from mpi4py import MPI  # imported here so the module imports without MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    parser = argparse.ArgumentParser(description="MPI BM25 scoring.")
    parser.add_argument("--docs", type=int, default=40000)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--vocab", type=int, default=5000)
    parser.add_argument("--doc-len", type=int, default=60)
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    cfg = WorkloadConfig(
        num_docs=args.docs,
        vocab_size=args.vocab,
        mean_doc_len=args.doc_len,
        num_queries=args.queries,
    )

    # Shared state: every rank rebuilds the identical index (== a broadcast).
    index = build_index(make_corpus(cfg))
    queries = make_queries(cfg)

    # Rank 0 partitions the corpus and scatters one shard range to each rank.
    shards = even_shards(cfg.num_docs, size) if rank == 0 else None
    lo, hi = comm.scatter(shards, root=0)

    comm.Barrier()
    start = MPI.Wtime()
    local = score_shard(index, queries, lo, hi, args.topk)
    partials = comm.gather(local, root=0)
    elapsed = MPI.Wtime() - start

    if rank == 0:
        merged = merge_topk(partials, args.topk)
        print(
            f"MPI ranks={size} | {cfg.num_docs} docs x {cfg.num_queries} queries "
            f"| scored in {elapsed:.2f}s | docs/rank≈{(hi - lo)}"
        )
        top = merged[0][:3]
        preview = ", ".join(f"doc {d} ({s:.2f})" for s, d in top)
        print(f"query 0 top-3: {preview}")


if __name__ == "__main__":
    main()
