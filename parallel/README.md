# Data-parallel BM25 scoring

The same computation, two backends:

- **`mp_score.py`** — `multiprocessing` (standard library, always runnable).
- **`mpi_score.py`** — mpi4py, for distributed-memory ranks across nodes.
- **`workload.py`** — the shared, framework-agnostic scoring core.
- **`run_parallel.py`** — runs MPI if a runtime is present, otherwise the
  multiprocessing benchmark.

## The decomposition

Scoring a query set against a large collection is embarrassingly parallel over
documents. The pattern is the classic scatter / local-score / gather:

1. **Broadcast** the shared state — the global IDF table and average document
   length. (Every rank rebuilds the identical deterministic index, which stands in
   for an `MPI_Bcast` of the IDF table.)
2. **Scatter** contiguous document shards across ranks/workers.
3. Each rank **scores its own shard** against every query and keeps a per-query
   partial top-k.
4. **Gather** the partials at the root and **merge** them into the global top-k.

The heap that keeps each shard's top-k is ordered by `(score, -doc_id)`, so the
retained set is the k best documents under a single total order
("score descending, doc_id ascending") regardless of how the corpus is sharded.
That is what makes a P-way parallel run produce **bit-identical rankings to the
serial reference** — the `correct` column in the benchmark asserts it on every run,
and `tests/test_parallel.py` checks it for shard counts 1, 2, 3, 5, 8.

## Running it

Multiprocessing (no extra dependencies):

```bash
python -m parallel.run_parallel
# or with explicit knobs:
python -m parallel.mp_score --docs 50000 --queries 40 --workers 1,2,4,8 --repeat 6
```

MPI (needs a system MPI runtime + `pip install -r requirements-mpi.txt`):

```bash
mpirun -n 4 python -m parallel.mpi_score --docs 50000 --queries 40
```

## A note on the speedup numbers

The benchmark reports **best-of-N** wall time per configuration, which suppresses
noise from other load on a shared developer machine. Speedup is sub-linear and
saturates well below the core count, for reasons worth naming rather than hiding:

- **Amdahl's law.** The serial merge of partial top-k lists and the pool
  dispatch/return are not parallelised; they cap the achievable speedup.
- **Heterogeneous cores.** The reference machine is a hybrid CPU (Intel i9-12900H:
  6 performance + 8 efficiency cores). Static, equal-sized shards are load-balanced
  for *identical* cores, so the map waits on the slowest shard — the one that landed
  on an efficiency core. Dynamic load balancing (smaller shards, work-stealing) would
  recover some of this; it is deliberately left out to keep the decomposition simple.
- **Python-level scoring.** Scoring is plain Python (not vectorised) so the work is
  genuinely CPU-bound and processes — not threads — are needed to sidestep the GIL,
  which is the point of the demo.

The measured table is in the top-level [README](../README.md#results).
