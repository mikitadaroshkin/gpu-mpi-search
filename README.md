# gpu-mpi-search

**A tiled CUDA kernel, an MPI-parallel scorer, and a BM25 + cross-encoder search
engine over a toy corpus** — the HPC and information-retrieval building blocks of a
search system, each implemented for real and small enough to read in one sitting.

[![ci](https://github.com/mikitadaroshkin/gpu-mpi-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mikitadaroshkin/gpu-mpi-search/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

> Topics: cuda, mpi, hpc, information-retrieval, bm25, search-engine

## What this is

A **reference implementation** from HPC / IR coursework, kept deliberately compact.
It is three coherent pieces that together sketch how a search system is built and
made to go fast:

- **`search/`** — a from-scratch **Okapi BM25** engine over a small hand-written
  corpus, with an optional **cross-encoder reranker**
  (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and real retrieval metrics
  (hit@k, recall@k, MRR) on labelled queries. **This is the runnable star** — no
  GPU, no MPI, no API key required.
- **`cuda/`** — two **shared-memory tiled CUDA kernels** (tiled matrix multiply and
  tiled cosine similarity).
- **`parallel/`** — the same BM25 scoring **data-parallelised** across processes,
  with an `mpi4py` implementation and an always-runnable `multiprocessing` twin.

Two honesty notes up front, because this repo is about systems that are easy to
overclaim:

- **CUDA compiles here; it does not run here.** The build machine has the CUDA
  toolkit (`nvcc` 11.5) but **no NVIDIA GPU**. So the kernels are *compiled* — and
  the compiler's own register/shared-memory report is shown as proof — but they are
  **not benchmarked**. There are **no GPU timings in this repo**, invented or
  otherwise. Running the kernels needs a CUDA GPU.
- **MPI is documented, multiprocessing is measured.** The build machine has no MPI
  runtime, so the reported parallel numbers come from the **`multiprocessing`**
  backend. The `mpi4py` code is real and runnable wherever an MPI runtime is
  installed; both backends share the exact same scoring core.

## Architecture

Retrieve-then-rerank search pipeline:

```mermaid
flowchart LR
    Q([query]) --> BM25["BM25 retrieval<br/>(whole corpus)"]
    BM25 --> C["top-N candidates"]
    C -->|optional| RR["cross-encoder rerank<br/>(MiniLM-L-6-v2)"]
    C -->|default| K1["top-k results"]
    RR --> K2["reordered top-k"]
```

The HPC pieces — a GPU kernel that tiles work into shared memory, and a
distributed scorer that shards the corpus across ranks:

```mermaid
flowchart TB
    subgraph GPU["cuda/ — shared-memory tiling (compiles; needs a GPU to run)"]
        A["A, B in global memory"] --> T["stage TILE×TILE blocks<br/>into __shared__ memory"]
        T --> S["__syncthreads → reuse tile<br/>across the block"]
        S --> O["C tile"]
    end
    subgraph MPI["parallel/ — data-parallel BM25 scoring"]
        BC["broadcast IDF table"] --> SC["scatter document shards"]
        SC --> W0["rank 0<br/>score shard"]
        SC --> W1["rank 1<br/>score shard"]
        SC --> Wn["rank n<br/>score shard"]
        W0 --> G["gather + merge<br/>global top-k"]
        W1 --> G
        Wn --> G
    end
```

## Results

All numbers below are from real runs on the corpus and code in this repo.

### Search: BM25 ranking

```
$ python -m search.cli "rank web pages by the importance of incoming links" -k 5
Query: "rank web pages by the importance of incoming links"   (BM25, top 5)
  score  doc_id                  title
------------------------------------------------------------------------------
 14.094  pagerank                PageRank link analysis
  3.723  mpi_collectives         MPI collective communication
  3.278  precision_recall        Precision, recall, and ranking metrics
  0.806  matrix_multiplication   Dense matrix multiplication
  0.718  mapreduce               MapReduce distributed computation
```

### Search: the cross-encoder fixes a BM25 mistake

For *"reorder retrieved results with a neural relevance model"*, BM25 is misled by
the term "ranking" and puts `precision_recall` first. The cross-encoder reads each
`(query, document)` pair jointly and promotes the actually-relevant `cross_encoder`
document to the top:

```
BM25 only                          BM25 + cross-encoder rerank
  5.943  precision_recall           3.730  cross_encoder      ← promoted to #1
  5.811  cross_encoder             -6.706  transformer_attention
  5.048  distributed_training      -7.965  precision_recall
  3.711  transformer_attention     -8.984  bm25
  2.733  bm25                      -9.788  distributed_training
```

### Retrieval metrics (14 labelled queries)

```
$ python -m search.evaluate -k 5              $ python -m search.evaluate -k 5 --rerank
  hit@5     1.000                                hit@5     1.000
  recall@5  1.000                                recall@5  1.000
  MRR       0.929                                MRR       1.000
```

BM25 already retrieves a relevant document in the top-5 for every query; the
reranker's contribution is **precision at rank 1** (MRR 0.929 → 1.000) — it moves
the right document to the very top on the queries where BM25 had it at rank 2.

### CUDA: `nvcc` compiles the tiled kernels

```
$ cd cuda && make verbose
nvcc -O3 -arch=sm_70 -Xptxas -v -c tiled_matmul.cu -o tiled_matmul.o
ptxas info : Compiling entry function '_Z11tiledMatMulPKfS0_Pfiii' for 'sm_70'
ptxas info : Used 32 registers, 8192 bytes smem, 388 bytes cmem[0]
nvcc -O3 -arch=sm_70 -Xptxas -v -c tiled_cosine.cu -o tiled_cosine.o
ptxas info : Compiling entry function '_Z11tiledCosinePKfS0_Pfiif' for 'sm_70'
ptxas info : Used 32 registers, 3072 bytes smem, 388 bytes cmem[0]
```

The shared-memory figures are exactly the tiles the source declares: `8192 =
2·32·32·4` bytes for the two matmul tiles, `3072 = 3·256·4` bytes for the three
cosine buffers. That is the compiler confirming the tiling is real — no GPU
required to see it. (Running the kernels does need one.)

### Parallel: data-parallel BM25 scoring (multiprocessing)

Scoring 60,000 synthetic documents against 60 queries, sharded across worker
processes. **Best-of-8 wall time**, pinned to the 6 physical performance cores
(`taskset -c 0,2,4,6,8,10`) to measure scaling without the reference laptop's
hybrid-core / hyperthread-sibling noise. Every parallel run reproduces the serial
ranking bit-for-bit (`correct` column).

```
$ taskset -c 0,2,4,6,8,10 python -m parallel.mp_score \
      --docs 60000 --queries 60 --workers 1,2,4,6 --repeat 8

 workers   seconds   speedup   docs/worker  correct
--------------------------------------------------------
  serial      4.25      1.00         60000      ref
       1      4.14      1.03         60000      yes
       2      2.36      1.80         30000      yes
       4      1.70      2.50         15000      yes
       6      1.84      2.31         10000      yes
```

Speedup peaks at **2.5× on 4 workers** and then flattens: it is sub-linear by
construction — the top-k merge is serial (Amdahl), and scoring is deliberately
plain-Python so the work is CPU-bound and *processes* (not threads) are what beat
the GIL. Beyond 4 workers the six performance cores saturate and the serial
fraction dominates. On the full hybrid CPU without pinning the curve is noisier;
see [`parallel/README.md`](parallel/README.md) for the why.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # or: virtualenv .venv
pip install -r requirements-dev.txt

# Search
python -m search.cli "staging tiles in shared memory on the gpu"
python -m search.evaluate -k 5                       # retrieval metrics

# Optional neural reranking (downloads a ~90 MB model on first use)
pip install -r requirements-rerank.txt
python -m search.cli "reorder retrieved results with a neural relevance model" --rerank

# Parallel scoring (multiprocessing; always runnable)
python -m parallel.run_parallel

# CUDA (needs the CUDA toolkit; compiles without a GPU)
bash scripts/build_cuda.sh

# Tests
pytest -q
```

With Docker (builds the CPU search engine):

```bash
docker build -t gpu-mpi-search .
docker run --rm gpu-mpi-search "rank web pages by incoming links"
```

## Design notes

**BM25.** `search/bm25.py` implements Okapi BM25 from scratch on the standard
library. For query `Q` and document `D`:

```
score(D, Q) = Σ_{t∈Q} IDF(t) · f(t,D)·(k1+1) / ( f(t,D) + k1·(1 − b + b·|D|/avgdl) )
IDF(t)      = ln( 1 + (N − df(t) + 0.5) / (df(t) + 0.5) )
```

`k1` (=1.5) sets how fast term frequency saturates; `b` (=0.75) sets how strongly
document length is normalised against the corpus average. The "+1" IDF smoothing
keeps weights non-negative. Ties break by corpus order, so rankings are fully
deterministic.

**Retrieve-then-rerank.** BM25 is a cheap lexical filter run over the whole corpus;
the cross-encoder is an expensive but precise model run only over BM25's top-N
candidates. This is the standard two-stage pattern: lexical recall first, neural
precision second. The reranker (`search/rerank.py`) imports torch/transformers
lazily, so the retrieval core stays dependency-light.

**Tiling and shared memory.** A naive matmul reads each input element from global
memory `O(N)` times and is bandwidth-bound. The tiled kernel stages `TILE×TILE`
blocks into on-chip **shared memory** once, barriers the block with
`__syncthreads()`, then reuses each loaded value across the tile — cutting global
traffic by a factor of `TILE` and raising arithmetic intensity until the kernel is
compute-bound. It is the GPU analogue of CPU cache blocking. Full walkthrough in
[`cuda/README.md`](cuda/README.md).

**MPI decomposition.** Scoring a query set over a large corpus is embarrassingly
parallel over documents: broadcast the global IDF table, scatter document shards,
score locally, gather and merge per-shard top-k. `parallel/mpi_score.py` expresses
this with `comm.scatter` / `comm.gather`; `parallel/mp_score.py` is the same core
under `multiprocessing`. A `(score, −doc_id)` heap key gives a single total order,
so any shard count yields rankings identical to the serial reference — checked on
every benchmark run and in `tests/test_parallel.py`.

**What needs a GPU / an MPI runtime.** The CUDA kernels compile with `nvcc` alone
but need an NVIDIA GPU to execute (this repo shows the compile, never a run). The
MPI path needs a system MPI runtime plus `mpi4py`; where that is absent, the
`multiprocessing` backend gives a real parallel run instead.

## Project layout

```
search/      from-scratch BM25, corpus loader, metrics, cross-encoder reranker, CLI
cuda/        tiled matmul + tiled cosine kernels, Makefile, tiling write-up
parallel/    shared scoring core, mpi4py + multiprocessing backends, benchmark
data/        toy corpus (22 docs) + labelled queries (qrels.json)
tests/       pytest: BM25 ranking, engine, metrics, parallel-equals-serial
scripts/     build_cuda.sh — compile the kernels and print the ptxas report
```

## License

[MIT](LICENSE) © 2026 Mikita Daroshkin
