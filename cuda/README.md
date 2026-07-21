# Tiled CUDA kernels

Two shared-memory tiled kernels:

- **`tiled_matmul.cu`** — single-precision matrix multiply `C = A * B`.
- **`tiled_cosine.cu`** — cosine similarity of one query vector against a matrix
  of document vectors (the dense-retrieval analogue of the BM25 scorer in this
  repo).

## Compiling (no GPU required)

Compiling the device code needs only the CUDA toolkit (`nvcc`). This machine has
`nvcc` (CUDA 11.5) but **no NVIDIA GPU**, so the kernels are *compiled* here, not
*run*. Running the resulting binaries requires an NVIDIA GPU and driver.

```bash
make verbose     # compile both kernels, print the ptxas resource report
# or
make objects     # compile to .o
make ptx         # emit device assembly (.ptx)
```

`make verbose` reports the register and shared-memory usage that ptxas assigns to
each kernel — direct evidence that the tiling is real. On CUDA 11.5, `sm_70`:

```
ptxas info : Compiling entry function '_Z11tiledMatMulPKfS0_Pfiii' for 'sm_70'
ptxas info : Used 32 registers, 8192 bytes smem, 388 bytes cmem[0]

ptxas info : Compiling entry function '_Z11tiledCosinePKfS0_Pfiif' for 'sm_70'
ptxas info : Used 32 registers, 3072 bytes smem, 388 bytes cmem[0]
```

The shared-memory figures are exactly the tile buffers the source declares:

- **matmul:** two `32 x 32` float tiles (`As`, `Bs`) = `2 * 32 * 32 * 4 = 8192` bytes.
- **cosine:** three `256`-float buffers (`qTile`, `partialDot`, `partialNrm`)
  = `3 * 256 * 4 = 3072` bytes.

## Why tiling

A naive matrix multiply reads each element of `A` and `B` from global memory `O(N)`
times, so it is limited by memory bandwidth, not arithmetic. The tiled kernel
stages a `TILE x TILE` block of each input into on-chip **shared memory** once,
synchronises the block with `__syncthreads()`, and then every thread reuses those
cached values across the tile. This cuts global-memory traffic by a factor of
`TILE` and raises arithmetic intensity enough to become compute-bound — the same
idea as CPU cache blocking, but with an explicitly managed scratchpad.

Key points in the source:

- **Cooperative loads.** Each thread loads one element of each input tile;
  together the block loads the whole tile. Ragged edges of non-multiple-of-`TILE`
  matrices are zero-padded so the inner loop needs no bounds checks.
- **Two barriers per tile.** `__syncthreads()` after loading (so no thread reads a
  tile before it is fully populated) and again after computing (so no thread
  overwrites the tile while another still reads it).
- **Reuse.** In `tiled_cosine`, the query slice is staged into shared memory once
  per chunk and reused for the document row; a shared-memory tree reduction then
  combines the per-thread partial dot products and norms.

Tuning levers not explored here: tile size vs. occupancy, register blocking
(multiple outputs per thread), padding shared memory to avoid bank conflicts, and
double-buffering to overlap loads with compute.
