#!/usr/bin/env bash
# Compile the tiled CUDA kernels and print the ptxas resource report.
#
# Compiling needs only the CUDA toolkit (nvcc) -- no GPU. This script is the
# reproducible proof that the device code in cuda/ is well-formed. Running the
# kernels additionally requires an NVIDIA GPU + driver.
set -euo pipefail

CUDA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../cuda" && pwd)"
cd "$CUDA_DIR"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc not found on PATH -- install the CUDA toolkit to compile the kernels." >&2
    exit 1
fi

echo "== nvcc version =="
nvcc --version | tail -1
echo
echo "== compiling kernels (ptxas verbose: registers + shared memory per kernel) =="
make clean >/dev/null
make verbose
echo
echo "== object files =="
ls -l tiled_matmul.o tiled_cosine.o
echo
echo "nvcc compiled the tiled kernels successfully (exit 0)."
