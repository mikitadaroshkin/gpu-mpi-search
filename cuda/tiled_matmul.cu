// tiled_matmul.cu
// -----------------------------------------------------------------------------
// Shared-memory tiled single-precision matrix multiply  C = A * B.
//
// The naive matmul reads each element of A and B from global memory O(N) times.
// This kernel instead stages TILE x TILE blocks of A and B into on-chip shared
// memory once per tile and lets every thread in the block reuse them, cutting
// global-memory traffic by a factor of TILE and turning a bandwidth-bound kernel
// into a compute-bound one.
//
// Build:   nvcc -arch=sm_70 -Xptxas -v -c tiled_matmul.cu
// (Compiles with CUDA 11.5. Running it requires an NVIDIA GPU + driver.)
// -----------------------------------------------------------------------------

#include <cstdio>
#include <cstdlib>

#ifndef TILE
#define TILE 32
#endif

// C = A(MxK) * B(KxN), row-major. Grid is tiled so each block computes one
// TILE x TILE output tile of C.
__global__ void tiledMatMul(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int N, int K) {
    // On-chip staging buffers shared by every thread in the block.
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;  // output row this thread owns
    const int col = blockIdx.x * TILE + tx;  // output col this thread owns

    float acc = 0.0f;

    // Sweep the shared K dimension one tile at a time.
    const int numTiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < numTiles; ++t) {
        const int aCol = t * TILE + tx;
        const int bRow = t * TILE + ty;

        // Cooperatively load one tile of A and one tile of B into shared memory,
        // guarding the ragged edges of non-multiple-of-TILE matrices with zeros.
        As[ty][tx] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;

        // Every thread must finish loading before any thread consumes the tile.
        __syncthreads();

        // Multiply the two tiles from fast shared memory. Each loaded value is
        // reused TILE times across the block -- this reuse is the whole point.
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }

        // Barrier before the next iteration overwrites the shared tiles.
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// ---- Host launcher -----------------------------------------------------------
// Provided so the translation unit is a complete, runnable program on a machine
// with a CUDA GPU. On this build there is no GPU, so we only compile it.
static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    int M = (argc > 1) ? std::atoi(argv[1]) : 512;
    int N = (argc > 2) ? std::atoi(argv[2]) : 512;
    int K = (argc > 3) ? std::atoi(argv[3]) : 512;

    size_t sizeA = (size_t)M * K * sizeof(float);
    size_t sizeB = (size_t)K * N * sizeof(float);
    size_t sizeC = (size_t)M * N * sizeof(float);

    float *hA = (float*)std::malloc(sizeA);
    float *hB = (float*)std::malloc(sizeB);
    float *hC = (float*)std::malloc(sizeC);
    for (int i = 0; i < M * K; ++i) hA[i] = 1.0f;
    for (int i = 0; i < K * N; ++i) hB[i] = 1.0f;

    float *dA, *dB, *dC;
    checkCuda(cudaMalloc(&dA, sizeA), "malloc A");
    checkCuda(cudaMalloc(&dB, sizeB), "malloc B");
    checkCuda(cudaMalloc(&dC, sizeC), "malloc C");
    checkCuda(cudaMemcpy(dA, hA, sizeA, cudaMemcpyHostToDevice), "copy A");
    checkCuda(cudaMemcpy(dB, hB, sizeB, cudaMemcpyHostToDevice), "copy B");

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    tiledMatMul<<<grid, block>>>(dA, dB, dC, M, N, K);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "sync");

    checkCuda(cudaMemcpy(hC, dC, sizeC, cudaMemcpyDeviceToHost), "copy C");
    std::printf("C[0] = %.1f (expected %d), C[last] = %.1f\n",
                hC[0], K, hC[(size_t)M * N - 1]);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    std::free(hA); std::free(hB); std::free(hC);
    return 0;
}
