// tiled_cosine.cu
// -----------------------------------------------------------------------------
// Shared-memory tiled cosine-similarity search.
//
// Given a single query vector q and a matrix D of document vectors (one row per
// document), compute cosine(q, D[i]) for every document. This is the vector
// half of the search engine in this repo: the same retrieve-then-score pattern
// as BM25, but over dense embeddings.
//
// The query vector is loaded into shared memory once per block and reused by
// every thread, and the dot product / norm reductions march through the feature
// dimension in TILE-sized chunks so the query tile stays resident on chip.
//
// Build:   nvcc -arch=sm_70 -Xptxas -v -c tiled_cosine.cu
// (Compiles with CUDA 11.5. Running it requires an NVIDIA GPU + driver.)
// -----------------------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cmath>

#ifndef TILE
#define TILE 256
#endif

// One block scores one document (blockIdx.x). Threads in the block cooperate
// over the feature dimension DIM. qNorm is the precomputed L2 norm of q.
__global__ void tiledCosine(const float* __restrict__ q,
                            const float* __restrict__ D,
                            float* __restrict__ out,
                            int numDocs, int dim, float qNorm) {
    __shared__ float qTile[TILE];      // staged slice of the query vector
    __shared__ float partialDot[TILE]; // per-thread partial dot products
    __shared__ float partialNrm[TILE]; // per-thread partial squared norms

    const int doc = blockIdx.x;
    const int tid = threadIdx.x;
    if (doc >= numDocs) return;

    const float* d = D + (size_t)doc * dim;
    float dot = 0.0f;
    float nrm = 0.0f;

    // Walk the feature dimension in TILE-sized chunks. Each chunk of the query
    // is staged into shared memory once and reused for this document's row.
    for (int base = 0; base < dim; base += TILE) {
        const int idx = base + tid;
        if (idx < dim) {
            qTile[tid] = q[idx];
        }
        __syncthreads();

        if (idx < dim) {
            const float dv = d[idx];
            dot += qTile[tid] * dv;
            nrm += dv * dv;
        }
        __syncthreads();
    }

    // Block-level reduction of the per-thread partials in shared memory.
    partialDot[tid] = dot;
    partialNrm[tid] = nrm;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partialDot[tid] += partialDot[tid + stride];
            partialNrm[tid] += partialNrm[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float denom = qNorm * sqrtf(partialNrm[0]) + 1e-8f;
        out[doc] = partialDot[0] / denom;
    }
}

// ---- Host launcher -----------------------------------------------------------
static void checkCuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    int numDocs = (argc > 1) ? std::atoi(argv[1]) : 4096;
    int dim = (argc > 2) ? std::atoi(argv[2]) : 256;

    size_t sizeQ = (size_t)dim * sizeof(float);
    size_t sizeD = (size_t)numDocs * dim * sizeof(float);
    size_t sizeO = (size_t)numDocs * sizeof(float);

    float *hQ = (float*)std::malloc(sizeQ);
    float *hD = (float*)std::malloc(sizeD);
    float *hO = (float*)std::malloc(sizeO);

    float qNorm = 0.0f;
    for (int i = 0; i < dim; ++i) { hQ[i] = 1.0f; qNorm += hQ[i] * hQ[i]; }
    qNorm = std::sqrt(qNorm);
    for (int i = 0; i < numDocs * dim; ++i) hD[i] = 1.0f;

    float *dQ, *dD, *dO;
    checkCuda(cudaMalloc(&dQ, sizeQ), "malloc q");
    checkCuda(cudaMalloc(&dD, sizeD), "malloc D");
    checkCuda(cudaMalloc(&dO, sizeO), "malloc out");
    checkCuda(cudaMemcpy(dQ, hQ, sizeQ, cudaMemcpyHostToDevice), "copy q");
    checkCuda(cudaMemcpy(dD, hD, sizeD, cudaMemcpyHostToDevice), "copy D");

    tiledCosine<<<numDocs, TILE>>>(dQ, dD, dO, numDocs, dim, qNorm);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "sync");

    checkCuda(cudaMemcpy(hO, dO, sizeO, cudaMemcpyDeviceToHost), "copy out");
    std::printf("cosine(q, D[0]) = %.4f (expected 1.0)\n", hO[0]);

    cudaFree(dQ); cudaFree(dD); cudaFree(dO);
    std::free(hQ); std::free(hD); std::free(hO);
    return 0;
}
