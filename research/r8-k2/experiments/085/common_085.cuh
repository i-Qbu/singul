#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while (0)

constexpr int GRID_BLOCKS = 60;      // 30 SM x 2 blocks/SM on Tesla P40
constexpr int BLOCK_THREADS = 128;   // 4 warps/block -> 240 warps total
constexpr float LN_EPS = 1e-5f;
constexpr float INV_LN2_F = 1.4426950408889634f;
constexpr float INV_SQRT2_F = 0.70710678118654752440f;

__device__ __forceinline__ float gelu_f(float x) {
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

// Block-level LayerNorm into shared memory: out_s[0..D-1] = LN(x[0..D-1])
// Requires blockDim.x == 128 and D <= 256.
template<int D_VAL>
__device__ __forceinline__ void block_layernorm_to_smem(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out_s,
    float* /*unused*/
) {
    __shared__ float s_ln_red[4];
    __shared__ float s_ln_mean;
    __shared__ float s_ln_inv;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float sum = 0.0f;
    for (int i = tid; i < D_VAL; i += BLOCK_THREADS) {
        float v = x[i];
        out_s[i] = v;
        sum += v;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_ln_red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        s_ln_mean = (s_ln_red[0] + s_ln_red[1] + s_ln_red[2] + s_ln_red[3]) / (float)D_VAL;
    }
    __syncthreads();
    float mean = s_ln_mean;

    float vsum = 0.0f;
    for (int i = tid; i < D_VAL; i += BLOCK_THREADS) {
        float d = out_s[i] - mean;
        vsum += d * d;
    }
    vsum = warp_reduce_sum(vsum);
    if (lane == 0) s_ln_red[warp] = vsum;
    __syncthreads();
    if (tid == 0) {
        s_ln_inv = rsqrtf((s_ln_red[0] + s_ln_red[1] + s_ln_red[2] + s_ln_red[3]) / (float)D_VAL + LN_EPS);
    }
    __syncthreads();
    float inv = s_ln_inv;

    for (int i = tid; i < D_VAL; i += BLOCK_THREADS) {
        out_s[i] = (out_s[i] - mean) * inv * w[i] + b[i];
    }
    __syncthreads();
}

// Grid-wide FP32 GEMV: y[0..M-1] = W[M, K] * x_s[K] (+ optional residual + optional gelu)
// K must be a multiple of 16 (float4 aligned).
// Uses 1 warp (32 threads) per row across GRID_BLOCKS * 4 = 240 warps.
template<int ADD_RES, int APPLY_GELU>
__device__ __forceinline__ void grid_gemv_f4(
    const float* __restrict__ W,
    const float* __restrict__ x_s,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int K
) {
    int global_warp = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total_warps = gridDim.x * 4;
    int lane = threadIdx.x & 31;
    int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_s);

    for (int row = global_warp; row < M; row += total_warps) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
        float acc = 0.0f;
        for (int k = lane; k < K4; k += 32) {
            float4 wv = w4[k];
            float4 xv = x4[k];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if constexpr (APPLY_GELU) acc = gelu_f(acc);
            if constexpr (ADD_RES) acc += res[row];
            y[row] = acc;
        }
    }
}

// Half-warp (16 threads/row) FP32 GEMV for large M and moderate K (480 rows in parallel)
template<int ADD_RES, int APPLY_GELU>
__device__ __forceinline__ void grid_gemv_hw_f4(
    const float* __restrict__ W,
    const float* __restrict__ x_s,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int K
) {
    int global_hw = blockIdx.x * 8 + (threadIdx.x >> 4);
    int total_hw = gridDim.x * 8;
    int lane = threadIdx.x & 15;
    int K4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_s);

    for (int row = global_hw; row < M; row += total_hw) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
        float acc = 0.0f;
        for (int k = lane; k < K4; k += 16) {
            float4 wv = w4[k];
            float4 xv = x4[k];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
        acc = half_warp_reduce_sum(acc);
        if (lane == 0) {
            if constexpr (APPLY_GELU) acc = gelu_f(acc);
            if constexpr (ADD_RES) acc += res[row];
            y[row] = acc;
        }
    }
}

// Standard non-cooperative kernels for Prefill
__global__ void layernorm_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int T, int D
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem[4];
    const float* xt = x + (size_t)t * D;
    float* yt = y + (size_t)t * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sum += xt[i];
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += smem[i];
        smem[0] = tot / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float vsum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float d = xt[i] - mean;
        vsum += d * d;
    }
    vsum = warp_reduce_sum(vsum);
    if (lane == 0) smem[warp] = vsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / (float)D + LN_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        yt[i] = (xt[i] - mean) * inv * w[i] + b[i];
    }
}

__global__ void gelu_inplace_kernel(float* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = gelu_f(x[i]);
}

__global__ void add_residual_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) c[i] = a[i] + b[i];
}

__global__ void emb_pe_batch_kernel(
    const int* __restrict__ toks,
    const float* __restrict__ emb,
    const float* __restrict__ pe,
    float* __restrict__ z,
    int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) {
        int t = idx / D;
        int d = idx % D;
        z[idx] = emb[(size_t)toks[t] * D + d] + pe[(size_t)t * D + d];
    }
}

// cuBLAS row-major GEMM helper: C[M, N] = A[M, K] * B^T[K, N] where B is stored row-major [N, K]
inline void sgemm_nt(
    cublasHandle_t handle,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f
) {
    // Column-major: C_col[N, M] = B_col[K, N]^T * A_col[K, M]
    // B row-major [N, K] == B_col [K, N], so op(B_col) = T -> [N, K]
    // A row-major [M, K] == A_col [K, M], so op(A_col) = N -> [K, M]
    CUBLAS_CHECK(cublasSgemm(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, B, ldb, A, lda, &beta, C, ldc
    ));
}

inline void read_bin_f32(const std::string& path, std::vector<float>& dst, size_t expected) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path.c_str()); exit(1); }
    dst.resize(expected);
    size_t n = fread(dst.data(), sizeof(float), expected, f);
    fclose(f);
    if (n != expected) {
        fprintf(stderr, "Short read %s: got %zu expected %zu\n", path.c_str(), n, expected);
        exit(1);
    }
}

inline double now_us() {
    auto tp = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::micro>(tp).count();
}
