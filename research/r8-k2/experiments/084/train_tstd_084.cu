// 083 (T_std_eq): Standard Non-Recursive Causal Transformer on Tesla P40 (sm_61)
// Matched to 082 R8-Full in BOTH total params (4,506,912 = 0.9989x) and dev inference FLOPs (0.9975x B).
// D=144, H=3, HD=48, L_LAYERS=16, FFN=560, V=4096, L_MAX=512, tied emb/out, sinusoidal PE, Pre-LN, GELU.
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 train_tstd_083.cu -lcublas -o train_tstd_083

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr int D = 144;
static constexpr int H = 3;
static constexpr int HD = D / H;         // 48
static constexpr int L_LAYERS = 16;
static constexpr int FFN = 560;
static constexpr int V = 4096;
static constexpr int L_MAX = 512;
static constexpr double INV_LN2 = 1.44269504088896340736;
static constexpr float INV_LN2_F = 1.44269504088896340736f;

static constexpr int PARAMS_BLK = 2 * D + 4 * D * D + 2 * D + FFN * D + D * FFN; // 244,800
static constexpr int TOTAL_PARAMS = V * D + L_LAYERS * PARAMS_BLK + 2 * D;       // 4,506,912

#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t s = (x); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)s); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    return v;
}

// ---------------- Basic Kernels (D=144 safe) ----------------
__global__ void emb_pe_fwd_kernel(
    const int *__restrict__ x, const int *__restrict__ pos,
    const float *__restrict__ emb_w, const float *__restrict__ pe,
    float *__restrict__ out, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    out[idx] = emb_w[x[m] * D + d] + pe[pos[m] * D + d];
}

__global__ void emb_bwd_kernel(const int *__restrict__ x, const float *__restrict__ dz, float *__restrict__ d_emb, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    atomicAdd(&d_emb[x[m] * D + d], dz[idx]);
}

__global__ void layernorm_fwd_kernel(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
    float *__restrict__ y, float *__restrict__ mean_out, float *__restrict__ rstd_out, int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x; // blockDim.x = 256 >= D=144
    float xv = (d < D) ? x[m * D + d] : 0.0f;
    __shared__ float smem[8];
    float s = warp_reduce_sum(xv);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v / (float)D;
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float diff = (d < D) ? (xv - mean) : 0.0f;
    float sq = warp_reduce_sum(diff * diff);
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + 1e-5f);
    }
    __syncthreads();
    float rstd = smem[0];
    if (d == 0) { mean_out[m] = mean; rstd_out[m] = rstd; }
    if (d < D) {
        y[m * D + d] = (diff * rstd) * w[d] + b[d];
    }
}

__global__ void layernorm_bwd_dx_kernel(
    const float *__restrict__ dy, const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ mean_in, const float *__restrict__ rstd_in,
    float *__restrict__ dx, int M, int accum
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x;
    float mean = mean_in[m], rstd = rstd_in[m];
    float xhat = (d < D) ? ((x[m * D + d] - mean) * rstd) : 0.0f;
    float dyw = (d < D) ? (dy[m * D + d] * w[d]) : 0.0f;
    __shared__ float s1[8], s2[8];
    float v1 = warp_reduce_sum(dyw);
    float v2 = warp_reduce_sum(dyw * xhat);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) { s1[wid] = v1; s2[wid] = v2; }
    __syncthreads();
    if (wid == 0) {
        float a1 = (lane < 8) ? s1[lane] : 0.0f;
        float a2 = (lane < 8) ? s2[lane] : 0.0f;
        a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2);
        if (lane == 0) { s1[0] = a1 / (float)D; s2[0] = a2 / (float)D; }
    }
    __syncthreads();
    if (d < D) {
        float dx_val = rstd * (dyw - s1[0] - xhat * s2[0]);
        if (accum) dx[m * D + d] += dx_val;
        else       dx[m * D + d] = dx_val;
    }
}

__global__ void layernorm_bwd_dwdb_kernel(
    const float *__restrict__ dy, const float *__restrict__ x,
    const float *__restrict__ mean_in, const float *__restrict__ rstd_in,
    float *__restrict__ dw, float *__restrict__ db, int M
) {
    int d = blockIdx.x;
    if (d >= D) return;
    int tid = threadIdx.x;
    float acc_w = 0.0f, acc_b = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) {
        float dyv = dy[m * D + d];
        float xhat = (x[m * D + d] - mean_in[m]) * rstd_in[m];
        acc_w += dyv * xhat;
        acc_b += dyv;
    }
    __shared__ float sw[8], sb[8];
    float rw = warp_reduce_sum(acc_w);
    float rb = warp_reduce_sum(acc_b);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sw[wid] = rw; sb[wid] = rb; }
    __syncthreads();
    if (wid == 0) {
        float a = (lane < 8) ? sw[lane] : 0.0f;
        float b = (lane < 8) ? sb[lane] : 0.0f;
        a = warp_reduce_sum(a);
        b = warp_reduce_sum(b);
        if (lane == 0) { dw[d] += a; db[d] += b; }
    }
}

__global__ void split_heads_kernel(const float *__restrict__ in, float *__restrict__ out, int B, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int tmp = idx / D;
    int t = tmp % T;
    int b = tmp / T;
    int h = d / HD;
    int hd = d % HD;
    out[(((b * H + h) * T + t) * HD) + hd] = in[idx];
}

__global__ void merge_heads_kernel(const float *__restrict__ in, float *__restrict__ out, int B, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int tmp = idx / D;
    int t = tmp % T;
    int b = tmp / T;
    int h = d / HD;
    int hd = d % HD;
    out[idx] = in[(((b * H + h) * T + t) * HD) + hd];
}

__global__ void add_kernel(const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

__global__ void add_inplace_kernel(float *__restrict__ dst, const float *__restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] += src[i];
}

__global__ void gelu_fwd_kernel(const float *__restrict__ x, float *__restrict__ y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float xv = x[i];
    y[i] = 0.5f * xv * (1.0f + erff(xv * 0.70710678118654752440f));
}

__global__ void gelu_bwd_kernel(const float *__restrict__ dy, const float *__restrict__ x, float *__restrict__ dx, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float xv = x[i];
    float cdf = 0.5f * (1.0f + erff(xv * 0.70710678118654752440f));
    float pdf = 0.39894228040143267794f * expf(-0.5f * xv * xv);
    dx[i] = dy[i] * (cdf + xv * pdf);
}

__global__ void causal_softmax_fwd_kernel(
    const float *__restrict__ S, const int *__restrict__ seg,
    float *__restrict__ P, int B, int T
) {
    int row = blockIdx.x; // 0 .. B*H*T - 1
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int tid = threadIdx.x;
    const float *s_row = S + (size_t)row * T;
    float *p_row = P + (size_t)row * T;
    int my_seg = seg[b * T + t];

    __shared__ float smem[8];
    float lmax = -1e30f;
    for (int j = tid; j <= t; j += blockDim.x) {
        if (seg[b * T + j] == my_seg) {
            float v = s_row[j];
            if (v > lmax) lmax = v;
        }
    }
    float wm = warp_reduce_max(lmax);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float rmax = smem[0];

    float lsum = 0.0f;
    for (int j = tid; j < T; j += blockDim.x) {
        if (j <= t && seg[b * T + j] == my_seg) {
            float e = expf(s_row[j] - rmax);
            p_row[j] = e;
            lsum += e;
        } else {
            p_row[j] = 0.0f;
        }
    }
    float ws = warp_reduce_sum(lsum);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float inv_sum = 1.0f / smem[0];
    for (int j = tid; j <= t; j += blockDim.x) {
        p_row[j] *= inv_sum;
    }
}

__global__ void causal_softmax_bwd_kernel(
    const float *__restrict__ P, const float *__restrict__ dP,
    float *__restrict__ dS, int B, int T
) {
    int row = blockIdx.x;
    int t = row % T;
    int tid = threadIdx.x;
    const float *p_row = P + (size_t)row * T;
    const float *dp_row = dP + (size_t)row * T;
    float *ds_row = dS + (size_t)row * T;

    __shared__ float smem[8];
    float dot = 0.0f;
    for (int j = tid; j <= t; j += blockDim.x) {
        dot += p_row[j] * dp_row[j];
    }
    float ws = warp_reduce_sum(dot);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float rdot = smem[0];
    for (int j = tid; j < T; j += blockDim.x) {
        ds_row[j] = (j <= t) ? (p_row[j] * (dp_row[j] - rdot)) : 0.0f;
    }
}

__global__ void ce_fwd_bwd_bits_kernel(
    const float *__restrict__ logits, const int *__restrict__ targets,
    float *__restrict__ dlogits, double *__restrict__ out_bits,
    int M, float grad_scale
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float *row = logits + (size_t)m * V;
    float *drow = dlogits ? (dlogits + (size_t)m * V) : nullptr;
    int y = targets[m];

    __shared__ float smem[8];
    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row[v];
        if (val > lmax) lmax = val;
    }
    float wm = warp_reduce_max(lmax);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float rmax = smem[0];

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        lsum += expf(row[v] - rmax);
    }
    float ws = warp_reduce_sum(lsum);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float sum_e = smem[0];
    float inv_sum = 1.0f / sum_e;

    if (tid == 0 && out_bits) {
        double ce_nats = (double)(rmax + logf(sum_e) - row[y]);
        out_bits[m] = ce_nats * INV_LN2;
    }
    if (drow) {
        for (int v = tid; v < V; v += blockDim.x) {
            float p = expf(row[v] - rmax) * inv_sum;
            drow[v] = (p - (v == y ? 1.0f : 0.0f)) * grad_scale;
        }
    }
}

__global__ void grad_norm_sq_kernel(const float *__restrict__ g, double *__restrict__ block_out, int *__restrict__ nonfinite_flag, int N) {
    __shared__ double smem[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    double acc = 0.0;
    for (int idx = i; idx < N; idx += blockDim.x * gridDim.x) {
        float v = g[idx];
        if (!isfinite(v)) { atomicExch(nonfinite_flag, 1); }
        else { acc += (double)v * (double)v; }
    }
    smem[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_out[blockIdx.x] = smem[0];
}

__global__ void adamw_step_kernel(
    float *__restrict__ p, const float *__restrict__ g,
    float *__restrict__ m, float *__restrict__ v,
    float clip_coef, float lr, float beta1, float beta2, float eps, float wd,
    float inv_bc1, float inv_bc2, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float gi = g[i] * clip_coef;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi * inv_bc1;
    float vhat = vi * inv_bc2;
    float pi = p[i] * (1.0f - lr * wd);
    p[i] = pi - lr * mhat / (sqrtf(vhat) + eps);
}

// ---------------- cuBLAS helpers (row-major) ----------------
static void linear_fwd(cublasHandle_t h, const float *X, const float *W, float *Y, int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, X, K, &beta, Y, N));
}
static void linear_bwd_dx(cublasHandle_t h, const float *dY, const float *W, float *dX, int M, int N, int K, bool accum) {
    float alpha = 1.0f, beta = accum ? 1.0f : 0.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, W, K, dY, N, &beta, dX, K));
}
static void linear_bwd_dw(cublasHandle_t h, const float *dY, const float *X, float *dW, int M, int N, int K) {
    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, X, K, dY, N, &beta, dW, K));
}

struct BlockPtrs {
    float *ln_w, *ln_b;
    float *q_w, *k_w, *v_w, *o_w;
    float *ff_ln_w, *ff_ln_b, *ff1_w, *ff2_w;
};

struct ParamPtrs {
    float *emb_w;
    BlockPtrs blk[L_LAYERS];
    float *out_w, *out_b;
};

static ParamPtrs map_params(float *base) {
    ParamPtrs P{};
    size_t off = 0;
    auto take = [&](size_t n) -> float* { float *p = base + off; off += n; return p; };
    P.emb_w = take((size_t)V * D);
    for (int i = 0; i < L_LAYERS; ++i) {
        P.blk[i].ln_w = take(D);
        P.blk[i].ln_b = take(D);
        P.blk[i].q_w = take((size_t)D * D);
        P.blk[i].k_w = take((size_t)D * D);
        P.blk[i].v_w = take((size_t)D * D);
        P.blk[i].o_w = take((size_t)D * D);
        P.blk[i].ff_ln_w = take(D);
        P.blk[i].ff_ln_b = take(D);
        P.blk[i].ff1_w = take((size_t)FFN * D);
        P.blk[i].ff2_w = take((size_t)D * FFN);
    }
    P.out_w = take(D);
    P.out_b = take(D);
    if (off != (size_t)TOTAL_PARAMS) {
        fprintf(stderr, "Param offset mismatch: %zu vs %d\n", off, TOTAL_PARAMS);
        exit(1);
    }
    return P;
}

struct BlockActs {
    float *z_in, *ln_mean, *ln_rstd, *h;
    float *Q, *K, *V, *P, *A_merged, *y;
    float *ff_mean, *ff_rstd, *ff_h, *ff_u, *ff_g;
};

struct TStdEngine {
    cublasHandle_t cublas;
    int max_B, max_T, max_M;
    size_t total_alloc_bytes = 0;

    float *d_params, *d_grads, *d_m, *d_v, *d_pe;
    ParamPtrs W, G;
    int *d_x, *d_y, *d_seg, *d_pos;

    BlockActs acts[L_LAYERS];
    float *d_final_z, *d_out_mean, *d_out_rstd, *d_out_h;
    float *d_logits, *d_dlogits;
    double *d_loss_bits;

    float *d_tmp_S, *d_tmp_dS, *d_tmp_dP, *d_tmp_A, *d_tmp_dQ, *d_tmp_dK, *d_tmp_dV;
    float *d_tmp_MD1, *d_tmp_MD2, *d_tmp_MD3, *d_tmp_MFFN1, *d_tmp_MFFN2;
    double *d_gnorm_blk;
    int *d_nonfinite;

    template <typename T>
    void dev_alloc(T **ptr, size_t count) {
        size_t bytes = count * sizeof(T);
        CUDA_CHECK(cudaMalloc(ptr, bytes));
        total_alloc_bytes += bytes;
    }

    void alloc(int B, int T) {
        max_B = B; max_T = T; max_M = B * T;
        CUBLAS_CHECK(cublasCreate(&cublas));
        dev_alloc(&d_params, TOTAL_PARAMS);
        dev_alloc(&d_grads, TOTAL_PARAMS);
        dev_alloc(&d_m, TOTAL_PARAMS);
        dev_alloc(&d_v, TOTAL_PARAMS);
        CUDA_CHECK(cudaMemset(d_m, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        dev_alloc(&d_pe, (size_t)L_MAX * D);
        W = map_params(d_params);
        G = map_params(d_grads);

        dev_alloc(&d_x, max_M);
        dev_alloc(&d_y, max_M);
        dev_alloc(&d_seg, max_M);
        dev_alloc(&d_pos, max_M);

        for (int i = 0; i < L_LAYERS; ++i) {
            dev_alloc(&acts[i].z_in, (size_t)max_M * D);
            dev_alloc(&acts[i].ln_mean, max_M);
            dev_alloc(&acts[i].ln_rstd, max_M);
            dev_alloc(&acts[i].h, (size_t)max_M * D);
            dev_alloc(&acts[i].Q, (size_t)max_M * D);
            dev_alloc(&acts[i].K, (size_t)max_M * D);
            dev_alloc(&acts[i].V, (size_t)max_M * D);
            dev_alloc(&acts[i].P, (size_t)max_B * H * max_T * max_T);
            dev_alloc(&acts[i].A_merged, (size_t)max_M * D);
            dev_alloc(&acts[i].y, (size_t)max_M * D);
            dev_alloc(&acts[i].ff_mean, max_M);
            dev_alloc(&acts[i].ff_rstd, max_M);
            dev_alloc(&acts[i].ff_h, (size_t)max_M * D);
            dev_alloc(&acts[i].ff_u, (size_t)max_M * FFN);
            dev_alloc(&acts[i].ff_g, (size_t)max_M * FFN);
        }
        dev_alloc(&d_final_z, (size_t)max_M * D);
        dev_alloc(&d_out_mean, max_M);
        dev_alloc(&d_out_rstd, max_M);
        dev_alloc(&d_out_h, (size_t)max_M * D);
        dev_alloc(&d_logits, (size_t)max_M * V);
        dev_alloc(&d_dlogits, (size_t)max_M * V);
        dev_alloc(&d_loss_bits, max_M);

        dev_alloc(&d_tmp_S, (size_t)max_B * H * max_T * max_T);
        dev_alloc(&d_tmp_dS, (size_t)max_B * H * max_T * max_T);
        dev_alloc(&d_tmp_dP, (size_t)max_B * H * max_T * max_T);
        dev_alloc(&d_tmp_A, (size_t)max_M * D);
        dev_alloc(&d_tmp_dQ, (size_t)max_M * D);
        dev_alloc(&d_tmp_dK, (size_t)max_M * D);
        dev_alloc(&d_tmp_dV, (size_t)max_M * D);
        dev_alloc(&d_tmp_MD1, (size_t)max_M * D);
        dev_alloc(&d_tmp_MD2, (size_t)max_M * D);
        dev_alloc(&d_tmp_MD3, (size_t)max_M * D);
        dev_alloc(&d_tmp_MFFN1, (size_t)max_M * FFN);
        dev_alloc(&d_tmp_MFFN2, (size_t)max_M * FFN);
        dev_alloc(&d_gnorm_blk, 256);
        dev_alloc(&d_nonfinite, 1);
    }

    void upload_tokens(const std::vector<int> &hx, const std::vector<int> &hy,
                       const std::vector<int> &hseg, const std::vector<int> &hpos, int B, int T) {
        size_t sz = (size_t)B * T * sizeof(int);
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y, hy.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seg, hseg.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, hpos.data(), sz, cudaMemcpyHostToDevice));
    }

    void forward(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int n_MFFN = M * FFN;
        int g_MFFN = (n_MFFN + 255) / 256;
        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, acts[0].z_in, M);

        for (int i = 0; i < L_LAYERS; ++i) {
            BlockPtrs &bp = W.blk[i];
            BlockActs &ac = acts[i];
            float *z_out = (i + 1 < L_LAYERS) ? acts[i + 1].z_in : d_final_z;

            layernorm_fwd_kernel<<<M, 256>>>(ac.z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);
            linear_fwd(cublas, ac.h, bp.q_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.Q, B, T);
            linear_fwd(cublas, ac.h, bp.k_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.K, B, T);
            linear_fwd(cublas, ac.h, bp.v_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.V, B, T);

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                T, T, HD, &scale,
                ac.K, HD, (long long)T * HD,
                ac.Q, HD, (long long)T * HD,
                &zero, d_tmp_S, T, (long long)T * T, B * H));

            causal_softmax_fwd_kernel<<<B * H * T, 256>>>(d_tmp_S, d_seg, ac.P, B, T);

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, T, T, &one,
                ac.V, HD, (long long)T * HD,
                ac.P, T,  (long long)T * T,
                &zero, d_tmp_A, HD, (long long)T * HD, B * H));

            merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, ac.A_merged, B, T);
            linear_fwd(cublas, ac.A_merged, bp.o_w, d_tmp_MD1, M, D, D);
            add_kernel<<<g_MD, 256>>>(ac.z_in, d_tmp_MD1, ac.y, n_MD);

            layernorm_fwd_kernel<<<M, 256>>>(ac.y, bp.ff_ln_w, bp.ff_ln_b, ac.ff_h, ac.ff_mean, ac.ff_rstd, M);
            linear_fwd(cublas, ac.ff_h, bp.ff1_w, ac.ff_u, M, FFN, D);
            gelu_fwd_kernel<<<g_MFFN, 256>>>(ac.ff_u, ac.ff_g, n_MFFN);
            linear_fwd(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, FFN);
            add_kernel<<<g_MD, 256>>>(ac.y, d_tmp_MD1, z_out, n_MD);
        }

        layernorm_fwd_kernel<<<M, 256>>>(d_final_z, W.out_w, W.out_b, d_out_h, d_out_mean, d_out_rstd, M);
        linear_fwd(cublas, d_out_h, W.emb_w, d_logits, M, V, D);
    }

    double compute_loss_and_bwd(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int n_MFFN = M * FFN;
        int g_MFFN = (n_MFFN + 255) / 256;
        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;

        CUDA_CHECK(cudaMemset(d_grads, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        float grad_scale = INV_LN2_F / (float)M;
        ce_fwd_bwd_bits_kernel<<<M, 256>>>(d_logits, d_y, d_dlogits, d_loss_bits, M, grad_scale);

        std::vector<double> h_bits(M);
        CUDA_CHECK(cudaMemcpy(h_bits.data(), d_loss_bits, (size_t)M * sizeof(double), cudaMemcpyDeviceToHost));
        double mean_bits = 0.0;
        for (int m = 0; m < M; ++m) mean_bits += h_bits[m];
        mean_bits /= (double)M;

        // Output projection backward (tied emb_w)
        linear_bwd_dw(cublas, d_dlogits, d_out_h, G.emb_w, M, V, D);
        linear_bwd_dx(cublas, d_dlogits, W.emb_w, d_tmp_MD1, M, V, D, false);

        // Output LayerNorm backward -> dz in d_tmp_MD2
        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_final_z, d_out_mean, d_out_rstd, G.out_w, G.out_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_final_z, W.out_w, d_out_mean, d_out_rstd, d_tmp_MD2, M, 0);

        float *dz = d_tmp_MD2;
        float *dz_next = d_tmp_MD3;

        for (int i = L_LAYERS - 1; i >= 0; --i) {
            BlockPtrs &bp = W.blk[i];
            BlockPtrs &gp = G.blk[i];
            BlockActs &ac = acts[i];

            // FFN backward: z_out = y + ff2(gelu(ff1(ln2(y))))
            linear_bwd_dw(cublas, dz, ac.ff_g, gp.ff2_w, M, D, FFN);
            linear_bwd_dx(cublas, dz, bp.ff2_w, d_tmp_MFFN1, M, D, FFN, false);
            gelu_bwd_kernel<<<g_MFFN, 256>>>(d_tmp_MFFN1, ac.ff_u, d_tmp_MFFN2, n_MFFN);
            linear_bwd_dw(cublas, d_tmp_MFFN2, ac.ff_h, gp.ff1_w, M, FFN, D);
            linear_bwd_dx(cublas, d_tmp_MFFN2, bp.ff1_w, d_tmp_MD1, M, FFN, D, false);
            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, ac.y, ac.ff_mean, ac.ff_rstd, gp.ff_ln_w, gp.ff_ln_b, M);
            // dy = dz + d_ln2(y)
            CUDA_CHECK(cudaMemcpy(dz_next, dz, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, ac.y, bp.ff_ln_w, ac.ff_mean, ac.ff_rstd, dz_next, M, 1);
            // now dz_next holds dy

            // Attention backward: y = z_in + o(merge(P @ V))
            linear_bwd_dw(cublas, dz_next, ac.A_merged, gp.o_w, M, D, D);
            linear_bwd_dx(cublas, dz_next, bp.o_w, d_tmp_MD1, M, D, D, false);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_A, B, T); // dA

            // dP = dA @ V^T  (row-major: (T, HD) @ (HD, T) -> (T, T))
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                T, T, HD, &one,
                ac.V,    HD, (long long)T * HD,
                d_tmp_A, HD, (long long)T * HD,
                &zero, d_tmp_dP, T, (long long)T * T, B * H));

            // dV = P^T @ dA  (row-major: (T, T)^T @ (T, HD) -> (T, HD))
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                HD, T, T, &one,
                d_tmp_A, HD, (long long)T * HD,
                ac.P,    T,  (long long)T * T,
                &zero, d_tmp_dV, HD, (long long)T * HD, B * H));

            causal_softmax_bwd_kernel<<<B * H * T, 256>>>(ac.P, d_tmp_dP, d_tmp_dS, B, T);

            // dQ = scale * (dS @ K)
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, T, T, &scale,
                ac.K,     HD, (long long)T * HD,
                d_tmp_dS, T,  (long long)T * T,
                &zero, d_tmp_dQ, HD, (long long)T * HD, B * H));

            // dK = scale * (dS^T @ Q)
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                HD, T, T, &scale,
                ac.Q,     HD, (long long)T * HD,
                d_tmp_dS, T,  (long long)T * T,
                &zero, d_tmp_dK, HD, (long long)T * HD, B * H));

            // dh = dQ_m @ q_w + dK_m @ k_w + dV_m @ v_w
            merge_heads_kernel<<<g_MD, 256>>>(d_tmp_dQ, d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, ac.h, gp.q_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.q_w, dz, M, D, D, false);

            merge_heads_kernel<<<g_MD, 256>>>(d_tmp_dK, d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, ac.h, gp.k_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.k_w, dz, M, D, D, true);

            merge_heads_kernel<<<g_MD, 256>>>(d_tmp_dV, d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, ac.h, gp.v_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.v_w, dz, M, D, D, true);

            // dz_in = dy + d_ln1(z_in)
            layernorm_bwd_dwdb_kernel<<<D, 256>>>(dz, ac.z_in, ac.ln_mean, ac.ln_rstd, gp.ln_w, gp.ln_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(dz, ac.z_in, bp.ln_w, ac.ln_mean, ac.ln_rstd, dz_next, M, 1);

            std::swap(dz, dz_next);
        }

        emb_bwd_kernel<<<g_MD, 256>>>(d_x, dz, G.emb_w, M);
        return mean_bits;
    }

    double adamw_update(int step, float lr = 3e-4f, float wd = 0.01f, float clip = 1.0f) {
        CUDA_CHECK(cudaMemset(d_nonfinite, 0, sizeof(int)));
        grad_norm_sq_kernel<<<256, 256>>>(d_grads, d_gnorm_blk, d_nonfinite, TOTAL_PARAMS);
        double h_blk[256];
        int h_nf = 0;
        CUDA_CHECK(cudaMemcpy(h_blk, d_gnorm_blk, 256 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_nf, d_nonfinite, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_nf) { fprintf(stderr, "NON-FINITE GRAD at step %d!\n", step); exit(1); }
        double sum_sq = 0.0;
        for (int i = 0; i < 256; ++i) sum_sq += h_blk[i];
        double total_norm = sqrt(sum_sq);
        float clip_coef = (total_norm > clip) ? (float)(clip / (total_norm + 1e-6)) : 1.0f;
        float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)step));
        float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)step));
        int g_p = (TOTAL_PARAMS + 255) / 256;
        adamw_step_kernel<<<g_p, 256>>>(
            d_params, d_grads, d_m, d_v, clip_coef, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, TOTAL_PARAMS);
        return total_norm;
    }
};

struct StreamData {
    std::vector<uint16_t> tokens;
    std::vector<uint32_t> offsets;
};

static StreamData load_stream(const std::string &prefix) {
    if (prefix.find("sealed_test") != std::string::npos) {
        fprintf(stderr, "FORBIDDEN: sealed_test access blocked!\n");
        exit(1);
    }
    StreamData sd;
    {
        std::ifstream f(prefix + ".u16", std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open %s.u16\n", prefix.c_str()); exit(1); }
        size_t n = (size_t)f.tellg() / sizeof(uint16_t);
        f.seekg(0);
        sd.tokens.resize(n);
        f.read((char*)sd.tokens.data(), n * sizeof(uint16_t));
    }
    {
        std::ifstream f(prefix + ".idx", std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open %s.idx\n", prefix.c_str()); exit(1); }
        size_t n = (size_t)f.tellg() / sizeof(uint32_t);
        f.seekg(0);
        sd.offsets.resize(n);
        f.read((char*)sd.offsets.data(), n * sizeof(uint32_t));
    }
    return sd;
}

static void make_batch(
    const StreamData &sd, int64_t start, int B, int T,
    std::vector<int> &hx, std::vector<int> &hy, std::vector<int> &hseg, std::vector<int> &hpos
) {
    int M = B * T;
    hx.resize(M); hy.resize(M); hseg.resize(M); hpos.resize(M);
    for (int r = 0; r < B; ++r) {
        int64_t row_start = start + (int64_t)r * T;
        for (int c = 0; c < T; ++c) {
            int64_t t = row_start + c;
            auto it = std::upper_bound(sd.offsets.begin(), sd.offsets.end(), (uint32_t)t);
            int sg = (int)(it - sd.offsets.begin()) - 1;
            int64_t begin = (int64_t)sd.offsets[sg];
            int idx = r * T + c;
            hx[idx] = (t == begin) ? 0 : (int)sd.tokens[t - 1];
            hy[idx] = (int)sd.tokens[t];
            hseg[idx] = sg;
            hpos[idx] = (int)(t - std::max(begin, row_start));
        }
    }
}

template <typename T>
static void read_bin(const std::string &path, std::vector<T> &buf, size_t expected = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t n = (size_t)f.tellg() / sizeof(T);
    if (expected > 0 && n != expected) {
        fprintf(stderr, "Size mismatch for %s: got %zu expected %zu\n", path.c_str(), n, expected);
        exit(1);
    }
    f.seekg(0);
    buf.resize(n);
    f.read((char*)buf.data(), n * sizeof(T));
}

template <typename T>
static void write_bin(const std::string &path, const T *data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); exit(1); }
    f.write((const char*)data, n * sizeof(T));
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --parity | --train | --eval-dev ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "--parity") {
        // --parity <init.bin> <pe.bin> <B> <T> <steps> <x> <y> <seg> <pos> <out_dir>
        std::string init_p = argv[2], pe_p = argv[3];
        int B = atoi(argv[4]), T = atoi(argv[5]), steps = atoi(argv[6]);
        std::string xp = argv[7], yp = argv[8], sp = argv[9], pp = argv[10], out_dir = argv[11];
        int M = B * T;
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);
        std::vector<int> all_x, all_y, all_seg, all_pos;
        read_bin(xp, all_x, (size_t)steps * M);
        read_bin(yp, all_y, (size_t)steps * M);
        read_bin(sp, all_seg, (size_t)steps * M);
        read_bin(pp, all_pos, (size_t)steps * M);

        TStdEngine eng;
        eng.alloc(B, T);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        int n_save = std::min(M, 64);
        std::vector<double> step_ce(steps, 0.0);
        for (int s = 0; s < steps; ++s) {
            std::vector<int> hx(all_x.begin() + s * M, all_x.begin() + (s + 1) * M);
            std::vector<int> hy(all_y.begin() + s * M, all_y.begin() + (s + 1) * M);
            std::vector<int> hseg(all_seg.begin() + s * M, all_seg.begin() + (s + 1) * M);
            std::vector<int> hpos(all_pos.begin() + s * M, all_pos.begin() + (s + 1) * M);
            eng.upload_tokens(hx, hy, hseg, hpos, B, T);
            eng.forward(B, T);
            if (s == 0) {
                std::vector<float> h_log((size_t)n_save * V);
                CUDA_CHECK(cudaMemcpy(h_log.data(), eng.d_logits, (size_t)n_save * V * sizeof(float), cudaMemcpyDeviceToHost));
                write_bin(out_dir + "/cuda_logits_s1.bin", h_log.data(), h_log.size());
            }
            step_ce[s] = eng.compute_loss_and_bwd(B, T);
            if (s == 0) {
                std::vector<float> h_grads(TOTAL_PARAMS);
                CUDA_CHECK(cudaMemcpy(h_grads.data(), eng.d_grads, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                write_bin(out_dir + "/cuda_grads_s1.bin", h_grads.data(), TOTAL_PARAMS);
            }
            eng.adamw_update(s + 1);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_after(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_after.data(), eng.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(out_dir + "/cuda_params_after.bin", h_after.data(), TOTAL_PARAMS);

        std::ofstream jf(out_dir + "/cuda_parity.json");
        jf << "{\n  \"step_ce\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << step_ce[s];
        jf << "]\n}\n";
        return 0;
    }

    if (cmd == "--train") {
        // --train <init.bin> <pe.bin> <train_prefix> <steps> <seed> <out_w_final.bin> <out_log.json> [save_step1 out_w1.bin ...]
        std::string init_p = argv[2], pe_p = argv[3], train_p = argv[4];
        int steps = atoi(argv[5]);
        int seed = atoi(argv[6]);
        std::string out_w = argv[7], out_log = argv[8];
        std::vector<std::pair<int, std::string>> extra_saves;
        for (int a = 9; a + 1 < argc; a += 2) {
            extra_saves.push_back({atoi(argv[a]), argv[a + 1]});
        }

        const int B = 8, T = 512, M = B * T;
        StreamData sd = load_stream(train_p);
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        TStdEngine eng;
        eng.alloc(B, T);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> hx, hy, hseg, hpos;
        auto t0 = std::chrono::steady_clock::now();
        double last_ce = 0.0, last_gn = 0.0;
        std::vector<std::string> log_entries;

        for (int step = 1; step <= steps; ++step) {
            int64_t start = (int64_t)((step - 1) % 4096) * M;
            make_batch(sd, start, B, T, hx, hy, hseg, hpos);
            eng.upload_tokens(hx, hy, hseg, hpos, B, T);
            eng.forward(B, T);
            double ce = eng.compute_loss_and_bwd(B, T);
            double gn = eng.adamw_update(step);
            last_ce = ce; last_gn = gn;

            for (const auto &sv : extra_saves) {
                if (step == sv.first) {
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<float> h_w(TOTAL_PARAMS);
                    CUDA_CHECK(cudaMemcpy(h_w.data(), eng.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                    write_bin(sv.second, h_w.data(), TOTAL_PARAMS);
                    printf("[T_std_eq] Saved intermediate checkpoint at step %d -> %s\n", step, sv.second.c_str());
                    fflush(stdout);
                }
            }

            if (step == 1 || step % 256 == 0 || step == steps) {
                CUDA_CHECK(cudaDeviceSynchronize());
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tok_s = (double)step * M / std::max(dt, 1e-6);
                printf("[T_std_eq] step=%4d/%d ce_bits=%.4f gn=%.3f dt=%.1fs tok/s=%.0f\n",
                       step, steps, ce, gn, dt, tok_s);
                fflush(stdout);
                char buf[256];
                snprintf(buf, sizeof(buf),
                    "{\"step\": %d, \"ce_bits\": %.6f, \"grad_norm\": %.6f, \"elapsed_s\": %.3f}",
                    step, ce, gn, dt);
                log_entries.push_back(buf);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tok_s = (double)steps * M / std::max(total_s, 1e-6);

        std::vector<float> h_w(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_w.data(), eng.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(out_w, h_w.data(), TOTAL_PARAMS);

        std::ofstream lf(out_log);
        lf << "{\n";
        lf << "  \"arm\": \"t_std_eq\",\n";
        lf << "  \"seed\": " << seed << ",\n";
        lf << "  \"D\": " << D << ", \"H\": " << H << ", \"HD\": " << HD << ", \"L_LAYERS\": " << L_LAYERS << ", \"FFN\": " << FFN << ",\n";
        lf << "  \"total_params\": " << TOTAL_PARAMS << ",\n";
        lf << "  \"steps\": " << steps << ",\n";
        lf << "  \"tokens\": " << (int64_t)steps * M << ",\n";
        lf << "  \"elapsed_s\": " << total_s << ",\n";
        lf << "  \"tok_per_s\": " << tok_s << ",\n";
        lf << "  \"max_alloc_mb\": " << (double)eng.total_alloc_bytes / (1024.0 * 1024.0) << ",\n";
        lf << "  \"final_ce_bits\": " << last_ce << ",\n";
        lf << "  \"final_grad_norm\": " << last_gn << ",\n";
        lf << "  \"checkpoints\": [\n";
        for (size_t i = 0; i < log_entries.size(); ++i) {
            lf << "    " << log_entries[i] << (i + 1 < log_entries.size() ? "," : "") << "\n";
        }
        lf << "  ]\n}\n";
        return 0;
    }

    if (cmd == "--eval-dev") {
        // --eval-dev <w.bin> <pe.bin> <split_prefix> <out_bits.f64>
        std::string w_p = argv[2], pe_p = argv[3], split_p = argv[4], out_p = argv[5];
        StreamData sd = load_stream(split_p);
        size_t N_tok = sd.tokens.size();
        size_t n_docs = sd.offsets.size() - 1;

        std::vector<float> h_w, h_pe;
        read_bin(w_p, h_w, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        struct ChunkSpec { size_t doc_start, chunk_start; int len; };
        std::vector<ChunkSpec> chunks;
        for (size_t d = 0; d < n_docs; ++d) {
            size_t s0 = sd.offsets[d], s1 = sd.offsets[d + 1];
            for (size_t c = s0; c < s1; c += L_MAX) {
                chunks.push_back({s0, c, (int)std::min((size_t)L_MAX, s1 - c)});
            }
        }

        const int BATCH = 8;
        TStdEngine eng;
        eng.alloc(BATCH, L_MAX);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_w.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<double> out_bits(N_tok, 0.0);
        std::vector<double> b_bits((size_t)BATCH * L_MAX);

        for (size_t ci = 0; ci < chunks.size(); ci += BATCH) {
            int B_cur = (int)std::min((size_t)BATCH, chunks.size() - ci);
            int M = B_cur * L_MAX;
            std::vector<int> hx(M, 0), hy(M, 1), hseg(M, 0), hpos(M, 0);
            for (int r = 0; r < B_cur; ++r) {
                const auto &ck = chunks[ci + r];
                for (int t = 0; t < L_MAX; ++t) {
                    int idx = r * L_MAX + t;
                    if (t < ck.len) {
                        size_t g = ck.chunk_start + t;
                        hx[idx] = (g == ck.doc_start) ? 0 : (int)sd.tokens[g - 1];
                        hy[idx] = (int)sd.tokens[g];
                        hseg[idx] = r;
                        hpos[idx] = t;
                    } else {
                        hx[idx] = 0; hy[idx] = 1; hseg[idx] = r + 100000 + t; hpos[idx] = 0;
                    }
                }
            }
            eng.upload_tokens(hx, hy, hseg, hpos, B_cur, L_MAX);
            eng.forward(B_cur, L_MAX);
            ce_fwd_bwd_bits_kernel<<<M, 256>>>(eng.d_logits, eng.d_y, nullptr, eng.d_loss_bits, M, 0.0f);
            CUDA_CHECK(cudaMemcpy(b_bits.data(), eng.d_loss_bits, (size_t)M * sizeof(double), cudaMemcpyDeviceToHost));
            for (int r = 0; r < B_cur; ++r) {
                const auto &ck = chunks[ci + r];
                for (int t = 0; t < ck.len; ++t) {
                    out_bits[ck.chunk_start + t] = b_bits[r * L_MAX + t];
                }
            }
        }
        write_bin(out_p, out_bits.data(), out_bits.size());
        return 0;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
