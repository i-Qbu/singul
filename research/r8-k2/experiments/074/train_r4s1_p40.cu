// Natural-074: Tesla P40 C++20/CUDA + cuBLAS Trainer for Model R4-stage1
// Stochastic mixed-depth past KV adaptation during training (Consultation 070 Q3 stage 1)
// Architecture: Identical to R3 (1 bottom + 2 shared recursive layers x 1..4 loops + step_emb,
//               ramped exit weights [0.10, 0.15, 0.25, 0.50], 3,412,480 params)
// Training-only change:
//   - Each position j draws publication depth m_j in {1,2,3,4} with probs [0.30, 0.45, 0.20, 0.05] (mean 2.0)
//   - At shared layer u, loop k in {0,1,2,3}:
//     * Past j < t reads KV[j, min(k, m_j - 1)]
//     * Self diagonal j = t ALWAYS reads loop k's own KV[t, k]
//     * Future j > t and cross-segment positions are strictly masked
//     * Backprop routes past dK/dV accurately back to min(k, m_j - 1)
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 train_r4s1_p40.cu -lcublas -o train_r4s1_p40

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

static constexpr int D = 256;
static constexpr int V = 4096;
static constexpr int L_MAX = 512;
static constexpr int H = 4;
static constexpr int HD = D / H;  // 64
static constexpr int FFN = 4 * D; // 1024
static constexpr int N_BOT = 1;
static constexpr int N_UP = 2;
static constexpr int N_LOOP = 4;
static constexpr int N_BLK = N_BOT + N_UP;            // 3
static constexpr int N_SLOTS = N_BOT + N_LOOP * N_UP; // 9
static constexpr int TOTAL_PARAMS = 3412480;

__device__ __constant__ float D_EXIT_W[4] = {0.10f, 0.15f, 0.25f, 0.50f};
static constexpr double H_EXIT_W[4] = {0.10, 0.15, 0.25, 0.50};

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while (0)

// ---------------- Deterministic splitmix64 publication-depth sampler ----------------
static void sample_pub_depths(uint64_t seed, uint64_t step, int n, std::vector<int> &out, uint64_t counts[4]) {
    out.resize(n);
    for (int i = 0; i < n; ++i) {
        uint64_t key = seed * 0x9E3779B97F4A7C15ULL
                     + step * 0xBF58476D1CE4E5B9ULL
                     + (uint64_t)i * 0x94D049BB133111EBULL;
        uint64_t z = key + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        double u = (double)(z >> 11) * (1.0 / (double)(1ULL << 53));
        int m = 1;
        if (u >= 0.95) m = 4;
        else if (u >= 0.75) m = 3;
        else if (u >= 0.30) m = 2;
        out[i] = m;
        if (counts) counts[m - 1]++;
    }
}

// ---------------- Parameter Offsets ----------------
struct BlockPtrs {
    float *ln_w, *ln_b;
    float *q_w, *k_w, *v_w, *o_w;
    float *ff_ln_w, *ff_ln_b;
    float *ff1_w, *ff2_w;
};

struct ModelPtrs {
    float *emb_w;
    BlockPtrs blk[N_BLK]; // 0 bottom, 1..2 shared
    float *step_emb;      // (N_LOOP, D)
    float *out_w, *out_b;
};

static ModelPtrs map_params(float *base) {
    ModelPtrs p{};
    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        float *ptr = base + off;
        off += n;
        return ptr;
    };
    p.step_emb = take((size_t)N_LOOP * D);
    p.emb_w = take((size_t)V * D);
    for (int i = 0; i < N_BLK; ++i) {
        p.blk[i].ln_w    = take(D);
        p.blk[i].ln_b    = take(D);
        p.blk[i].q_w     = take((size_t)D * D);
        p.blk[i].k_w     = take((size_t)D * D);
        p.blk[i].v_w     = take((size_t)D * D);
        p.blk[i].o_w     = take((size_t)D * D);
        p.blk[i].ff_ln_w = take(D);
        p.blk[i].ff_ln_b = take(D);
        p.blk[i].ff1_w   = take((size_t)FFN * D);
        p.blk[i].ff2_w   = take((size_t)D * FFN);
    }
    p.out_w = take(D);
    p.out_b = take(D);
    if (off != TOTAL_PARAMS) {
        fprintf(stderr, "Param layout mismatch: %zu != %d\n", off, TOTAL_PARAMS);
        exit(1);
    }
    return p;
}

// ---------------- CUDA Kernels ----------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void emb_pe_fwd_kernel(
    const int *__restrict__ x,
    const int *__restrict__ pos,
    const float *__restrict__ emb,
    const float *__restrict__ pe,
    float *__restrict__ out,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    out[idx] = emb[x[m] * D + d] + pe[pos[m] * D + d];
}

__global__ void emb_bwd_kernel(
    const int *__restrict__ x,
    const float *__restrict__ dz,
    float *__restrict__ d_emb,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    atomicAdd(&d_emb[x[m] * D + d], dz[idx]);
}

__global__ void add_step_emb_fwd_kernel(
    const float *__restrict__ z,
    const float *__restrict__ step_emb_k,
    float *__restrict__ out,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    out[idx] = z[idx] + step_emb_k[idx % D];
}

__global__ void step_emb_bwd_kernel(
    const float *__restrict__ dz,
    float *__restrict__ d_step_emb_k,
    int M
) {
    int d = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) acc += dz[m * D + d];
    __shared__ float smem[8];
    float r = warp_reduce_sum(acc);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = r;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) d_step_emb_k[d] += v;
    }
}

__global__ void layernorm_fwd_kernel(
    const float *__restrict__ x,
    const float *__restrict__ w,
    const float *__restrict__ b,
    float *__restrict__ y,
    float *__restrict__ mean_out,
    float *__restrict__ rstd_out,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x;
    float xv = x[m * D + d];

    __shared__ float smem[8];
    float s = warp_reduce_sum(xv);
    int lane = d & 31;
    int wid = d >> 5;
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

    float diff = xv - mean;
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

    if (d == 0) {
        mean_out[m] = mean;
        rstd_out[m] = rstd;
    }
    y[m * D + d] = (diff * rstd) * w[d] + b[d];
}

__global__ void layernorm_bwd_dx_kernel(
    const float *__restrict__ dy,
    const float *__restrict__ x,
    const float *__restrict__ w,
    const float *__restrict__ mean_in,
    const float *__restrict__ rstd_in,
    float *__restrict__ dx,
    int M,
    int accum
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x;
    float mean = mean_in[m];
    float rstd = rstd_in[m];
    float xhat = (x[m * D + d] - mean) * rstd;
    float dyw = dy[m * D + d] * w[d];

    __shared__ float s1[8], s2[8];
    float v1 = warp_reduce_sum(dyw);
    float v2 = warp_reduce_sum(dyw * xhat);
    int lane = d & 31;
    int wid = d >> 5;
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
    float dx_val = rstd * (dyw - s1[0] - xhat * s2[0]);
    if (accum) dx[m * D + d] += dx_val;
    else       dx[m * D + d] = dx_val;
}

__global__ void layernorm_bwd_dwdb_kernel(
    const float *__restrict__ dy,
    const float *__restrict__ x,
    const float *__restrict__ mean_in,
    const float *__restrict__ rstd_in,
    float *__restrict__ dw,
    float *__restrict__ db,
    int M
) {
    int d = blockIdx.x;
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
    int lane = tid & 31;
    int wid = tid >> 5;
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
    int d = idx % HD;
    int rem = idx / HD;
    int h = rem % H;
    rem /= H;
    int t = rem % T;
    int b = rem / T;
    out[(((b * H + h) * T + t) * HD) + d] = in[idx];
}

__global__ void merge_heads_kernel(const float *__restrict__ in, float *__restrict__ out, int B, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % HD;
    int rem = idx / HD;
    int h = rem % H;
    rem /= H;
    int t = rem % T;
    int b = rem / T;
    out[idx] = in[(((b * H + h) * T + t) * HD) + d];
}

// ---------------- R4-stage1 Mixed-Depth Past KV Kernels ----------------

__global__ void build_pub_kv_kernel(
    const float *__restrict__ K_own,
    const float *__restrict__ V_own,
    const float *__restrict__ K_prev,
    const float *__restrict__ V_prev,
    const int *__restrict__ pub_m,
    float *__restrict__ K_pub,
    float *__restrict__ V_pub,
    int B, int T, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T * HD;
    if (idx >= total) return;
    int rem = idx / HD;
    int t = rem % T;
    int bh = rem / T;
    int b = bh / H;
    int m = pub_m[b * T + t];
    if (m > k) {
        K_pub[idx] = K_own[idx];
        V_pub[idx] = V_own[idx];
    } else {
        K_pub[idx] = K_prev[idx];
        V_pub[idx] = V_prev[idx];
    }
}

__global__ void fix_diag_score_kernel(
    const float *__restrict__ Q,
    const float *__restrict__ K_own,
    const int *__restrict__ pub_m,
    float *__restrict__ S,
    float scale,
    int B, int T, int k
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. B*H*T - 1
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    if (pub_m[b * T + t] > k) return;
    const float *q_ptr = Q + (size_t)row * HD;
    const float *k_ptr = K_own + (size_t)row * HD;
    float dot = 0.0f;
    for (int d = 0; d < HD; ++d) dot += q_ptr[d] * k_ptr[d];
    S[(size_t)row * T + t] = dot * scale;
}

__global__ void fix_diag_attn_out_kernel(
    const float *__restrict__ P,
    const float *__restrict__ V_own,
    const float *__restrict__ V_pub,
    const int *__restrict__ pub_m,
    float *__restrict__ A,
    int B, int T, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H * T * HD) return;
    int row = idx / HD;
    int t = row % T;
    int b = (row / T) / H;
    if (pub_m[b * T + t] > k) return;
    float p_tt = P[(size_t)row * T + t];
    A[idx] += p_tt * (V_own[idx] - V_pub[idx]);
}

__global__ void fix_diag_dP_kernel(
    const float *__restrict__ dA,
    const float *__restrict__ V_own,
    const int *__restrict__ pub_m,
    float *__restrict__ dP,
    int B, int T, int k
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int b = (row / T) / H;
    if (pub_m[b * T + t] > k) return;
    const float *da_ptr = dA + (size_t)row * HD;
    const float *v_ptr  = V_own + (size_t)row * HD;
    float dot = 0.0f;
    for (int d = 0; d < HD; ++d) dot += da_ptr[d] * v_ptr[d];
    dP[(size_t)row * T + t] = dot;
}

__global__ void fix_diag_dQ_kernel(
    const float *__restrict__ dS,
    const float *__restrict__ K_own,
    const float *__restrict__ K_pub,
    const int *__restrict__ pub_m,
    float *__restrict__ dQ,
    float scale,
    int B, int T, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H * T * HD) return;
    int row = idx / HD;
    int t = row % T;
    int b = (row / T) / H;
    if (pub_m[b * T + t] > k) return;
    float ds_tt = dS[(size_t)row * T + t];
    dQ[idx] += scale * ds_tt * (K_own[idx] - K_pub[idx]);
}

__global__ void route_dKV_kernel(
    const float *__restrict__ P,
    const float *__restrict__ dS,
    const float *__restrict__ Q,
    const float *__restrict__ dA,
    const int *__restrict__ pub_m,
    float *__restrict__ dK_all,
    float *__restrict__ dV_all,
    float *__restrict__ dK_acc0, float *__restrict__ dK_acc1, float *__restrict__ dK_acc2, float *__restrict__ dK_acc3,
    float *__restrict__ dV_acc0, float *__restrict__ dV_acc1, float *__restrict__ dV_acc2, float *__restrict__ dV_acc3,
    float scale,
    int B, int T, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H * T * HD) return;
    int row = idx / HD;
    int t = row % T;
    int b = (row / T) / H;
    int r = pub_m[b * T + t] - 1; // 0..3

    float *dK_accs[4] = {dK_acc0, dK_acc1, dK_acc2, dK_acc3};
    float *dV_accs[4] = {dV_acc0, dV_acc1, dV_acc2, dV_acc3};

    if (r >= k) {
        // This position published loop k's KV (or stopped at k): collect gradients from upper loops k' > k
        dK_all[idx] += dK_accs[k][idx];
        dV_all[idx] += dV_accs[k][idx];
    } else {
        // r < k: self-diagonal stays at loop k; off-diagonal (past j < t') routes back to loop r
        float p_tt  = P[(size_t)row * T + t];
        float ds_tt = dS[(size_t)row * T + t];
        float dV_self = p_tt * dA[idx];
        float dK_self = scale * ds_tt * Q[idx];
        dK_accs[r][idx] += (dK_all[idx] - dK_self);
        dV_accs[r][idx] += (dV_all[idx] - dV_self);
        dK_all[idx] = dK_self;
        dV_all[idx] = dV_self;
    }
}

__global__ void masked_softmax_fwd_kernel(
    const float *__restrict__ S,
    const int *__restrict__ seg,
    float *__restrict__ P,
    int B, int T
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int seg_t = seg[b * T + t];
    const float *S_row = S + (size_t)row * T;
    float *P_row = P + (size_t)row * T;

    int tid = threadIdx.x;
    float local_max = -1e30f;
    for (int s = tid; s < T; s += blockDim.x) {
        if (s <= t && seg[b * T + s] == seg_t) {
            local_max = fmaxf(local_max, S_row[s]);
        }
    }
    __shared__ float smem[8];
    float wm = warp_reduce_max(local_max);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float max_val = smem[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int s = tid; s < T; s += blockDim.x) {
        if (s <= t && seg[b * T + s] == seg_t) {
            float e = expf(S_row[s] - max_val);
            P_row[s] = e;
            local_sum += e;
        } else {
            P_row[s] = 0.0f;
        }
    }
    float ws = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = 1.0f / v;
    }
    __syncthreads();
    float inv_sum = smem[0];
    for (int s = tid; s < T; s += blockDim.x) {
        P_row[s] *= inv_sum;
    }
}

__global__ void masked_softmax_bwd_kernel(
    const float *__restrict__ P,
    const float *__restrict__ dP,
    float *__restrict__ dS,
    int B, int T
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    const float *P_row = P + (size_t)row * T;
    const float *dP_row = dP + (size_t)row * T;
    float *dS_row = dS + (size_t)row * T;

    int tid = threadIdx.x;
    float local_dot = 0.0f;
    for (int s = tid; s < T; s += blockDim.x) local_dot += P_row[s] * dP_row[s];
    __shared__ float smem[8];
    float wd = warp_reduce_sum(local_dot);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = wd;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float dot = smem[0];
    for (int s = tid; s < T; s += blockDim.x) {
        dS_row[s] = P_row[s] * (dP_row[s] - dot);
    }
}

__global__ void add_kernel(const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = a[idx] + b[idx];
}

__global__ void gelu_fwd_kernel(const float *__restrict__ x, float *__restrict__ y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = x[idx];
    y[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

__global__ void gelu_bwd_kernel(const float *__restrict__ dy, const float *__restrict__ x, float *__restrict__ dx, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = x[idx];
    float cdf = 0.5f * (1.0f + erff(v * 0.70710678118654752440f));
    float pdf = 0.39894228040143267794f * expf(-0.5f * v * v);
    dx[idx] = dy[idx] * (cdf + v * pdf);
}

__global__ void ce_softmax_train_kernel(
    float *__restrict__ logits,
    const int *__restrict__ target,
    double *__restrict__ exit_loss_sum,
    int M,
    int write_grad
) {
    int row = blockIdx.x; // 0 .. 4*M - 1
    int k = row / M;
    int m = row % M;
    float *row_ptr = logits + (size_t)row * V;
    int y = target[m];
    int tid = threadIdx.x;

    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) lmax = fmaxf(lmax, row_ptr[v]);
    __shared__ float smem[8];
    float wm = warp_reduce_max(lmax);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) smem[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 8) ? smem[lane] : -1e30f;
        val = warp_reduce_max(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float max_val = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) lsum += expf(row_ptr[v] - max_val);
    float ws = warp_reduce_sum(lsum);
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float sum_e = smem[0];

    if (tid == 0) {
        double loss_val = -((double)row_ptr[y] - (double)max_val - log((double)sum_e));
        atomicAdd(&exit_loss_sum[k], loss_val);
    }
    if (write_grad) {
        float inv_sum = 1.0f / sum_e;
        float scale_g = D_EXIT_W[k] / (float)M;
        for (int v = tid; v < V; v += blockDim.x) {
            float p = expf(row_ptr[v] - max_val) * inv_sum;
            row_ptr[v] = (p - (v == y ? 1.0f : 0.0f)) * scale_g;
        }
    }
}

__global__ void grad_norm_sq_kernel(
    const float *__restrict__ g,
    double *__restrict__ block_out,
    int *__restrict__ nonfinite_flag,
    int N
) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    double acc = 0.0;
    int bad = 0;
    for (int i = idx; i < N; i += stride) {
        float v = g[i];
        if (!isfinite(v)) bad = 1;
        acc += (double)v * (double)v;
    }
    if (bad) atomicExch(nonfinite_flag, 1);

    __shared__ double dsmem[8];
    double ws = warp_reduce_sum_d(acc);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) dsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double val = (lane < 8) ? dsmem[lane] : 0.0;
        val = warp_reduce_sum_d(val);
        if (lane == 0) block_out[blockIdx.x] = val;
    }
}

__global__ void adamw_step_kernel(
    float *__restrict__ p,
    const float *__restrict__ g,
    float *__restrict__ m,
    float *__restrict__ v,
    float clip_coef,
    float lr, float beta1, float beta2, float eps, float wd,
    float inv_bc1, float inv_bc2,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float gi = g[i] * clip_coef;
    float pi = p[i] * (1.0f - lr * wd);
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] = pi - lr * (mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps);
}

// ---------------- cuBLAS Linear Helpers ----------------
static void linear_fwd(cublasHandle_t h, const float *X, const float *W, float *Y, int M, int N, int K, float beta = 0.0f) {
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, X, K, &beta, Y, N));
}

static void linear_bwd_dx(cublasHandle_t h, const float *dY, const float *W, float *dX, int M, int N, int K, float beta = 0.0f) {
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, W, K, dY, N, &beta, dX, K));
}

static void linear_bwd_dw(cublasHandle_t h, const float *dY, const float *X, float *dW, int M, int N, int K) {
    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, X, K, dY, N, &beta, dW, K));
}

// ---------------- Workspace & Activation Buffers ----------------
struct BlockActs {
    float *z_in;       // (M, D)
    float *ln_mean;    // (M)
    float *ln_rstd;    // (M)
    float *h;          // (M, D)
    float *Q;          // (B, H, T, HD)
    float *K;          // (B, H, T, HD) own K for this slot
    float *V;          // (B, H, T, HD) own V for this slot
    float *P;          // (B, H, T, T)
    float *A_merged;   // (M, D)
    float *y;          // (M, D)
    float *ff_mean;    // (M)
    float *ff_rstd;    // (M)
    float *ff_h;       // (M, D)
    float *ff_u;       // (M, FFN)
    float *ff_g;       // (M, FFN)
};

struct Trainer {
    cublasHandle_t cublas;
    int max_B, max_T, max_M;

    float *d_params, *d_grads, *d_m, *d_v;
    float *d_pe;
    ModelPtrs W, dW;

    int *d_x, *d_y, *d_seg, *d_pos, *d_pub_m;

    BlockActs acts[N_SLOTS];

    // Mixed-depth past KV buffers for shared layers (u in 0..1, k in 0..3)
    // Note: for k==0, K_pub[u][0] == acts[slot(0,u)].K, so we allocate for k=1..3 (or all 4 for simplicity).
    float *d_K_pub[N_UP][N_LOOP];
    float *d_V_pub[N_UP][N_LOOP];
    // Backprop accumulators for past KV gradients routed back to loop r < k
    float *d_dK_acc[N_UP][N_LOOP];
    float *d_dV_acc[N_UP][N_LOOP];

    float *d_exit_z[N_LOOP];
    float *d_exit_mean[N_LOOP], *d_exit_rstd[N_LOOP];
    float *d_exit_state[N_LOOP];
    float *d_logits;

    float *d_tmp_MD1, *d_tmp_MD2, *d_tmp_MD3;
    float *d_tmp_MFFN;
    float *d_tmp_S;
    float *d_tmp_A;
    float *d_dz, *d_dy_buf;
    float *d_dQ, *d_dK, *d_dV;

    double *d_exit_loss_sum;
    double *d_norm_blocks;
    int *d_nonfinite;

    void alloc(int B, int T) {
        max_B = B; max_T = T; max_M = B * T;
        CUBLAS_CHECK(cublasCreate(&cublas));

        CUDA_CHECK(cudaMalloc(&d_params, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grads,  (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_m,      (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v,      (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_m, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pe, (size_t)L_MAX * D * sizeof(float)));

        W  = map_params(d_params);
        dW = map_params(d_grads);

        CUDA_CHECK(cudaMalloc(&d_x,     (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_y,     (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_seg,   (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos,   (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pub_m, (size_t)max_M * sizeof(int)));

        size_t sz_MD = (size_t)max_M * D * sizeof(float);
        size_t sz_M  = (size_t)max_M * sizeof(float);
        size_t sz_MFFN = (size_t)max_M * FFN * sizeof(float);
        size_t sz_P  = (size_t)max_B * H * max_T * max_T * sizeof(float);

        for (int s = 0; s < N_SLOTS; ++s) {
            CUDA_CHECK(cudaMalloc(&acts[s].z_in, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].ln_mean, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].ln_rstd, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].h, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].Q, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].K, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].V, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].P, sz_P));
            CUDA_CHECK(cudaMalloc(&acts[s].A_merged, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].y, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_mean, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_rstd, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_h, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_u, sz_MFFN));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_g, sz_MFFN));
        }
        for (int u = 0; u < N_UP; ++u) {
            for (int k = 0; k < N_LOOP; ++k) {
                CUDA_CHECK(cudaMalloc(&d_K_pub[u][k], sz_MD));
                CUDA_CHECK(cudaMalloc(&d_V_pub[u][k], sz_MD));
                CUDA_CHECK(cudaMalloc(&d_dK_acc[u][k], sz_MD));
                CUDA_CHECK(cudaMalloc(&d_dV_acc[u][k], sz_MD));
            }
        }
        for (int k = 0; k < N_LOOP; ++k) {
            CUDA_CHECK(cudaMalloc(&d_exit_z[k], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_exit_mean[k], sz_M));
            CUDA_CHECK(cudaMalloc(&d_exit_rstd[k], sz_M));
            CUDA_CHECK(cudaMalloc(&d_exit_state[k], sz_MD));
        }
        CUDA_CHECK(cudaMalloc(&d_logits, (size_t)N_LOOP * max_M * V * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_tmp_MD1, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MD2, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MD3, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MFFN, sz_MFFN));
        CUDA_CHECK(cudaMalloc(&d_tmp_S, sz_P));
        CUDA_CHECK(cudaMalloc(&d_tmp_A, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dz, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dy_buf, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dQ, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dK, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dV, sz_MD));

        CUDA_CHECK(cudaMalloc(&d_exit_loss_sum, 4 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_norm_blocks, 256 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_nonfinite, sizeof(int)));
    }

    // is_shared: false for bottom block (standard KV), true for shared block (mixed past KV)
    void block_fwd(int blk_id, int slot, const float *z_in, float *z_out, int B, int T, bool is_shared, int u, int k) {
        int M = B * T;
        BlockPtrs &bp = W.blk[blk_id];
        BlockActs &ac = acts[slot];

        CUDA_CHECK(cudaMemcpy(ac.z_in, z_in, (size_t)M * D * sizeof(float), cudaMemcpyDeviceToDevice));
        layernorm_fwd_kernel<<<M, 256>>>(ac.z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);

        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        linear_fwd(cublas, ac.h, bp.q_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.Q, B, T);

        linear_fwd(cublas, ac.h, bp.k_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.K, B, T);

        linear_fwd(cublas, ac.h, bp.v_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.V, B, T);

        const float *K_use = ac.K;
        const float *V_use = ac.V;
        if (is_shared) {
            if (k == 0) {
                CUDA_CHECK(cudaMemcpy(d_K_pub[u][0], ac.K, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_V_pub[u][0], ac.V, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
            } else {
                build_pub_kv_kernel<<<g_MD, 256>>>(
                    ac.K, ac.V, d_K_pub[u][k - 1], d_V_pub[u][k - 1],
                    d_pub_m, d_K_pub[u][k], d_V_pub[u][k], B, T, k);
            }
            K_use = d_K_pub[u][k];
            V_use = d_V_pub[u][k];
        }

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &scale,
            K_use, HD, (long long)T * HD,
            ac.Q,  HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));

        if (is_shared && k > 0) {
            int g_row = (B * H * T + 255) / 256;
            fix_diag_score_kernel<<<g_row, 256>>>(ac.Q, ac.K, d_pub_m, d_tmp_S, scale, B, T, k);
        }

        masked_softmax_fwd_kernel<<<B * H * T, 256>>>(d_tmp_S, d_seg, ac.P, B, T);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HD, T, T, &one,
            V_use, HD, (long long)T * HD,
            ac.P,  T,  (long long)T * T,
            &zero, d_tmp_A, HD, (long long)T * HD, B * H));

        if (is_shared && k > 0) {
            fix_diag_attn_out_kernel<<<g_MD, 256>>>(ac.P, ac.V, V_use, d_pub_m, d_tmp_A, B, T, k);
        }

        merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, ac.A_merged, B, T);
        linear_fwd(cublas, ac.A_merged, bp.o_w, d_tmp_MD1, M, D, D);
        add_kernel<<<g_MD, 256>>>(ac.z_in, d_tmp_MD1, ac.y, n_MD);

        layernorm_fwd_kernel<<<M, 256>>>(ac.y, bp.ff_ln_w, bp.ff_ln_b, ac.ff_h, ac.ff_mean, ac.ff_rstd, M);
        linear_fwd(cublas, ac.ff_h, bp.ff1_w, ac.ff_u, M, FFN, D);
        int n_MFFN = M * FFN;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(ac.ff_u, ac.ff_g, n_MFFN);
        linear_fwd(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, FFN);
        add_kernel<<<g_MD, 256>>>(ac.y, d_tmp_MD1, z_out, n_MD);
    }

    void forward(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, M);
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;

        for (int i = 0; i < N_BOT; ++i) {
            block_fwd(i, i, cur_z, nxt_z, B, T, false, 0, 0);
            std::swap(cur_z, nxt_z);
        }

        for (int k = 0; k < N_LOOP; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(cur_z, W.step_emb + k * D, nxt_z, M);
            std::swap(cur_z, nxt_z);
            for (int u = 0; u < N_UP; ++u) {
                block_fwd(N_BOT + u, N_BOT + k * N_UP + u, cur_z, nxt_z, B, T, true, u, k);
                std::swap(cur_z, nxt_z);
            }
            CUDA_CHECK(cudaMemcpy(d_exit_z[k], cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
            layernorm_fwd_kernel<<<M, 256>>>(d_exit_z[k], W.out_w, W.out_b, d_exit_state[k], d_exit_mean[k], d_exit_rstd[k], M);
            linear_fwd(cublas, d_exit_state[k], W.emb_w, d_logits + (size_t)k * M * V, M, V, D);
        }
    }

    void block_bwd(int blk_id, int slot, int B, int T, bool is_shared, int u, int k) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int n_MFFN = M * FFN;
        BlockPtrs &bp  = W.blk[blk_id];
        BlockPtrs &dbp = dW.blk[blk_id];
        BlockActs &ac  = acts[slot];

        CUDA_CHECK(cudaMemcpy(d_dy_buf, d_dz, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));

        linear_bwd_dw(cublas, d_dz, ac.ff_g, dbp.ff2_w, M, D, FFN);
        linear_bwd_dx(cublas, d_dz, bp.ff2_w, d_tmp_MFFN, M, D, FFN, 0.0f);

        gelu_bwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(d_tmp_MFFN, ac.ff_u, d_tmp_MFFN, n_MFFN);

        linear_bwd_dw(cublas, d_tmp_MFFN, ac.ff_h, dbp.ff1_w, M, FFN, D);
        linear_bwd_dx(cublas, d_tmp_MFFN, bp.ff1_w, d_tmp_MD1, M, FFN, D, 0.0f);

        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, ac.y, ac.ff_mean, ac.ff_rstd, dbp.ff_ln_w, dbp.ff_ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, ac.y, bp.ff_ln_w, ac.ff_mean, ac.ff_rstd, d_dy_buf, M, 1);

        CUDA_CHECK(cudaMemcpy(d_dz, d_dy_buf, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));

        linear_bwd_dw(cublas, d_dy_buf, ac.A_merged, dbp.o_w, M, D, D);
        linear_bwd_dx(cublas, d_dy_buf, bp.o_w, d_tmp_MD1, M, D, D, 0.0f);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_A, B, T);

        const float *K_use = is_shared ? d_K_pub[u][k] : ac.K;
        const float *V_use = is_shared ? d_V_pub[u][k] : ac.V;

        float one = 1.0f, zero = 0.0f;
        float scale = 1.0f / sqrtf((float)HD);

        // dV_all = P^T @ dA
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            HD, T, T, &one,
            d_tmp_A, HD, (long long)T * HD,
            ac.P,    T,  (long long)T * T,
            &zero, d_dV, HD, (long long)T * HD, B * H));

        // dP = dA @ V_use^T, then fix diagonal with V_own
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &one,
            V_use,   HD, (long long)T * HD,
            d_tmp_A, HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));

        if (is_shared && k > 0) {
            int g_row = (B * H * T + 255) / 256;
            fix_diag_dP_kernel<<<g_row, 256>>>(d_tmp_A, ac.V, d_pub_m, d_tmp_S, B, T, k);
        }

        // dS = masked_softmax_bwd(P, dP)
        masked_softmax_bwd_kernel<<<B * H * T, 256>>>(ac.P, d_tmp_S, d_tmp_S, B, T);

        // dQ = scale * dS @ K_use + diagonal correction
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HD, T, T, &scale,
            K_use,   HD, (long long)T * HD,
            d_tmp_S, T,  (long long)T * T,
            &zero, d_dQ, HD, (long long)T * HD, B * H));

        if (is_shared && k > 0) {
            fix_diag_dQ_kernel<<<g_MD, 256>>>(d_tmp_S, ac.K, K_use, d_pub_m, d_dQ, scale, B, T, k);
        }

        // dK_all = scale * dS^T @ Q
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            HD, T, T, &scale,
            ac.Q,    HD, (long long)T * HD,
            d_tmp_S, T,  (long long)T * T,
            &zero, d_dK, HD, (long long)T * HD, B * H));

        if (is_shared) {
            route_dKV_kernel<<<g_MD, 256>>>(
                ac.P, d_tmp_S, ac.Q, d_tmp_A, d_pub_m,
                d_dK, d_dV,
                d_dK_acc[u][0], d_dK_acc[u][1], d_dK_acc[u][2], d_dK_acc[u][3],
                d_dV_acc[u][0], d_dV_acc[u][1], d_dV_acc[u][2], d_dV_acc[u][3],
                scale, B, T, k);
        }

        merge_heads_kernel<<<g_MD, 256>>>(d_dQ, d_tmp_MD1, B, T);
        linear_bwd_dw(cublas, d_tmp_MD1, ac.h, dbp.q_w, M, D, D);
        linear_bwd_dx(cublas, d_tmp_MD1, bp.q_w, d_tmp_MD2, M, D, D, 0.0f);

        merge_heads_kernel<<<g_MD, 256>>>(d_dK, d_tmp_MD1, B, T);
        linear_bwd_dw(cublas, d_tmp_MD1, ac.h, dbp.k_w, M, D, D);
        linear_bwd_dx(cublas, d_tmp_MD1, bp.k_w, d_tmp_MD2, M, D, D, 1.0f);

        merge_heads_kernel<<<g_MD, 256>>>(d_dV, d_tmp_MD1, B, T);
        linear_bwd_dw(cublas, d_tmp_MD1, ac.h, dbp.v_w, M, D, D);
        linear_bwd_dx(cublas, d_tmp_MD1, bp.v_w, d_tmp_MD2, M, D, D, 1.0f);

        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD2, ac.z_in, ac.ln_mean, ac.ln_rstd, dbp.ln_w, dbp.ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD2, ac.z_in, bp.ln_w, ac.ln_mean, ac.ln_rstd, d_dz, M, 1);
    }

    void backward(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        CUDA_CHECK(cudaMemset(d_grads, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dz, 0, (size_t)n_MD * sizeof(float)));
        for (int u = 0; u < N_UP; ++u) {
            for (int k = 0; k < N_LOOP; ++k) {
                CUDA_CHECK(cudaMemset(d_dK_acc[u][k], 0, (size_t)n_MD * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_dV_acc[u][k], 0, (size_t)n_MD * sizeof(float)));
            }
        }

        for (int k = N_LOOP - 1; k >= 0; --k) {
            float *d_log_k = d_logits + (size_t)k * M * V;
            linear_bwd_dw(cublas, d_log_k, d_exit_state[k], dW.emb_w, M, V, D);
            linear_bwd_dx(cublas, d_log_k, W.emb_w, d_tmp_MD1, M, V, D, 0.0f);

            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_exit_z[k], d_exit_mean[k], d_exit_rstd[k], dW.out_w, dW.out_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_exit_z[k], W.out_w, d_exit_mean[k], d_exit_rstd[k], d_dz, M, 1);

            for (int u = N_UP - 1; u >= 0; --u) {
                block_bwd(N_BOT + u, N_BOT + k * N_UP + u, B, T, true, u, k);
            }
            step_emb_bwd_kernel<<<D, 256>>>(d_dz, dW.step_emb + k * D, M);
        }

        for (int i = N_BOT - 1; i >= 0; --i) {
            block_bwd(i, i, B, T, false, 0, 0);
        }

        emb_bwd_kernel<<<g_MD, 256>>>(d_x, d_dz, dW.emb_w, M);
    }

    void compute_loss(int B, int T, double exit_losses[4], bool write_grad) {
        int M = B * T;
        CUDA_CHECK(cudaMemset(d_exit_loss_sum, 0, 4 * sizeof(double)));
        ce_softmax_train_kernel<<<4 * M, 256>>>(d_logits, d_y, d_exit_loss_sum, M, write_grad ? 1 : 0);
        double h_sum[4];
        CUDA_CHECK(cudaMemcpy(h_sum, d_exit_loss_sum, 4 * sizeof(double), cudaMemcpyDeviceToHost));
        for (int k = 0; k < 4; ++k) exit_losses[k] = h_sum[k] / (double)M;
    }

    double adamw_update(int step_num, float lr = 0.0003f, float wd = 0.01f) {
        CUDA_CHECK(cudaMemset(d_nonfinite, 0, sizeof(int)));
        grad_norm_sq_kernel<<<256, 256>>>(d_grads, d_norm_blocks, d_nonfinite, TOTAL_PARAMS);
        double h_blocks[256];
        int h_bad = 0;
        CUDA_CHECK(cudaMemcpy(h_blocks, d_norm_blocks, 256 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_bad, d_nonfinite, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_bad) {
            fprintf(stderr, "ERROR: Non-finite gradient detected at step %d!\n", step_num);
            exit(2);
        }
        double sum_sq = 0.0;
        for (int i = 0; i < 256; ++i) sum_sq += h_blocks[i];
        double total_norm = sqrt(sum_sq);
        if (!std::isfinite(total_norm)) {
            fprintf(stderr, "ERROR: Non-finite total_norm at step %d!\n", step_num);
            exit(2);
        }
        float clip_coef = (float)(1.0 / (total_norm + 1e-6));
        if (clip_coef > 1.0f) clip_coef = 1.0f;

        float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        float inv_bc1 = (float)(1.0 / (1.0 - pow((double)beta1, (double)step_num)));
        float inv_bc2 = (float)(1.0 / (1.0 - pow((double)beta2, (double)step_num)));

        int blocks = (TOTAL_PARAMS + 255) / 256;
        adamw_step_kernel<<<blocks, 256>>>(
            d_params, d_grads, d_m, d_v,
            clip_coef, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, TOTAL_PARAMS);
        return total_norm;
    }
};

// ---------------- Data Loading & Batching ----------------
struct StreamData {
    std::vector<uint16_t> tokens;
    std::vector<uint32_t> offsets;
};

static StreamData load_stream(const std::string &prefix) {
    if (prefix.find("sealed_test") != std::string::npos) {
        fprintf(stderr, "FORBIDDEN: sealed_test access blocked!\n");
        exit(2);
    }
    StreamData sd;
    {
        std::ifstream f(prefix + ".u16", std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open %s.u16\n", prefix.c_str()); exit(1); }
        size_t sz = f.tellg();
        f.seekg(0);
        sd.tokens.resize(sz / 2);
        f.read((char*)sd.tokens.data(), sz);
    }
    {
        std::ifstream f(prefix + ".idx", std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open %s.idx\n", prefix.c_str()); exit(1); }
        size_t sz = f.tellg();
        f.seekg(0);
        sd.offsets.resize(sz / 4);
        f.read((char*)sd.offsets.data(), sz);
    }
    if (sd.offsets.empty() || sd.offsets[0] != 0 || sd.offsets.back() != sd.tokens.size()) {
        fprintf(stderr, "Invalid stream %s\n", prefix.c_str());
        exit(1);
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
            int seg = (int)(it - sd.offsets.begin()) - 1;
            int64_t begins = (int64_t)sd.offsets[seg];
            int idx = r * T + c;
            hx[idx] = (t == begins) ? 0 : (int)sd.tokens[t - 1];
            hy[idx] = (int)sd.tokens[t];
            hseg[idx] = seg;
            int64_t anchor = std::max(begins, row_start);
            hpos[idx] = (int)(t - anchor);
        }
    }
}

template <typename T>
static void load_bin(const std::string &path, std::vector<T> &buf, size_t expected) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = f.tellg();
    if (sz != expected * sizeof(T)) {
        fprintf(stderr, "Size mismatch in %s: %zu != %zu\n", path.c_str(), sz, expected * sizeof(T));
        exit(1);
    }
    f.seekg(0);
    buf.resize(expected);
    f.read((char*)buf.data(), sz);
}

static void save_bin(const std::string &path, const void *data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); exit(1); }
    f.write((const char*)data, bytes);
}

static inline double weighted_loss(const double el[4]) {
    return H_EXIT_W[0] * el[0] + H_EXIT_W[1] * el[1] + H_EXIT_W[2] * el[2] + H_EXIT_W[3] * el[3];
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage:\n"
            "  %s --parity-pattern <init_params.bin> <pe.bin> <B> <T> <steps> <x.i32> <y.i32> <seg.i32> <pos.i32> <pub_m.i32> <out_dir>\n"
            "  %s --train <init_params.bin> <pe.bin> <train_prefix> <steps> <seed> <out_weights.bin> <out_log.json>\n",
            argv[0], argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[CUDA-R4S1] Device 0: %s (sm_%d%d, %.1f GB)\n",
            prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    if (mode == "--parity-pattern") {
        if (argc != 13) return 1;
        std::string init_p = argv[2], pe_p = argv[3];
        int B = atoi(argv[4]), T = atoi(argv[5]), steps = atoi(argv[6]);
        std::string x_p = argv[7], y_p = argv[8], seg_p = argv[9], pos_p = argv[10], pub_p = argv[11];
        std::string out_dir = argv[12];
        int M = B * T;

        std::vector<float> h_params, h_pe;
        load_bin(init_p, h_params, TOTAL_PARAMS);
        load_bin(pe_p, h_pe, L_MAX * D);

        std::vector<int> all_x, all_y, all_seg, all_pos, all_pub;
        load_bin(x_p, all_x, (size_t)steps * M);
        load_bin(y_p, all_y, (size_t)steps * M);
        load_bin(seg_p, all_seg, (size_t)steps * M);
        load_bin(pos_p, all_pos, (size_t)steps * M);
        load_bin(pub_p, all_pub, (size_t)steps * M);

        Trainer tr;
        tr.alloc(B, T);
        CUDA_CHECK(cudaMemcpy(tr.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        double losses_step1[4] = {0, 0, 0, 0};
        std::vector<double> step_losses(steps);
        int n_save = std::min(M, 64);

        for (int step = 1; step <= steps; ++step) {
            size_t off = (size_t)(step - 1) * M;
            CUDA_CHECK(cudaMemcpy(tr.d_x,     all_x.data()   + off, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_y,     all_y.data()   + off, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_seg,   all_seg.data() + off, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_pos,   all_pos.data() + off, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_pub_m, all_pub.data() + off, (size_t)M * sizeof(int), cudaMemcpyHostToDevice));

            tr.forward(B, T);
            if (step == 1) {
                std::vector<float> logits_sample((size_t)4 * n_save * V);
                for (int k = 0; k < 4; ++k) {
                    CUDA_CHECK(cudaMemcpy(
                        logits_sample.data() + (size_t)k * n_save * V,
                        tr.d_logits + (size_t)k * M * V,
                        (size_t)n_save * V * sizeof(float), cudaMemcpyDeviceToHost));
                }
                save_bin(out_dir + "/cuda_logits_s1.bin", logits_sample.data(), logits_sample.size() * sizeof(float));
            }

            double el[4];
            tr.compute_loss(B, T, el, true);
            if (step == 1) {
                for (int k = 0; k < 4; ++k) losses_step1[k] = el[k];
            }
            step_losses[step - 1] = weighted_loss(el);

            tr.backward(B, T);
            if (step == 1) {
                std::vector<float> h_grads(TOTAL_PARAMS);
                CUDA_CHECK(cudaMemcpy(h_grads.data(), tr.d_grads, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                save_bin(out_dir + "/cuda_grads_s1.bin", h_grads.data(), h_grads.size() * sizeof(float));
            }
            tr.adamw_update(step);
        }

        std::vector<float> h_params_after(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_params_after.data(), tr.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        save_bin(out_dir + "/cuda_params_after.bin", h_params_after.data(), h_params_after.size() * sizeof(float));

        FILE *jf = fopen((out_dir + "/cuda_parity.json").c_str(), "w");
        fprintf(jf, "{\"exit_losses_s1\":[%.12f,%.12f,%.12f,%.12f],\"step_losses\":[",
                losses_step1[0], losses_step1[1], losses_step1[2], losses_step1[3]);
        for (int s = 0; s < steps; ++s) {
            fprintf(jf, "%.12f%s", step_losses[s], (s + 1 < steps) ? "," : "");
        }
        fprintf(jf, "],\"n_save_logits\":%d}\n", n_save);
        fclose(jf);
        return 0;
    }

    if (mode == "--train") {
        if (argc != 9) return 1;
        std::string init_p = argv[2], pe_p = argv[3], train_pfx = argv[4];
        int steps = atoi(argv[5]);
        uint64_t seed = (uint64_t)atoll(argv[6]);
        std::string out_w = argv[7], out_log = argv[8];

        std::vector<float> h_params, h_pe;
        load_bin(init_p, h_params, TOTAL_PARAMS);
        load_bin(pe_p, h_pe, L_MAX * D);
        StreamData sd = load_stream(train_pfx);
        if ((int64_t)sd.tokens.size() < (int64_t)steps * 4096) {
            fprintf(stderr, "Too few tokens: %zu < %lld\n", sd.tokens.size(), (long long)steps * 4096);
            return 1;
        }

        Trainer tr;
        tr.alloc(8, 512);
        CUDA_CHECK(cudaMemcpy(tr.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> hx, hy, hseg, hpos, hpub;
        uint64_t pub_counts[4] = {0, 0, 0, 0};
        struct LogRow { int step; double elapsed; double loss; double e[4]; double tok_s; double gnorm; };
        std::vector<LogRow> logs;

        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();

        for (int i = 1; i <= steps; ++i) {
            make_batch(sd, (int64_t)(i - 1) * 4096, 8, 512, hx, hy, hseg, hpos);
            sample_pub_depths(seed, (uint64_t)i, 4096, hpub, pub_counts);
            CUDA_CHECK(cudaMemcpy(tr.d_x,     hx.data(),   4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_y,     hy.data(),   4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_seg,   hseg.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_pos,   hpos.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_pub_m, hpub.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));

            tr.forward(8, 512);
            double el[4];
            tr.compute_loss(8, 512, el, true);
            double w_loss = weighted_loss(el);
            tr.backward(8, 512);
            double gnorm = tr.adamw_update(i);

            if (i == 1) {
                logs.push_back({0, 0.0, w_loss, {el[0], el[1], el[2], el[3]}, 0.0, gnorm});
                fprintf(stderr, "[TRAIN-R4S1] step    0 (init) wloss=%.6f [%.4f %.4f %.4f %.4f] gnorm=%.4f\n",
                        w_loss, el[0], el[1], el[2], el[3], gnorm);
            }
            if (i % 256 == 0 || i == steps) {
                CUDA_CHECK(cudaDeviceSynchronize());
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tok_s = (double)i * 4096.0 / elapsed;
                logs.push_back({i, elapsed, w_loss, {el[0], el[1], el[2], el[3]}, tok_s, gnorm});
                fprintf(stderr, "[TRAIN-R4S1] step %4d/%d elapsed=%.2fs tok/s=%.1f wloss=%.6f [%.4f %.4f %.4f %.4f] gnorm=%.4f\n",
                        i, steps, elapsed, tok_s, w_loss, el[0], el[1], el[2], el[3], gnorm);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double total_tok_s = (double)steps * 4096.0 / total_sec;
        uint64_t total_pub = pub_counts[0] + pub_counts[1] + pub_counts[2] + pub_counts[3];
        double mean_pub = (1.0 * pub_counts[0] + 2.0 * pub_counts[1] + 3.0 * pub_counts[2] + 4.0 * pub_counts[3]) / (double)total_pub;
        fprintf(stderr, "[TRAIN-R4S1] DONE %d steps in %.2fs (%.1f tok/s), mean_pub=%.5f [%.4f %.4f %.4f %.4f]\n",
                steps, total_sec, total_tok_s, mean_pub,
                (double)pub_counts[0] / total_pub, (double)pub_counts[1] / total_pub,
                (double)pub_counts[2] / total_pub, (double)pub_counts[3] / total_pub);

        std::vector<float> h_final(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_final.data(), tr.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        save_bin(out_w, h_final.data(), h_final.size() * sizeof(float));

        FILE *jf = fopen(out_log.c_str(), "w");
        fprintf(jf,
            "{\n  \"gpu\": \"%s\",\n  \"params\": %d,\n  \"exit_weights\": [0.10, 0.15, 0.25, 0.50],\n"
            "  \"pub_probs\": [0.30, 0.45, 0.20, 0.05],\n  \"pub_counts\": [%llu, %llu, %llu, %llu],\n"
            "  \"pub_ratios\": [%.6f, %.6f, %.6f, %.6f],\n  \"pub_mean\": %.6f,\n"
            "  \"seed\": %llu,\n  \"steps\": %d,\n  \"tokens\": %lld,\n  \"total_sec\": %.6f,\n  \"tok_s\": %.3f,\n  \"trace\": [\n",
            prop.name, TOTAL_PARAMS,
            (unsigned long long)pub_counts[0], (unsigned long long)pub_counts[1],
            (unsigned long long)pub_counts[2], (unsigned long long)pub_counts[3],
            (double)pub_counts[0] / total_pub, (double)pub_counts[1] / total_pub,
            (double)pub_counts[2] / total_pub, (double)pub_counts[3] / total_pub,
            mean_pub, (unsigned long long)seed, steps, (long long)steps * 4096, total_sec, total_tok_s);
        for (size_t idx = 0; idx < logs.size(); ++idx) {
            const auto &r = logs[idx];
            fprintf(jf, "    {\"step\":%d,\"elapsed\":%.4f,\"loss\":%.8f,\"exits\":[%.8f,%.8f,%.8f,%.8f],\"tok_s\":%.2f,\"gnorm\":%.6f}%s\n",
                    r.step, r.elapsed, r.loss, r.e[0], r.e[1], r.e[2], r.e[3], r.tok_s, r.gnorm,
                    (idx + 1 < logs.size()) ? "," : "");
        }
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
