// 082 (R8 Unified): R7-HNet Boundaries + Memory-Separated HierParent + Asym FFN 512/2048 + Zero-Tax Coop
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 train_r8_082.cu -lcublas -o train_r8_082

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
#include <numeric>
#include <string>
#include <vector>


// ---------------- Model Hyperparameters (R8 Unified) ----------------
static constexpr int D = 256;
static constexpr int V = 4096;
static constexpr int L_MAX = 512;
static constexpr int H = 4;
static constexpr int HD = D / H;         // 64
static constexpr int FFN_BOT = 4 * D;    // 1024 (bottom 1 layer)
static constexpr int FFN_SHARED = 8 * D; // 2048 (shared 2 layers total)
static constexpr int FFN_LOOP1 = 2 * D;  // 512  (shared 2 layers loop 1 active)
static constexpr int N_BOT = 1;
static constexpr int N_UP = 2;
static constexpr int N_LOOP = 4;
static constexpr int N_BLK = N_BOT + N_UP;            // 3
static constexpr int N_SLOTS = N_BOT + N_LOOP * N_UP; // 9

static constexpr int BH_DIM = 32;
static constexpr float COS_EPS = 1e-6f;
static constexpr float EMA_GAMMA = 0.5f;
static constexpr double N_FINE = 16.0;
static constexpr double N_COARSE = 24.0;
static constexpr double INV_LN2 = 1.44269504088896340736;
static constexpr float INV_LN2_F = 1.44269504088896340736f;

static constexpr int STOP1_IN = D + 2;   // 258 (h1 + ent_coarse + ent_fine)
static constexpr int STOP_HID = 64;

static constexpr int PARAMS_BLK_BOT = 2 * D + 4 * D * D + 2 * D + FFN_BOT * D + D * FFN_BOT;          // 787456
static constexpr int PARAMS_BLK_SHARED = 2 * D + 4 * D * D + 2 * D + FFN_SHARED * D + D * FFN_SHARED; // 1311744
static constexpr int TOTAL_PARAMS_BASE = N_LOOP * D + V * D + N_BOT * PARAMS_BLK_BOT + N_UP * PARAMS_BLK_SHARED + 2 * D; // 4461056
static constexpr int TOTAL_PARAMS_BH = 2 * D + 2 + 2 + 2 * D + 4 * BH_DIM * D;                        // 33796
static constexpr int TOTAL_PARAMS_STOP = STOP_HID * STOP1_IN + STOP_HID + 4 * STOP_HID + 4;           // 16836
static constexpr int TOTAL_PARAMS = TOTAL_PARAMS_BASE + TOTAL_PARAMS_BH + TOTAL_PARAMS_STOP;          // 4511688

static constexpr double H_EXIT_W[4] = {0.10, 0.15, 0.25, 0.50};
__device__ __constant__ float D_EXIT_W[4] = {0.10f, 0.15f, 0.25f, 0.50f};
__device__ __constant__ float D_INV_LN2 = 1.4426950408889634f;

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

struct BoundaryHost {
    std::vector<int> para_id, sent_id;
    std::vector<int> para_first, sent_first;
    std::vector<int> sent_parent_para;
    std::vector<int> n_para_closed, n_sent_closed;
    std::vector<int> n_para_open, n_sent_open;
};

static void compute_boundaries_from_z_host(
    const std::vector<uint8_t> &close_z,
    const std::vector<int> &hseg,
    int B, int T,
    BoundaryHost &bh
) {
    int M = B * T;
    bh.para_id.assign(M, 0);
    bh.sent_id.assign(M, 0);
    bh.para_first.assign(M, 0);
    bh.sent_first.assign(M, 0);
    bh.sent_parent_para.assign(M, 0);
    bh.n_para_closed.assign(M, 1);
    bh.n_sent_closed.assign(M, 1);
    bh.n_para_open.assign(M, 1);
    bh.n_sent_open.assign(M, 1);

    for (int b = 0; b < B; ++b) {
        int base = b * T;
        int cur_p = 0, cur_s = 0;
        int p_first = 0, s_first = 0;
        int cur_seg = hseg[base];
        int p_cnt = 0, s_cnt = 0;
        bool opened_p = false, opened_s = false;

        for (int t = 0; t < T; ++t) {
            int idx = base + t;
            int sg = hseg[idx];
            if (t > 0 && sg != cur_seg) {
                if (opened_p) cur_p += 1;
                if (opened_s) cur_s += 1;
                p_first = cur_p;
                s_first = cur_s;
                cur_seg = sg;
                p_cnt = 0; s_cnt = 0;
                opened_p = false; opened_s = false;
            }
            bh.para_id[idx] = cur_p;
            bh.sent_id[idx] = cur_s;
            bh.para_first[idx] = p_first;
            bh.sent_first[idx] = s_first;
            bh.sent_parent_para[base + cur_s] = cur_p;

            p_cnt += 1;
            s_cnt += 1;
            bh.n_para_open[idx] = p_cnt;
            bh.n_sent_open[idx] = s_cnt;
            bh.n_para_closed[base + cur_p] = p_cnt;
            bh.n_sent_closed[base + cur_s] = s_cnt;
            opened_p = true;
            opened_s = true;

            int close = (int)close_z[idx];
            if (close == 2) {
                cur_p += 1; cur_s += 1;
                p_cnt = 0; s_cnt = 0;
                opened_p = false; opened_s = false;
            } else if (close == 1) {
                cur_s += 1;
                s_cnt = 0;
                opened_s = false;
            }
        }
    }
}

struct BlockPtrs {
    float *ln_w, *ln_b;
    float *q_w, *k_w, *v_w, *o_w;
    float *ff_ln_w, *ff_ln_b;
    float *ff1_w, *ff2_w;
};


struct BoundaryHeadPtrs {
    float *w1, *w2;       // (D,), (D,)
    float *alpha, *beta;  // (2,), (2,)
    float *ln_w, *ln_b;   // (D,), (D,)
    float *wq1, *wk1;     // (BH_DIM, D)
    float *wq2, *wk2;     // (BH_DIM, D)
};

struct ModelPtrs {
    float *emb_w;
    BlockPtrs blk[N_BLK]; // 0 bottom (FFN=1024), 1..2 shared (FFN=2048)
    float *step_emb;      // (N_LOOP, D)
    float *out_w, *out_b;
    BoundaryHeadPtrs bh;
    float *stop_w1, *stop_b1, *stop_w2, *stop_b2;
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
        int ffn_w = (i < N_BOT) ? FFN_BOT : FFN_SHARED;
        p.blk[i].ln_w    = take(D);
        p.blk[i].ln_b    = take(D);
        p.blk[i].q_w     = take((size_t)D * D);
        p.blk[i].k_w     = take((size_t)D * D);
        p.blk[i].v_w     = take((size_t)D * D);
        p.blk[i].o_w     = take((size_t)D * D);
        p.blk[i].ff_ln_w = take(D);
        p.blk[i].ff_ln_b = take(D);
        p.blk[i].ff1_w   = take((size_t)ffn_w * D);
        p.blk[i].ff2_w   = take((size_t)D * ffn_w);
    }
    p.out_w = take(D);
    p.out_b = take(D);
    // PyTorch HNetBoundaryHead parameter order: w1, w2, alpha, beta, ln.w, ln.b, wq1, wk1, wq2, wk2
    p.bh.w1    = take(D);
    p.bh.w2    = take(D);
    p.bh.alpha = take(2);
    p.bh.beta  = take(2);
    p.bh.ln_w  = take(D);
    p.bh.ln_b  = take(D);
    p.bh.wq1   = take((size_t)BH_DIM * D);
    p.bh.wk1   = take((size_t)BH_DIM * D);
    p.bh.wq2   = take((size_t)BH_DIM * D);
    p.bh.wk2   = take((size_t)BH_DIM * D);
    // 1-stage zero-tax stopper: stop_fc1 (64x258 + 64), stop_fc2 (4x64 + 4)
    p.stop_w1 = take((size_t)STOP_HID * STOP1_IN);
    p.stop_b1 = take(STOP_HID);
    p.stop_w2 = take((size_t)4 * STOP_HID);
    p.stop_b2 = take(4);
    if (off != TOTAL_PARAMS) {
        fprintf(stderr, "Param layout mismatch: %zu != %d\n", off, TOTAL_PARAMS);
        exit(1);
    }
    return p;
}

// ---------------- Basic CUDA Kernels ----------------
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
    const int *__restrict__ x, const int *__restrict__ pos,
    const float *__restrict__ emb, const float *__restrict__ pe,
    float *__restrict__ out, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    out[idx] = emb[x[m] * D + d] + pe[pos[m] * D + d];
}

__global__ void emb_bwd_kernel(const int *__restrict__ x, const float *__restrict__ dz, float *__restrict__ d_emb, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    atomicAdd(&d_emb[x[m] * D + d], dz[idx]);
}

__global__ void add_step_emb_fwd_kernel(const float *__restrict__ z, const float *__restrict__ step_emb_k, float *__restrict__ out, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    out[idx] = z[idx] + step_emb_k[idx % D];
}

__global__ void step_emb_bwd_kernel(const float *__restrict__ dz, float *__restrict__ d_step_emb_k, int M) {
    int d = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) acc += dz[m * D + d];
    __shared__ float smem[8];
    float r = warp_reduce_sum(acc);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = r;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) d_step_emb_k[d] += v;
    }
}

__global__ void layernorm_fwd_kernel(
    const float *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
    float *__restrict__ y, float *__restrict__ mean_out, float *__restrict__ rstd_out, int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x;
    float xv = x[m * D + d];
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
    if (d == 0) { mean_out[m] = mean; rstd_out[m] = rstd; }
    y[m * D + d] = (diff * rstd) * w[d] + b[d];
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
    float xhat = (x[m * D + d] - mean) * rstd;
    float dyw = dy[m * D + d] * w[d];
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
    float dx_val = rstd * (dyw - s1[0] - xhat * s2[0]);
    if (accum) dx[m * D + d] += dx_val;
    else       dx[m * D + d] = dx_val;
}

__global__ void layernorm_bwd_dwdb_kernel(
    const float *__restrict__ dy, const float *__restrict__ x,
    const float *__restrict__ mean_in, const float *__restrict__ rstd_in,
    float *__restrict__ dw, float *__restrict__ db, int M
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
    float v = x[i];
    y[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

__global__ void gelu_bwd_kernel(const float *__restrict__ dy, const float *__restrict__ x, float *__restrict__ dx, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = x[i];
    float cdf = 0.5f * (1.0f + erff(v * 0.70710678118654752440f));
    float pdf = 0.39894228040143267794f * expf(-0.5f * v * v);
    dx[i] = dy[i] * (cdf + v * pdf);
}

// ---------------- R5 Unit Summary Kernels (Prefix-Mean Fwd & Suffix-Sum Bwd) ----------------
// Grid: B * H blocks, Block: HD (64) threads.
__global__ void build_unit_kv_fwd_kernel(
    const float *__restrict__ K_word,
    const float *__restrict__ V_word,
    const int *__restrict__ unit_id,
    const int *__restrict__ n_open,
    const int *__restrict__ n_closed,
    float *__restrict__ K_open,
    float *__restrict__ V_open,
    float *__restrict__ K_closed,
    float *__restrict__ V_closed,
    int B, int T
) {
    int bh = blockIdx.x;
    int d = threadIdx.x; // 0..63
    if (bh >= B * H || d >= HD) return;
    int b = bh / H;
    const float *kw_base = K_word + (size_t)bh * T * HD;
    const float *vw_base = V_word + (size_t)bh * T * HD;
    float *ko_base = K_open + (size_t)bh * T * HD;
    float *vo_base = V_open + (size_t)bh * T * HD;
    float *kc_base = K_closed + (size_t)bh * T * HD;
    float *vc_base = V_closed + (size_t)bh * T * HD;
    const int *uid_row = unit_id + b * T;
    const int *no_row = n_open + b * T;
    const int *nc_row = n_closed + b * T;

    float sum_k = 0.0f, sum_v = 0.0f;
    int prev_u = -1;
    for (int t = 0; t < T; ++t) {
        int u = uid_row[t];
        if (u != prev_u) {
            sum_k = 0.0f;
            sum_v = 0.0f;
            prev_u = u;
        }
        sum_k += kw_base[t * HD + d];
        sum_v += vw_base[t * HD + d];
        float inv_no = 1.0f / (float)no_row[t];
        ko_base[t * HD + d] = sum_k * inv_no;
        vo_base[t * HD + d] = sum_v * inv_no;

        bool is_last = (t == T - 1) || (uid_row[t + 1] != u);
        if (is_last) {
            float inv_nc = 1.0f / (float)nc_row[u];
            kc_base[u * HD + d] = sum_k * inv_nc;
            vc_base[u * HD + d] = sum_v * inv_nc;
        }
    }
}

__global__ void build_unit_kv_bwd_kernel(
    const float *__restrict__ dK_open,
    const float *__restrict__ dV_open,
    const float *__restrict__ dK_closed,
    const float *__restrict__ dV_closed,
    const int *__restrict__ unit_id,
    const int *__restrict__ n_open,
    const int *__restrict__ n_closed,
    float *__restrict__ dK_word,
    float *__restrict__ dV_word,
    int B, int T
) {
    int bh = blockIdx.x;
    int d = threadIdx.x;
    if (bh >= B * H || d >= HD) return;
    int b = bh / H;
    const float *dko_base = dK_open + (size_t)bh * T * HD;
    const float *dvo_base = dV_open + (size_t)bh * T * HD;
    const float *dkc_base = dK_closed + (size_t)bh * T * HD;
    const float *dvc_base = dV_closed + (size_t)bh * T * HD;
    float *dkw_base = dK_word + (size_t)bh * T * HD;
    float *dvw_base = dV_word + (size_t)bh * T * HD;
    const int *uid_row = unit_id + b * T;
    const int *no_row = n_open + b * T;
    const int *nc_row = n_closed + b * T;

    float acc_k = 0.0f, acc_v = 0.0f;
    int next_u = -1;
    for (int t = T - 1; t >= 0; --t) {
        int u = uid_row[t];
        if (u != next_u) {
            float inv_nc = 1.0f / (float)nc_row[u];
            acc_k = dkc_base[u * HD + d] * inv_nc;
            acc_v = dvc_base[u * HD + d] * inv_nc;
            next_u = u;
        }
        float inv_no = 1.0f / (float)no_row[t];
        acc_k += dko_base[t * HD + d] * inv_no;
        acc_v += dvo_base[t * HD + d] * inv_no;
        dkw_base[t * HD + d] += acc_k;
        dvw_base[t * HD + d] += acc_v;
    }
}

// ---------------- R5 Hierarchical Attention Fwd & Bwd (Compact P or S Rows Only!) ----------------
// Grid: B * H * T blocks, Block: 256 threads (8 warps).
// level=0: paragraph (bias = log n_p)
// level=1, use_parent=0 (HierCount): sentence (bias = log n_s)
// level=1, use_parent=1 (HierParent): sentence (bias = log_alpha[p] + log n_s - log n_p)
__global__ void hier_attn_fwd_kernel(
    const float *__restrict__ Q,
    const float *__restrict__ K_open,
    const float *__restrict__ V_open,
    const float *__restrict__ K_closed,
    const float *__restrict__ V_closed,
    const int *__restrict__ unit_id,
    const int *__restrict__ unit_first,
    const int *__restrict__ n_open,
    const int *__restrict__ n_closed,
    // For level==1 && use_parent==1:
    const int *__restrict__ sent_parent_para,
    const int *__restrict__ para_id,
    const int *__restrict__ n_para_open,
    const int *__restrict__ n_para_closed,
    const float *__restrict__ log_alpha, // (B, H, T, T) indexed by [row * T + p]
    float *__restrict__ log_prob_out,    // (B, H, T, T) indexed by [row * T + u]
    float *__restrict__ prob_out,        // (B, H, T, T) indexed by [row * T + u]
    float *__restrict__ A_out,           // (B, H, T, HD)
    int B, int T, int level, int use_parent, float scale
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int u_lo = unit_first[b * T + t];
    int u_hi = unit_id[b * T + t];
    int cnt = u_hi - u_lo + 1;
    int p_hi = (level == 1 && use_parent) ? para_id[b * T + t] : 0;

    __shared__ float q_s[HD];
    __shared__ float buf_s[L_MAX];
    __shared__ float rsmem[8];

    const float *q_ptr = Q + (size_t)row * HD;
    if (tid < HD) q_s[tid] = q_ptr[tid];
    __syncthreads();

    const float *ko_t = K_open + (size_t)row * HD;
    const float *kc_bh = K_closed + (size_t)bh * T * HD;
    const float *la_row = (level == 1 && use_parent) ? (log_alpha + (size_t)row * T) : nullptr;

    // 1) Compute scores + bias for each active unit u in [u_lo .. u_hi]
    for (int idx = wid; idx < cnt; idx += 8) {
        int u = u_lo + idx;
        const float *k_ptr = (u == u_hi) ? ko_t : (kc_bh + (size_t)u * HD);
        float dot = q_s[lane] * k_ptr[lane] + q_s[lane + 32] * k_ptr[lane + 32];
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            int n_u = (u == u_hi) ? n_open[b * T + t] : n_closed[b * T + u];
            float bias = logf((float)n_u);
            if (level == 1 && use_parent) {
                int p = sent_parent_para[b * T + u];
                int n_p = (p == p_hi) ? n_para_open[b * T + t] : n_para_closed[b * T + p];
                bias += la_row[p] - logf((float)n_p);
            }
            buf_s[idx] = dot * scale + bias;
        }
    }
    __syncthreads();

    // 2) Max over [0..cnt-1]
    float lmax = -1e30f;
    for (int idx = tid; idx < cnt; idx += 256) lmax = fmaxf(lmax, buf_s[idx]);
    float wm = warp_reduce_max(lmax);
    if (lane == 0) rsmem[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? rsmem[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) rsmem[0] = v;
    }
    __syncthreads();
    float max_val = rsmem[0];
    __syncthreads();

    // 3) Sum exp
    float lsum = 0.0f;
    for (int idx = tid; idx < cnt; idx += 256) lsum += expf(buf_s[idx] - max_val);
    float ws = warp_reduce_sum(lsum);
    if (lane == 0) rsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? rsmem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) rsmem[0] = v;
    }
    __syncthreads();
    float sum_e = rsmem[0];
    float lse = max_val + logf(sum_e);
    __syncthreads();

    // 4) Write log_prob & prob
    float *lp_row = log_prob_out + (size_t)row * T;
    float *p_row = prob_out + (size_t)row * T;
    for (int idx = tid; idx < cnt; idx += 256) {
        float lp = buf_s[idx] - lse;
        float pr = expf(lp);
        lp_row[u_lo + idx] = lp;
        p_row[u_lo + idx] = pr;
        buf_s[idx] = pr;
    }
    __syncthreads();

    // 5) Compute output A_out[row, d] = sum_u prob[u] * V_u[d]
    if (tid < HD) {
        const float *vo_t = V_open + (size_t)row * HD;
        const float *vc_bh = V_closed + (size_t)bh * T * HD;
        float acc = 0.0f;
        for (int idx = 0; idx < cnt; ++idx) {
            int u = u_lo + idx;
            float v_val = (u == u_hi) ? vo_t[tid] : vc_bh[(size_t)u * HD + tid];
            acc += buf_s[idx] * v_val;
        }
        A_out[(size_t)row * HD + tid] = acc;
    }
}

__global__ void hier_attn_bwd_kernel(
    const float *__restrict__ Q,
    const float *__restrict__ K_open,
    const float *__restrict__ V_open,
    const float *__restrict__ K_closed,
    const float *__restrict__ V_closed,
    const float *__restrict__ prob_in,       // (B, H, T, T)
    const float *__restrict__ dA_in,         // (B, H, T, HD)
    const float *__restrict__ g_logp_in,     // optional (B, H, T, T), nullptr if none
    const int *__restrict__ unit_id,
    const int *__restrict__ unit_first,
    const int *__restrict__ sent_parent_para,// for level==1 && use_parent==1
    float *__restrict__ dQ_out,              // (B, H, T, HD)
    float *__restrict__ dK_open_out,         // (B, H, T, HD)
    float *__restrict__ dV_open_out,         // (B, H, T, HD)
    float *__restrict__ dK_closed_out,       // (B, H, T, HD) atomicAdd
    float *__restrict__ dV_closed_out,       // (B, H, T, HD) atomicAdd
    float *__restrict__ dlog_alpha_out,      // optional (B, H, T, T) for level==1 && use_parent==1
    int B, int T, int level, int use_parent, float scale
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int u_lo = unit_first[b * T + t];
    int u_hi = unit_id[b * T + t];
    int cnt = u_hi - u_lo + 1;

    __shared__ float q_s[HD];
    __shared__ float da_s[HD];
    __shared__ float p_s[L_MAX];
    __shared__ float dp_s[L_MAX];
    __shared__ float glp_s[L_MAX];
    __shared__ float dz_s[L_MAX];
    __shared__ float r1[8], r2[8];

    if (tid < HD) {
        q_s[tid] = Q[(size_t)row * HD + tid];
        da_s[tid] = dA_in[(size_t)row * HD + tid];
    }
    __syncthreads();

    const float *vo_t = V_open + (size_t)row * HD;
    const float *vc_bh = V_closed + (size_t)bh * T * HD;
    const float *p_row = prob_in + (size_t)row * T;
    const float *g_row = g_logp_in ? (g_logp_in + (size_t)row * T) : nullptr;

    // 1) Compute dP[idx] = dot(dA, V_u) and load p_s, glp_s
    for (int idx = wid; idx < cnt; idx += 8) {
        int u = u_lo + idx;
        const float *v_ptr = (u == u_hi) ? vo_t : (vc_bh + (size_t)u * HD);
        float dot = da_s[lane] * v_ptr[lane] + da_s[lane + 32] * v_ptr[lane + 32];
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            p_s[idx] = p_row[u];
            dp_s[idx] = dot;
            glp_s[idx] = g_row ? g_row[u] : 0.0f;
        }
    }
    __syncthreads();

    // 2) Reductions: sum_p_dp = sum_u p_u * dP_u, sum_g = sum_u g_logp_u
    float s1 = 0.0f, s2 = 0.0f;
    for (int idx = tid; idx < cnt; idx += 256) {
        s1 += p_s[idx] * dp_s[idx];
        s2 += glp_s[idx];
    }
    float w1 = warp_reduce_sum(s1);
    float w2 = warp_reduce_sum(s2);
    if (lane == 0) { r1[wid] = w1; r2[wid] = w2; }
    __syncthreads();
    if (wid == 0) {
        float a1 = (lane < 8) ? r1[lane] : 0.0f;
        float a2 = (lane < 8) ? r2[lane] : 0.0f;
        a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2);
        if (lane == 0) { r1[0] = a1; r2[0] = a2; }
    }
    __syncthreads();
    float sum_p_dp = r1[0];
    float sum_g = r2[0];
    __syncthreads();

    // 3) dz_u = p_u * (dP_u - sum_p_dp) + (glp_u - p_u * sum_g)
    //    and propagate dz_u -> dlog_alpha[row, parent(u)] if level==1 && use_parent
    float *dla_row = (level == 1 && use_parent && dlog_alpha_out) ? (dlog_alpha_out + (size_t)row * T) : nullptr;
    for (int idx = tid; idx < cnt; idx += 256) {
        float dz = p_s[idx] * (dp_s[idx] - sum_p_dp) + (glp_s[idx] - p_s[idx] * sum_g);
        dz_s[idx] = dz;
        if (dla_row) {
            int p = sent_parent_para[b * T + (u_lo + idx)];
            atomicAdd(&dla_row[p], dz);
        }
    }
    __syncthreads();

    // 4) dQ[row, d], dK_open[row, d], dV_open[row, d], and atomicAdd into dK_closed / dV_closed
    if (tid < HD) {
        const float *ko_t = K_open + (size_t)row * HD;
        const float *kc_bh = K_closed + (size_t)bh * T * HD;
        float *dkc_bh = dK_closed_out + (size_t)bh * T * HD;
        float *dvc_bh = dV_closed_out + (size_t)bh * T * HD;
        float dq_acc = 0.0f;
        float qd = q_s[tid];
        float dad = da_s[tid];
        for (int idx = 0; idx < cnt; ++idx) {
            int u = u_lo + idx;
            float dz = dz_s[idx];
            float pr = p_s[idx];
            if (u == u_hi) {
                dq_acc += dz * ko_t[tid];
                dK_open_out[(size_t)row * HD + tid] = dz * scale * qd;
                dV_open_out[(size_t)row * HD + tid] = pr * dad;
            } else {
                dq_acc += dz * kc_bh[(size_t)u * HD + tid];
                atomicAdd(&dkc_bh[(size_t)u * HD + tid], dz * scale * qd);
                atomicAdd(&dvc_bh[(size_t)u * HD + tid], pr * dad);
            }
        }
        dQ_out[(size_t)row * HD + tid] = dq_acc * scale;
    }
}

// ---------------- Word Attention Masked Softmax Fwd & Bwd (Optional Parent Beta Bias) ----------------
__global__ void word_softmax_fwd_kernel(
    const float *__restrict__ S,
    const int *__restrict__ seg,
    const int *__restrict__ sent_id,
    const int *__restrict__ n_sent_open,
    const int *__restrict__ n_sent_closed,
    const float *__restrict__ log_beta, // nullptr unless k==1 && mode==HIERPARENT
    float *__restrict__ P,
    int B, int T, int use_beta_bias
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int tid = threadIdx.x;
    int my_seg = seg[b * T + t];
    int s_hi = use_beta_bias ? sent_id[b * T + t] : 0;

    const float *s_row = S + (size_t)row * T;
    const float *lb_row = use_beta_bias ? (log_beta + (size_t)row * T) : nullptr;
    float *p_row = P + (size_t)row * T;

    __shared__ float vals_s[L_MAX];
    __shared__ float smem[8];

    float lmax = -1e30f;
    for (int j = tid; j < T; j += blockDim.x) {
        if (j <= t && seg[b * T + j] == my_seg) {
            float v = s_row[j];
            if (use_beta_bias) {
                int s = sent_id[b * T + j];
                int n_s = (s == s_hi) ? n_sent_open[b * T + t] : n_sent_closed[b * T + s];
                v += lb_row[s] - logf((float)n_s);
            }
            vals_s[j] = v;
            if (v > lmax) lmax = v;
        } else {
            vals_s[j] = -1e30f;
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
    float max_val = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int j = tid; j < T; j += blockDim.x) {
        if (j <= t && seg[b * T + j] == my_seg) {
            float e = expf(vals_s[j] - max_val);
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
    for (int j = tid; j < T; j += blockDim.x) p_row[j] *= inv_sum;
}

__global__ void word_softmax_bwd_kernel(
    const float *__restrict__ P,
    const float *__restrict__ dP,
    const int *__restrict__ seg,
    const int *__restrict__ sent_id,
    float *__restrict__ dS,
    float *__restrict__ dlog_beta_acc, // nullptr unless k==1 && mode==HIERPARENT
    int B, int T, int use_beta_bias
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int tid = threadIdx.x;
    int my_seg = seg[b * T + t];

    const float *p_row = P + (size_t)row * T;
    const float *dp_row = dP + (size_t)row * T;
    float *ds_row = dS + (size_t)row * T;

    float lsum = 0.0f;
    for (int j = tid; j < T; j += blockDim.x) lsum += p_row[j] * dp_row[j];
    __shared__ float smem[8];
    float ws = warp_reduce_sum(lsum);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float dot = smem[0];

    float *dlb_row = (use_beta_bias && dlog_beta_acc) ? (dlog_beta_acc + (size_t)row * T) : nullptr;
    for (int j = tid; j < T; j += blockDim.x) {
        float ds = p_row[j] * (dp_row[j] - dot);
        ds_row[j] = ds;
        if (dlb_row && j <= t && seg[b * T + j] == my_seg) {
            atomicAdd(&dlb_row[sent_id[b * T + j]], ds);
        }
    }
}


// Unified bit-unit CE kernel: accumulates exit_loss_sum[k] (bits) AND per-position weighted loss (bits).
// When write_grad == 1, writes d(CE_bits)/d(logits) into logits in-place.
__global__ void ce_softmax_r6a_kernel(
    float *__restrict__ logits,
    const int *__restrict__ targets,
    double *__restrict__ exit_loss_sum,
    double *__restrict__ pos_wloss_bits,
    int M, int write_grad
) {
    int row = blockIdx.x;
    if (row >= 4 * M) return;
    int k = row / M;
    int m = row % M;
    int y = targets[m];
    int tid = threadIdx.x;
    float *row_ptr = logits + (size_t)row * V;

    __shared__ float smem[8];
    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_ptr[v];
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
    float max_val = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) lsum += expf(row_ptr[v] - max_val);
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

    if (tid == 0) {
        double loss_nat = -((double)row_ptr[y] - (double)max_val - log((double)sum_e));
        double loss_bits = loss_nat * 1.44269504088896340736;
        if (exit_loss_sum) atomicAdd(&exit_loss_sum[k], loss_bits);
        if (pos_wloss_bits) atomicAdd(&pos_wloss_bits[m], (double)D_EXIT_W[k] * loss_bits);
    }
    if (write_grad) {
        float inv_sum = 1.0f / sum_e;
        float scale_g = (D_EXIT_W[k] * D_INV_LN2) / (float)M;
        for (int v = tid; v < V; v += blockDim.x) {
            float p = expf(row_ptr[v] - max_val) * inv_sum;
            row_ptr[v] = (p - (v == y ? 1.0f : 0.0f)) * scale_g;
        }
    }
}

__global__ void eval_logits_stats_kernel(
    const float *__restrict__ logits, // (4, M, V)
    const int *__restrict__ targets,  // (M,)
    double *__restrict__ losses4_bits,// (M, 4)
    double *__restrict__ ent1_bits,   // (M,)
    float *__restrict__ maxp1,        // (M,)
    float *__restrict__ margin1,      // (M,)
    int M
) {
    int row = blockIdx.x;
    if (row >= 4 * M) return;
    int k = row / M;
    int m = row % M;
    int y = targets[m];
    int tid = threadIdx.x;
    const float *row_ptr = logits + (size_t)row * V;

    __shared__ float smem[8];
    __shared__ double dsmem[8];
    __shared__ float top1_s[8], top2_s[8];

    float lmax = -1e30f;
    float t1 = -1e30f, t2 = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_ptr[v];
        if (val > lmax) lmax = val;
        if (k == 0) {
            if (val > t1) { t2 = t1; t1 = val; }
            else if (val > t2) { t2 = val; }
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
    float max_val = smem[0];
    __syncthreads();

    double lsum = 0.0;
    for (int v = tid; v < V; v += blockDim.x) lsum += exp((double)row_ptr[v] - (double)max_val);
    double ws = warp_reduce_sum_d(lsum);
    if (lane == 0) dsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? dsmem[lane] : 0.0;
        v = warp_reduce_sum_d(v);
        if (lane == 0) dsmem[0] = v;
    }
    __syncthreads();
    double sum_e = dsmem[0];
    __syncthreads();

    double lse = (double)max_val + log(sum_e);
    const double INV_LN2 = 1.44269504088896340736;
    if (tid == 0) {
        losses4_bits[m * 4 + k] = (lse - (double)row_ptr[y]) * INV_LN2;
    }

    if (k == 0) {
        // Entropy in bits + top1/top2 prob
        double lent = 0.0;
        for (int v = tid; v < V; v += blockDim.x) {
            double lp = (double)row_ptr[v] - lse;
            double p = exp(lp);
            lent -= p * lp;
        }
        double went = warp_reduce_sum_d(lent);
        if (lane == 0) dsmem[wid] = went;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < 8) ? dsmem[lane] : 0.0;
            v = warp_reduce_sum_d(v);
            if (lane == 0) ent1_bits[m] = v * INV_LN2;
        }
        // top1 & top2 across warp -> block
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o1 = __shfl_down_sync(0xffffffff, t1, offset);
            float o2 = __shfl_down_sync(0xffffffff, t2, offset);
            if (o1 > t1) {
                t2 = fmaxf(t1, o2);
                t1 = o1;
            } else if (o1 > t2) {
                t2 = o1;
            }
        }
        if (lane == 0) { top1_s[wid] = t1; top2_s[wid] = t2; }
        __syncthreads();
        if (tid == 0) {
            float b1 = -1e30f, b2 = -1e30f;
            for (int w = 0; w < 8; ++w) {
                if (top1_s[w] > b1) { b2 = fmaxf(b1, top2_s[w]); b1 = top1_s[w]; }
                else if (top1_s[w] > b2) { b2 = top1_s[w]; }
                if (top2_s[w] > b2) b2 = top2_s[w];
            }
            float p1 = (float)exp((double)b1 - lse);
            float p2 = (float)exp((double)b2 - lse);
            maxp1[m] = p1;
            margin1[m] = p1 - p2;
        }
    }
}

__global__ void l2_diff_kernel(const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ out, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x;
    float diff = a[m * D + d] - b[m * D + d];
    float s = warp_reduce_sum(diff * diff);
    __shared__ float smem[8];
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) out[m] = sqrtf(v);
    }
}

__global__ void hier_attn_entropy_kernel(
    const float *__restrict__ P,
    const float *__restrict__ LP,
    const int *__restrict__ unit_first,
    const int *__restrict__ unit_id,
    float *__restrict__ out_ent,
    int B, int T
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int M = B * T;
    if (m >= M) return;
    int b = m / T;
    int t = m % T;
    int u_lo = unit_first[m];
    int u_hi = unit_id[m];
    double acc = 0.0;
    for (int h = 0; h < H; ++h) {
        size_t row_off = ((size_t)(b * H + h) * T + t) * T;
        for (int u = u_lo; u <= u_hi; ++u) {
            double p = (double)P[row_off + u];
            double lp = (double)LP[row_off + u];
            if (p > 0.0) acc -= p * lp;
        }
    }
    // Average across H heads, convert nats -> bits
    out_ent[m] = (float)(acc / ((double)H * 0.69314718055994530942));
}

__global__ void select_active_z_kernel(
    const float *__restrict__ z_new, const float *__restrict__ z_old,
    const uint8_t *__restrict__ depths, float *__restrict__ z_out,
    int M, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    z_out[idx] = ((int)depths[m] > k) ? z_new[idx] : z_old[idx];
}

__global__ void grad_norm_sq_kernel(const float *__restrict__ g, double *__restrict__ block_out, int *__restrict__ nonfinite_flag, int N) {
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
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) dsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double val = (lane < 8) ? dsmem[lane] : 0.0;
        val = warp_reduce_sum_d(val);
        if (lane == 0) block_out[blockIdx.x] = val;
    }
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
    float pi = p[i] * (1.0f - lr * wd);
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] = pi - lr * (mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps);
}

__global__ void grad_norm_sq_masked_kernel(
    const float *__restrict__ g, double *__restrict__ block_out, int *__restrict__ nonfinite_flag,
    int N, int use_coop
) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    int active_end = use_coop ? N : (TOTAL_PARAMS_BASE + TOTAL_PARAMS_BH);
    double acc = 0.0;
    int bad = 0;
    for (int i = idx; i < active_end; i += stride) {
        float v = g[i];
        if (!isfinite(v)) bad = 1;
        acc += (double)v * (double)v;
    }
    if (bad) atomicExch(nonfinite_flag, 1);
    __shared__ double dsmem[8];
    double ws = warp_reduce_sum_d(acc);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) dsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double val = (lane < 8) ? dsmem[lane] : 0.0;
        val = warp_reduce_sum_d(val);
        if (lane == 0) block_out[blockIdx.x] = val;
    }
}

__global__ void adamw_step_masked_kernel(
    float *__restrict__ p, const float *__restrict__ g,
    float *__restrict__ m, float *__restrict__ v,
    float clip_coef, float lr, float beta1, float beta2, float eps, float wd,
    float inv_bc1, float inv_bc2, int N, int use_coop
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int active_end = use_coop ? N : (TOTAL_PARAMS_BASE + TOTAL_PARAMS_BH);
    if (i >= active_end) return;
    float gi = g[i] * clip_coef;
    float pi = p[i] * (1.0f - lr * wd);
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] = pi - lr * (mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps);
}

// ---------------- 1-Stage Zero-Tax Stopper & Coop Loss Kernels ----------------
__global__ void pack_stop1_feat_kernel(
    const float *__restrict__ h1,
    const float *__restrict__ ent_para,
    const float *__restrict__ ent_sent,
    float *__restrict__ out,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * STOP1_IN) return;
    int m = idx / STOP1_IN;
    int c = idx % STOP1_IN;
    if (c < D) out[idx] = h1[(size_t)m * D + c];
    else if (c == D) out[idx] = ent_para[m];
    else out[idx] = ent_sent[m];
}

__global__ void add_stop_dh_kernel(
    const float *__restrict__ d_stop_x,
    float *__restrict__ d_h,
    int M, int in_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int c = idx % D;
    d_h[idx] += d_stop_x[(size_t)m * in_dim + c];
}

__global__ void add_bias_2d_kernel(float *__restrict__ Y, const float *__restrict__ b, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    Y[idx] += b[idx % N];
}

__global__ void bias_bwd_2d_kernel(const float *__restrict__ dY, float *__restrict__ db, int M, int N) {
    int j = blockIdx.x;
    if (j >= N) return;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) acc += dY[(size_t)m * N + j];
    __shared__ float smem[8];
    float ws = warp_reduce_sum(acc);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(&db[j], v);
    }
}

__global__ void sub_col0_4_kernel(const float *__restrict__ s_raw, float *__restrict__ s_out, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float s0 = s_raw[m * 4 + 0];
    s_out[m * 4 + 0] = 0.0f;
    s_out[m * 4 + 1] = s_raw[m * 4 + 1] - s0;
    s_out[m * 4 + 2] = s_raw[m * 4 + 2] - s0;
    s_out[m * 4 + 3] = s_raw[m * 4 + 3] - s0;
}

__global__ void ce_fwd_bits_kernel(
    const float *__restrict__ logits, const int *__restrict__ targets,
    float *__restrict__ ell_bits, float *__restrict__ lse_max, float *__restrict__ lse_invsum, int M
) {
    int row = blockIdx.x;
    if (row >= 4 * M) return;
    int k = row / M;
    int m = row % M;
    int y = targets[m];
    int tid = threadIdx.x;
    const float *row_ptr = logits + (size_t)row * V;

    __shared__ float smem[8];
    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_ptr[v];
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
    float max_val = smem[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) lsum += expf(row_ptr[v] - max_val);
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

    if (tid == 0) {
        lse_max[row] = max_val;
        lse_invsum[row] = 1.0f / sum_e;
        double nats = -((double)row_ptr[y] - (double)max_val - log((double)sum_e));
        ell_bits[m * 4 + k] = (float)(nats * INV_LN2);
    }
}

__global__ void ce_bwd_bits_kernel(
    float *__restrict__ logits, const int *__restrict__ targets,
    const float *__restrict__ lse_max, const float *__restrict__ lse_invsum,
    const float *__restrict__ d_ell_w, int M
) {
    int row = blockIdx.x;
    if (row >= 4 * M) return;
    int k = row / M;
    int m = row % M;
    int y = targets[m];
    float max_val = lse_max[row];
    float inv_sum = lse_invsum[row];
    float scale_g = d_ell_w[m * 4 + k] * INV_LN2_F;
    float *row_ptr = logits + (size_t)row * V;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(row_ptr[v] - max_val) * inv_sum;
        row_ptr[v] = (p - (v == y ? 1.0f : 0.0f)) * scale_g;
    }
}

__global__ void r8_coop_loss_grad_kernel(
    const float *__restrict__ ell_bits, // (M, 4)
    const float *__restrict__ s_pred,   // (M, 4)
    const int *__restrict__ pos,
    const int *__restrict__ para_id,
    const int *__restrict__ para_first,
    const int *__restrict__ sent_id,
    const int *__restrict__ sent_first,
    float *__restrict__ d_ell_w,        // (M, 4)
    float *__restrict__ d_ds1_raw,      // (M, 4)
    double *__restrict__ stats,         // (13,)
    int M, int use_coop,
    float u_weight, float tau, float eta, float lam,
    double r3_f2_ref_flops
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    double ell[4];
    for (int k = 0; k < 4; ++k) {
        ell[k] = (double)ell_bits[m * 4 + k];
        atomicAdd(&stats[k], ell[k]);
    }
    double l_base = 0.10 * ell[0] + 0.15 * ell[1] + 0.25 * ell[2] + 0.50 * ell[3];

    if (!use_coop) {
        for (int k = 0; k < 4; ++k) {
            d_ell_w[m * 4 + k] = D_EXIT_W[k] / (float)M;
            d_ds1_raw[m * 4 + k] = 0.0f;
        }
        atomicAdd(&stats[4], l_base);
        return;
    }

    // Exact per-position FLOPs matching model_r8_082.cost_r8(..., stopper_mode="coop1")
    double n = (double)(pos[m] + 1);
    double p_rows = (double)(para_id[m] - para_first[m] + 1);
    double s_rows = (double)(sent_id[m] - sent_first[m] + 1);

    double base_macs = 1.0 * (12.0 * D * D + 2.0 * n * D) + 4.0 * D * D + (double)(D * V);
    double loop_pf = 20.0 * D * D;
    double loop1_attn = 2.0 * (p_rows + s_rows) * D;
    double loop_other_attn = 4.0 * n * D;

    double c_flops[4];
    double cum = base_macs + loop_pf + loop1_attn;
    c_flops[0] = 2.0 * cum;
    for (int k = 1; k < 4; ++k) {
        cum += loop_pf + loop_other_attn;
        c_flops[k] = 2.0 * cum;
    }
    // Asymmetric FFN 512 / 2048 delta relative to 1024
    double delta_l1  = 2.0 * (double)(N_UP * 2 * D * (FFN_LOOP1 - 4 * D));   // -1,048,576
    double delta_l2p = 2.0 * (double)(N_UP * 2 * D * (FFN_SHARED - 4 * D));  // +2,097,152 / loop
    c_flops[0] += delta_l1;
    c_flops[1] += delta_l1 + delta_l2p;
    c_flops[2] += delta_l1 + 2.0 * delta_l2p;
    c_flops[3] += delta_l1 + 3.0 * delta_l2p;

    // Boundary head + EMA smoothing + 1-stage stopper
    double bhead_flops = 2.0 * (double)(4 * D * BH_DIM + 2 * D + 2 * BH_DIM); // 66,688
    double ema_flops   = 2.0 * (double)(4 * D);                                //  2,048
    double s1_flops    = 2.0 * (double)((STOP1_IN + 4) * STOP_HID) + 2.0 * (double)H * (p_rows + s_rows);
    double extra_flops = bhead_flops + ema_flops + s1_flops;
    for (int k = 0; k < 4; ++k) c_flops[k] += extra_flops;

    double cn[4];
    for (int k = 0; k < 4; ++k) cn[k] = c_flops[k] / r3_f2_ref_flops;

    double inv_M = 1.0 / (double)M;
    double s_val[4], score[4];
    double max_sc = -1e30;
    for (int k = 0; k < 4; ++k) {
        s_val[k] = (double)s_pred[m * 4 + k];
        score[k] = (s_val[k] - (double)lam * cn[k]) / (double)tau;
        if (score[k] > max_sc) max_sc = score[k];
    }
    double pi[4], log_pi[4];
    double sum_e = 0.0;
    for (int k = 0; k < 4; ++k) sum_e += exp(score[k] - max_sc);
    double lse = max_sc + log(sum_e);
    for (int k = 0; k < 4; ++k) {
        log_pi[k] = score[k] - lse;
        pi[k] = exp(log_pi[k]);
    }

    double h_pi_bits = 0.0, soft_cost = 0.0, soft_ell = 0.0, l_route = 0.0;
    double v_k[4];
    for (int k = 0; k < 4; ++k) {
        h_pi_bits -= pi[k] * log_pi[k] * INV_LN2;
        soft_cost += pi[k] * cn[k];
        soft_ell += pi[k] * ell[k];
        l_route += pi[k] * (ell[k] + (double)lam * (cn[k] - 1.0));
        v_k[k] = ell[k] + (double)lam * (cn[k] - 1.0) + (double)eta * (log_pi[k] * INV_LN2);
    }
    l_route -= (double)eta * h_pi_bits;
    double v_mean = 0.0;
    for (int k = 0; k < 4; ++k) v_mean += pi[k] * v_k[k];

    double l_gain = 0.0;
    double g_s[4] = {0.0, 0.0, 0.0, 0.0};
    for (int k = 1; k < 4; ++k) {
        double e = s_val[k] - (ell[0] - ell[k]);
        double ae = fabs(e);
        double hub = (ae <= 1.0) ? (0.5 * e * e) : (ae - 0.5);
        l_gain += hub / 3.0;
        double dhub = (ae <= 1.0) ? e : ((e > 0.0) ? 1.0 : -1.0);
        g_s[k] += (0.2 / 3.0) * dhub;
    }
    for (int k = 0; k < 4; ++k) {
        g_s[k] += (double)u_weight * (pi[k] * (v_k[k] - v_mean) / (double)tau);
    }
    d_ds1_raw[m * 4 + 0] = (float)(-(g_s[1] + g_s[2] + g_s[3]) * inv_M);
    for (int k = 1; k < 4; ++k) d_ds1_raw[m * 4 + k] = (float)(g_s[k] * inv_M);
    for (int k = 0; k < 4; ++k) {
        double w_k = (1.0 - (double)u_weight) * (double)D_EXIT_W[k] + (double)u_weight * pi[k];
        d_ell_w[m * 4 + k] = (float)(w_k * inv_M);
    }

    int best_k = 0;
    double best_sc = s_val[0] - (double)lam * cn[0];
    for (int k = 1; k < 4; ++k) {
        double sc = s_val[k] - (double)lam * cn[k];
        if (sc > best_sc) { best_sc = sc; best_k = k; }
    }
    double total_m = (1.0 - (double)u_weight) * l_base + (double)u_weight * l_route + 0.2 * l_gain;
    atomicAdd(&stats[4], total_m);
    atomicAdd(&stats[5], soft_cost);
    atomicAdd(&stats[6], cn[best_k]);
    atomicAdd(&stats[7], soft_ell);
    atomicAdd(&stats[8], ell[best_k]);
    atomicAdd(&stats[9 + best_k], 1.0);
}

// ---------------- cuBLAS Helpers ----------------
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

static void linear_fwd_ldw(cublasHandle_t h, const float *X, const float *W, float *Y, int M, int N, int K, int ldw, float beta = 0.0f) {
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, ldw, X, K, &beta, Y, N));
}

static void linear_bwd_dx_ldw(cublasHandle_t h, const float *dY, const float *W, float *dX, int M, int N, int K, int ldw, float beta = 0.0f) {
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, W, ldw, dY, N, &beta, dX, K));
}

static void linear_bwd_dw_ldw(cublasHandle_t h, const float *dY, const float *X, float *dW, int M, int N, int K, int ldw) {
    float alpha = 1.0f, beta = 1.0f;
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, X, K, dY, N, &beta, dW, ldw));
}

struct StepDiag {
    double exit_bits[4];
    double obj;
    double soft_cost;
    double hard_cost;
    double soft_ell;
    double hard_ell;
    double hard_ratios[4];
};

static void coop_schedule_host(int step, float &u_w, float &tau, float &eta) {
    if (step <= 512) {
        u_w = 0.8f * (float)step / 512.0f;
        tau = 0.25f;
        eta = 0.02f;
    } else if (step <= 3072) {
        float prog = (float)(step - 512) / 2560.0f;
        u_w = 0.8f;
        tau = 0.25f + (0.03f - 0.25f) * prog;
        eta = 0.02f * (1.0f - prog);
    } else {
        u_w = 0.8f;
        tau = 0.03f;
        eta = 0.0f;
    }
}

static int parse_arm_use_coop(const std::string &arm) {
    if (arm == "r8_warmup" || arm == "r8_base" || arm == "r8_base_noema" || arm == "r8_randema_warmup") return 0;
    if (arm == "r8_full" || arm == "r8_full_noema" || arm == "r8_randema_full") return 1;
    fprintf(stderr, "Unknown arm: %s\n", arm.c_str());
    exit(1);
}

static bool arm_is_noema(const std::string &arm) {
    return arm.find("noema") != std::string::npos;
}

static bool arm_is_randema(const std::string &arm) {
    return arm.find("randema") != std::string::npos;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct RandBoundaryGen {
    bool enabled = false;
    uint64_t seed = 67;
    std::vector<float> h_coarse;   // [L_MAX], P(coarse close at cl)
    std::vector<float> h_fine_nc;  // [L_MAX], P(fine close | not coarse, at fl)

    void init_from_env(bool enable) {
        enabled = enable;
        if (!enabled) return;
        const char *p = std::getenv("R8_HAZARD_BIN");
        if (!p || !*p) {
            fprintf(stderr, "ERROR: R8_HAZARD_BIN env var required for randema arm!\n");
            exit(1);
        }
        const char *s = std::getenv("R8_RAND_SEED");
        if (s && *s) seed = (uint64_t)std::strtoull(s, nullptr, 10);
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open R8_HAZARD_BIN=%s\n", p); exit(1); }
        size_t n = (size_t)f.tellg() / sizeof(float);
        if (n != (size_t)(2 * L_MAX)) {
            fprintf(stderr, "R8_HAZARD_BIN size mismatch: got %zu floats, expected %d\n", n, 2 * L_MAX);
            exit(1);
        }
        f.seekg(0);
        h_coarse.resize(L_MAX);
        h_fine_nc.resize(L_MAX);
        f.read((char*)h_coarse.data(), L_MAX * sizeof(float));
        f.read((char*)h_fine_nc.data(), L_MAX * sizeof(float));
    }

    void generate(
        const std::vector<int> &hseg,
        const std::vector<uint64_t> &pos_keys,
        int B, int T,
        std::vector<uint8_t> &out_cls
    ) const {
        int M = B * T;
        out_cls.assign(M, 0);
        for (int b = 0; b < B; ++b) {
            int base = b * T;
            int fl = 0, cl = 0;
            for (int t = 0; t < T; ++t) {
                int m = base + t;
                if (t > 0 && hseg[m] != hseg[m - 1]) {
                    fl = 0;
                    cl = 0;
                }
                fl = std::min(fl + 1, L_MAX);
                cl = std::min(cl + 1, L_MAX);
                uint64_t h = splitmix64(seed ^ pos_keys[m]);
                double u_c = (double)(h >> 32) / 4294967296.0;
                double u_f = (double)(h & 0xffffffffULL) / 4294967296.0;
                if (u_c < (double)h_coarse[cl - 1]) {
                    out_cls[m] = 2;
                    fl = 0;
                    cl = 0;
                } else if (u_f < (double)h_fine_nc[fl - 1]) {
                    out_cls[m] = 1;
                    fl = 0;
                } else {
                    out_cls[m] = 0;
                }
            }
        }
    }
};


struct BlockActs {
    float *z_in;
    float *ln_mean, *ln_rstd, *h;
    float *Q, *K, *V;
    float *P;
    float *A_merged;
    float *y;
    float *ff_mean, *ff_rstd, *ff_h;
    float *ff_u, *ff_g;
};

// ---------------- H-Net Routing & Causal EMA Smoothing Kernels ----------------
__global__ void hnet_route_fwd_kernel(
    const float *__restrict__ q1, const float *__restrict__ k1,
    const float *__restrict__ q2, const float *__restrict__ k2,
    const float *__restrict__ h,
    const float *__restrict__ w1, const float *__restrict__ w2,
    const float *__restrict__ alpha, const float *__restrict__ beta,
    const int *__restrict__ seg,
    float *__restrict__ p1_out, float *__restrict__ p2_out,
    float *__restrict__ pfine_out, float *__restrict__ pcoarse_out,
    float *__restrict__ dissim1_out, float *__restrict__ dissim2_out,
    uint8_t *__restrict__ cls_out,
    int B, int T
) {
    int m = blockIdx.x;
    if (m >= B * T) return;
    int t = m % T;
    int prev_m = (t == 0 || seg[m] != seg[m - 1]) ? m : (m - 1);

    int tid = threadIdx.x; // 0..255
    __shared__ float s_dot1, s_nq1, s_nk1, s_dot2, s_nq2, s_nk2;
    __shared__ float s_lin1[8], s_lin2[8];

    // Linear terms: dot(h[m], w1), dot(h[m], w2) across 256 threads
    float hv = h[m * D + tid];
    float l1 = warp_reduce_sum(hv * w1[tid]);
    float l2 = warp_reduce_sum(hv * w2[tid]);
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_lin1[warp] = l1; s_lin2[warp] = l2; }

    // Cosine terms on warp 0 (32 threads = BH_DIM)
    if (tid < BH_DIM) {
        float q1v = q1[m * BH_DIM + tid];
        float k1v = k1[prev_m * BH_DIM + tid];
        float q2v = q2[m * BH_DIM + tid];
        float k2v = k2[prev_m * BH_DIM + tid];
        float d1 = warp_reduce_sum(q1v * k1v);
        float qq1 = warp_reduce_sum(q1v * q1v);
        float kk1 = warp_reduce_sum(k1v * k1v);
        float d2 = warp_reduce_sum(q2v * k2v);
        float qq2 = warp_reduce_sum(q2v * q2v);
        float kk2 = warp_reduce_sum(k2v * k2v);
        if (tid == 0) {
            s_dot1 = d1; s_nq1 = sqrtf(qq1 + COS_EPS); s_nk1 = sqrtf(kk1 + COS_EPS);
            s_dot2 = d2; s_nq2 = sqrtf(qq2 + COS_EPS); s_nk2 = sqrtf(kk2 + COS_EPS);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float lin1 = 0.0f, lin2 = 0.0f;
        for (int w = 0; w < 8; ++w) { lin1 += s_lin1[w]; lin2 += s_lin2[w]; }
        float cos1 = s_dot1 / (s_nq1 * s_nk1);
        float cos2 = s_dot2 / (s_nq2 * s_nk2);
        float dis1 = 0.5f * (1.0f - cos1);
        float dis2 = 0.5f * (1.0f - cos2);
        float z1 = alpha[0] * dis1 + beta[0] + lin1;
        float z2 = alpha[1] * dis2 + beta[1] + lin2;
        float p1 = 1.0f / (1.0f + expf(-z1));
        float p2 = 1.0f / (1.0f + expf(-z2));
        p1_out[m] = p1;
        p2_out[m] = p2;
        pfine_out[m] = p1 + p2 - p1 * p2;
        pcoarse_out[m] = p2;
        dissim1_out[m] = dis1;
        dissim2_out[m] = dis2;
        cls_out[m] = (p2 > 0.5f) ? 2 : ((p1 > 0.5f) ? 1 : 0);
    }
}

__global__ void add_ratio_grad_kernel(float *dp_fine, float *dp_coarse, float c1, float c2, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) {
        dp_fine[m] += c1;
        dp_coarse[m] += c2;
    }
}

__global__ void hnet_route_bwd_dz_kernel(
    const float *__restrict__ p1, const float *__restrict__ p2,
    const float *__restrict__ dp_fine, const float *__restrict__ dp_coarse,
    float *__restrict__ dz1_out, float *__restrict__ dz2_out,
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) {
        float v1 = p1[m], v2 = p2[m];
        float dpf = dp_fine[m], dpc = dp_coarse[m];
        float dp1 = dpf * (1.0f - v2);
        float dp2 = dpc + dpf * (1.0f - v1);
        dz1_out[m] = dp1 * v1 * (1.0f - v1);
        dz2_out[m] = dp2 * v2 * (1.0f - v2);
    }
}

__global__ void hnet_route_bwd_ab_kernel(
    const float *__restrict__ dz1, const float *__restrict__ dz2,
    const float *__restrict__ dis1, const float *__restrict__ dis2,
    float *__restrict__ d_alpha, float *__restrict__ d_beta,
    int M
) {
    // 1 block of 256 threads
    int tid = threadIdx.x;
    double sa1 = 0.0, sa2 = 0.0, sb1 = 0.0, sb2 = 0.0;
    for (int m = tid; m < M; m += 256) {
        double z1 = (double)dz1[m], z2 = (double)dz2[m];
        sa1 += z1 * (double)dis1[m];
        sa2 += z2 * (double)dis2[m];
        sb1 += z1;
        sb2 += z2;
    }
    sa1 = warp_reduce_sum_d(sa1); sa2 = warp_reduce_sum_d(sa2);
    sb1 = warp_reduce_sum_d(sb1); sb2 = warp_reduce_sum_d(sb2);
    __shared__ double sh[4][8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { sh[0][warp] = sa1; sh[1][warp] = sa2; sh[2][warp] = sb1; sh[3][warp] = sb2; }
    __syncthreads();
    if (tid == 0) {
        double a1 = 0.0, a2 = 0.0, b1 = 0.0, b2 = 0.0;
        for (int w = 0; w < 8; ++w) { a1 += sh[0][w]; a2 += sh[1][w]; b1 += sh[2][w]; b2 += sh[3][w]; }
        d_alpha[0] += (float)a1; d_alpha[1] += (float)a2;
        d_beta[0]  += (float)b1; d_beta[1]  += (float)b2;
    }
}

__global__ void hnet_route_bwd_lin_dw_kernel(
    const float *__restrict__ h,
    const float *__restrict__ dz1, const float *__restrict__ dz2,
    float *__restrict__ dw1, float *__restrict__ dw2,
    int M
) {
    int d = blockIdx.x;
    if (d >= D) return;
    int tid = threadIdx.x;
    double s1 = 0.0, s2 = 0.0;
    for (int m = tid; m < M; m += 256) {
        double hv = (double)h[m * D + d];
        s1 += (double)dz1[m] * hv;
        s2 += (double)dz2[m] * hv;
    }
    s1 = warp_reduce_sum_d(s1);
    s2 = warp_reduce_sum_d(s2);
    __shared__ double sh1[8], sh2[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { sh1[warp] = s1; sh2[warp] = s2; }
    __syncthreads();
    if (tid == 0) {
        double t1 = 0.0, t2 = 0.0;
        for (int w = 0; w < 8; ++w) { t1 += sh1[w]; t2 += sh2[w]; }
        dw1[d] += (float)t1;
        dw2[d] += (float)t2;
    }
}

__global__ void hnet_route_bwd_lin_dh_kernel(
    const float *__restrict__ dz1, const float *__restrict__ dz2,
    const float *__restrict__ w1, const float *__restrict__ w2,
    float *__restrict__ dh_out,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * D) {
        int m = idx / D;
        int d = idx % D;
        dh_out[idx] = dz1[m] * w1[d] + dz2[m] * w2[d];
    }
}

__global__ void hnet_route_bwd_qk_kernel(
    const float *__restrict__ q, const float *__restrict__ k,
    const int *__restrict__ seg,
    const float *__restrict__ alpha_ptr, int ch_idx,
    const float *__restrict__ dz,
    float *__restrict__ dq_out, float *__restrict__ dk_prev_out,
    int B, int T
) {
    // 1 warp (32 threads = BH_DIM) per position m
    int m = blockIdx.x;
    if (m >= B * T) return;
    int r = threadIdx.x; // 0..31
    int t = m % T;
    int prev_m = (t == 0 || seg[m] != seg[m - 1]) ? m : (m - 1);

    float qv = q[m * BH_DIM + r];
    float kv = k[prev_m * BH_DIM + r];
    float dot = warp_reduce_sum(qv * kv);
    float qq  = warp_reduce_sum(qv * qv);
    float kk  = warp_reduce_sum(kv * kv);
    dot = __shfl_sync(0xffffffff, dot, 0);
    qq  = __shfl_sync(0xffffffff, qq, 0);
    kk  = __shfl_sync(0xffffffff, kk, 0);

    float nq2 = qq + COS_EPS;
    float nk2 = kk + COS_EPS;
    float inv_nq_nk = rsqrtf(nq2 * nk2);
    float cos_v = dot * inv_nq_nk;
    float d_cos = -0.5f * alpha_ptr[ch_idx] * dz[m];

    dq_out[m * BH_DIM + r]      = d_cos * (kv * inv_nq_nk - (cos_v / nq2) * qv);
    dk_prev_out[m * BH_DIM + r] = d_cos * (qv * inv_nq_nk - (cos_v / nk2) * kv);
}

__global__ void hnet_route_gather_dk_kernel(
    const float *__restrict__ dk_prev, const int *__restrict__ seg,
    float *__restrict__ dk_out, int B, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int M = B * T;
    if (idx >= M * BH_DIM) return;
    int m = idx / BH_DIM;
    int r = idx % BH_DIM;
    int t = m % T;
    bool is_start = (t == 0 || seg[m] != seg[m - 1]);
    bool next_cont = (t + 1 < T && seg[m + 1] == seg[m]);
    float val = 0.0f;
    if (is_start) val += dk_prev[m * BH_DIM + r];
    if (next_cont) val += dk_prev[(m + 1) * BH_DIM + r];
    dk_out[idx] = val;
}

__global__ void ema_smooth_fwd_kernel(
    const float *__restrict__ A_raw,
    const float *__restrict__ p_eff,
    const int *__restrict__ seg,
    float *__restrict__ S_ema,
    float *__restrict__ A_out,
    int B, int T, float gamma
) {
    int b = blockIdx.x;
    int d = threadIdx.x; // 0..255
    if (b >= B || d >= D) return;
    float s_prev = 0.0f;
    int base = b * T;
    for (int t = 0; t < T; ++t) {
        int m = base + t;
        bool is_start = (t == 0 || seg[m] != seg[m - 1]);
        float a = A_raw[m * D + d];
        float s;
        if (is_start) {
            s = a;
        } else {
            float g = p_eff[m - 1];
            s = g * a + (1.0f - g) * s_prev;
        }
        S_ema[m * D + d] = s;
        A_out[m * D + d] = (1.0f - gamma) * a + gamma * s;
        s_prev = s;
    }
}

__global__ void ema_smooth_bwd_kernel(
    const float *__restrict__ dA_out,
    const float *__restrict__ A_raw,
    const float *__restrict__ S_ema,
    const float *__restrict__ p_eff,
    const int *__restrict__ seg,
    float *__restrict__ dA_raw,
    float *__restrict__ dp_eff,
    int B, int T, float gamma
) {
    int b = blockIdx.x;
    int d = threadIdx.x; // 0..255
    if (b >= B || d >= D) return;
    __shared__ double sh_sum[8];
    int lane = d & 31, warp = d >> 5;
    int base = b * T;

    float ds_next = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        int m = base + t;
        bool is_start = (t == 0 || seg[m] != seg[m - 1]);
        bool next_is_start = (t + 1 >= T || seg[m + 1] != seg[m]);

        float d_ao = dA_out[m * D + d];
        float ds = gamma * d_ao;
        if (!next_is_start) {
            ds += (1.0f - p_eff[m]) * ds_next;
        }
        float g = is_start ? 1.0f : p_eff[m - 1];
        dA_raw[m * D + d] = (1.0f - gamma) * d_ao + g * ds;

        if (!is_start) {
            double contrib = (double)ds * ((double)A_raw[m * D + d] - (double)S_ema[(m - 1) * D + d]);
            contrib = warp_reduce_sum_d(contrib);
            if (lane == 0) sh_sum[warp] = contrib;
            __syncthreads();
            if (d == 0) {
                double tot = 0.0;
                for (int w = 0; w < 8; ++w) tot += sh_sum[w];
                dp_eff[m - 1] += (float)tot;
            }
            __syncthreads();
        }
        ds_next = ds;
    }
}


struct R7Engine {
    cublasHandle_t cublas;
    int max_B, max_T, max_M;
    float ema_gamma = EMA_GAMMA;

    float *d_params, *d_grads, *d_m, *d_v;
    float *d_pe;
    ModelPtrs W, dW;

    int *d_x, *d_y, *d_seg, *d_pos;
    int *d_para_id, *d_sent_id, *d_para_first, *d_sent_first;
    int *d_sent_parent_para;
    int *d_n_para_closed, *d_n_sent_closed, *d_n_para_open, *d_n_sent_open;
    uint8_t *d_depths;

    BlockActs acts[N_SLOTS];
    float *d_ema_Araw[N_UP], *d_ema_S[N_UP];

    float *d_z_bot;
    float *d_mem_ln_mean[N_UP], *d_mem_ln_rstd[N_UP], *d_mem_h[N_UP];
    float *d_K_word[N_UP], *d_V_word[N_UP];
    float *d_dK_word[N_UP], *d_dV_word[N_UP];

    // H-Net Boundary head activations
    float *d_bh_ln_mean, *d_bh_ln_rstd, *d_bh_h;
    float *d_bh_q1, *d_bh_k1, *d_bh_q2, *d_bh_k2;
    float *d_bh_p1, *d_bh_p2, *d_bh_pfine, *d_bh_pcoarse;
    float *d_bh_dis1, *d_bh_dis2;
    uint8_t *d_bh_cls;
    float *d_bh_dpfine, *d_bh_dpcoarse, *d_bh_dz1, *d_bh_dz2;
    float *d_bh_dq, *d_bh_dkprev, *d_bh_dk;

    float *d_K_para_open, *d_V_para_open, *d_K_para_closed, *d_V_para_closed;
    float *d_K_sent_open, *d_V_sent_open, *d_K_sent_closed, *d_V_sent_closed;
    float *d_dK_unit_open, *d_dV_unit_open, *d_dK_unit_closed, *d_dV_unit_closed;

    float *d_log_alpha, *d_log_beta;
    float *d_dlog_alpha, *d_dlog_beta;

    float *d_exit_z[N_LOOP];
    float *d_exit_mean[N_LOOP], *d_exit_rstd[N_LOOP];
    float *d_exit_state[N_LOOP];
    float *d_h0_state;
    float *d_logits;

    float *d_tmp_MD1, *d_tmp_MD2, *d_tmp_MD3;
    float *d_tmp_MFFN;
    float *d_tmp_S;
    float *d_tmp_A;
    float *d_dz, *d_dy_buf;
    float *d_dQ, *d_dK, *d_dV;

    double *d_exit_loss_sum;
    double *d_pos_wloss_bits;
    double *d_norm_blocks;
    int *d_nonfinite;

    double *d_eval_losses4, *d_eval_ent1;
    float *d_eval_maxp1, *d_eval_margin1, *d_eval_delta1;
    float *d_eval_hpara, *d_eval_hsent;

    // 1-stage zero-tax stopper & coop loss buffers
    int use_coop = 0;
    float *d_s1_feat, *d_s1_h, *d_s1_act, *d_s1_raw, *d_s_pred;
    float *d_ds1_raw, *d_ds1_act, *d_ds1_h, *d_ds1_feat;
    float *d_ell_bits, *d_lse_max, *d_lse_invsum, *d_ell_w;
    double *d_stats;

    void alloc(int B, int T, int coop_flag = 0) {
        max_B = B; max_T = T; max_M = B * T;
        use_coop = coop_flag;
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

        size_t sz_Mi = (size_t)max_M * sizeof(int);
        CUDA_CHECK(cudaMalloc(&d_x, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_y, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_seg, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_pos, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_para_id, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_sent_id, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_para_first, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_sent_first, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_sent_parent_para, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_n_para_closed, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_n_sent_closed, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_n_para_open, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_n_sent_open, sz_Mi));
        CUDA_CHECK(cudaMalloc(&d_depths, (size_t)max_M));

        size_t sz_MD = (size_t)max_M * D * sizeof(float);
        size_t sz_M  = (size_t)max_M * sizeof(float);
        size_t sz_MBH = (size_t)max_M * BH_DIM * sizeof(float);
        size_t sz_MFFN = (size_t)max_M * FFN_SHARED * sizeof(float);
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
            CUDA_CHECK(cudaMalloc(&d_ema_Araw[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_ema_S[u], sz_MD));
        }

        CUDA_CHECK(cudaMalloc(&d_z_bot, sz_MD));
        for (int u = 0; u < N_UP; ++u) {
            CUDA_CHECK(cudaMalloc(&d_mem_ln_mean[u], sz_M));
            CUDA_CHECK(cudaMalloc(&d_mem_ln_rstd[u], sz_M));
            CUDA_CHECK(cudaMalloc(&d_mem_h[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_K_word[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_V_word[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_dK_word[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_dV_word[u], sz_MD));
        }

        CUDA_CHECK(cudaMalloc(&d_bh_ln_mean, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_ln_rstd, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_h, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_bh_q1, sz_MBH));
        CUDA_CHECK(cudaMalloc(&d_bh_k1, sz_MBH));
        CUDA_CHECK(cudaMalloc(&d_bh_q2, sz_MBH));
        CUDA_CHECK(cudaMalloc(&d_bh_k2, sz_MBH));
        CUDA_CHECK(cudaMalloc(&d_bh_p1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_p2, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_pfine, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_pcoarse, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dis1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dis2, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_cls, (size_t)max_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dpfine, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dpcoarse, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dz1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dz2, sz_M));
        CUDA_CHECK(cudaMalloc(&d_bh_dq, sz_MBH));
        CUDA_CHECK(cudaMalloc(&d_bh_dkprev, sz_MBH));
        CUDA_CHECK(cudaMalloc(&d_bh_dk, sz_MBH));

        CUDA_CHECK(cudaMalloc(&d_K_para_open, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_V_para_open, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_K_para_closed, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_V_para_closed, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_K_sent_open, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_V_sent_open, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_K_sent_closed, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_V_sent_closed, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dK_unit_open, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dV_unit_open, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dK_unit_closed, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dV_unit_closed, sz_MD));

        CUDA_CHECK(cudaMalloc(&d_log_alpha, sz_P));
        CUDA_CHECK(cudaMalloc(&d_log_beta, sz_P));
        CUDA_CHECK(cudaMalloc(&d_dlog_alpha, sz_P));
        CUDA_CHECK(cudaMalloc(&d_dlog_beta, sz_P));

        for (int k = 0; k < N_LOOP; ++k) {
            CUDA_CHECK(cudaMalloc(&d_exit_z[k], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_exit_mean[k], sz_M));
            CUDA_CHECK(cudaMalloc(&d_exit_rstd[k], sz_M));
            CUDA_CHECK(cudaMalloc(&d_exit_state[k], sz_MD));
        }
        CUDA_CHECK(cudaMalloc(&d_h0_state, sz_MD));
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
        CUDA_CHECK(cudaMalloc(&d_pos_wloss_bits, (size_t)max_M * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_norm_blocks, 256 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_nonfinite, sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_eval_losses4, (size_t)max_M * 4 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_eval_ent1, (size_t)max_M * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_eval_maxp1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_margin1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_delta1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_hpara, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_hsent, sz_M));

        CUDA_CHECK(cudaMalloc(&d_s1_feat, (size_t)max_M * STOP1_IN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s1_h, (size_t)max_M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s1_act, (size_t)max_M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s1_raw, (size_t)max_M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s_pred, (size_t)max_M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ds1_raw, (size_t)max_M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ds1_act, (size_t)max_M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ds1_h, (size_t)max_M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ds1_feat, (size_t)max_M * STOP1_IN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ell_bits, (size_t)max_M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lse_max, (size_t)4 * max_M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lse_invsum, (size_t)4 * max_M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ell_w, (size_t)max_M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stats, 13 * sizeof(double)));
    }

    void upload_tokens(
        const std::vector<int> &hx, const std::vector<int> &hy,
        const std::vector<int> &hseg, const std::vector<int> &hpos,
        int B, int T
    ) {
        size_t sz = (size_t)B * T * sizeof(int);
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y, hy.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seg, hseg.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, hpos.data(), sz, cudaMemcpyHostToDevice));
    }

    void upload_boundaries(const BoundaryHost &bh, int B, int T) {
        size_t sz = (size_t)B * T * sizeof(int);
        CUDA_CHECK(cudaMemcpy(d_para_id, bh.para_id.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sent_id, bh.sent_id.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_para_first, bh.para_first.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sent_first, bh.sent_first.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sent_parent_para, bh.sent_parent_para.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_para_closed, bh.n_para_closed.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_sent_closed, bh.n_sent_closed.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_para_open, bh.n_para_open.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_sent_open, bh.n_sent_open.data(), sz, cudaMemcpyHostToDevice));
    }

    void bottom_block_fwd(int blk_id, int slot, const float *z_in, float *z_out, int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        BlockPtrs &bp = W.blk[blk_id];
        BlockActs &ac = acts[slot];

        CUDA_CHECK(cudaMemcpy(ac.z_in, z_in, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        layernorm_fwd_kernel<<<M, 256>>>(z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);

        linear_fwd(cublas, ac.h, bp.q_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.Q, B, T);
        linear_fwd(cublas, ac.h, bp.k_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.K, B, T);
        linear_fwd(cublas, ac.h, bp.v_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.V, B, T);

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &scale,
            ac.K, HD, (long long)T * HD,
            ac.Q, HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));

        word_softmax_fwd_kernel<<<B * H * T, 256>>>(
            d_tmp_S, d_seg, nullptr, nullptr, nullptr, nullptr, ac.P, B, T, 0);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HD, T, T, &one,
            ac.V, HD, (long long)T * HD,
            ac.P, T,  (long long)T * T,
            &zero, d_tmp_A, HD, (long long)T * HD, B * H));

        merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, ac.A_merged, B, T);
        linear_fwd(cublas, ac.A_merged, bp.o_w, d_tmp_MD1, M, D, D);
        add_kernel<<<g_MD, 256>>>(z_in, d_tmp_MD1, ac.y, n_MD);

        layernorm_fwd_kernel<<<M, 256>>>(ac.y, bp.ff_ln_w, bp.ff_ln_b, ac.ff_h, ac.ff_mean, ac.ff_rstd, M);
        linear_fwd(cublas, ac.ff_h, bp.ff1_w, ac.ff_u, M, FFN_BOT, D);
        int n_MFFN = M * FFN_BOT;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(ac.ff_u, ac.ff_g, n_MFFN);
        linear_fwd(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, FFN_BOT);
        add_kernel<<<g_MD, 256>>>(ac.y, d_tmp_MD1, z_out, n_MD);
    }

    void shared_block_fwd(int u, int k, const float *z_in, float *z_out, int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int blk_id = N_BOT + u;
        int slot = N_BOT + k * N_UP + u;
        BlockPtrs &bp = W.blk[blk_id];
        BlockActs &ac = acts[slot];

        CUDA_CHECK(cudaMemcpy(ac.z_in, z_in, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        layernorm_fwd_kernel<<<M, 256>>>(z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);
        linear_fwd(cublas, ac.h, bp.q_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.Q, B, T);

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;

        if (k == 0 && u == 0) {
            hier_attn_fwd_kernel<<<B * H * T, 256>>>(
                ac.Q, d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed,
                d_para_id, d_para_first, d_n_para_open, d_n_para_closed,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                d_log_alpha, ac.P, d_tmp_A, B, T, 0, 0, scale);
        } else if (k == 0 && u == 1) {
            hier_attn_fwd_kernel<<<B * H * T, 256>>>(
                ac.Q, d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed,
                d_sent_id, d_sent_first, d_n_sent_open, d_n_sent_closed,
                d_sent_parent_para, d_para_id, d_n_para_open, d_n_para_closed, d_log_alpha,
                d_log_beta, ac.P, d_tmp_A, B, T, 1, 1, scale);
        } else {
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                T, T, HD, &scale,
                d_K_word[u], HD, (long long)T * HD,
                ac.Q,        HD, (long long)T * HD,
                &zero, d_tmp_S, T, (long long)T * T, B * H));

            int use_bias = (k == 1) ? 1 : 0;
            word_softmax_fwd_kernel<<<B * H * T, 256>>>(
                d_tmp_S, d_seg, d_sent_id, d_n_sent_open, d_n_sent_closed,
                use_bias ? d_log_beta : nullptr, ac.P, B, T, use_bias);

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, T, T, &one,
                d_V_word[u], HD, (long long)T * HD,
                ac.P,        T,  (long long)T * T,
                &zero, d_tmp_A, HD, (long long)T * HD, B * H));
        }

        if (k == 0) {
            merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, d_ema_Araw[u], B, T);
            const float *p_eff = (u == 0) ? d_bh_pcoarse : d_bh_pfine;
            ema_smooth_fwd_kernel<<<B, D>>>(d_ema_Araw[u], p_eff, d_seg, d_ema_S[u], ac.A_merged, B, T, ema_gamma);
        } else {
            merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, ac.A_merged, B, T);
        }

        linear_fwd(cublas, ac.A_merged, bp.o_w, d_tmp_MD1, M, D, D);
        add_kernel<<<g_MD, 256>>>(ac.z_in, d_tmp_MD1, ac.y, n_MD);

        layernorm_fwd_kernel<<<M, 256>>>(ac.y, bp.ff_ln_w, bp.ff_ln_b, ac.ff_h, ac.ff_mean, ac.ff_rstd, M);
        int active_ffn = (k == 0) ? FFN_LOOP1 : FFN_SHARED;
        linear_fwd(cublas, ac.ff_h, bp.ff1_w, ac.ff_u, M, active_ffn, D);
        int n_MFFN = M * active_ffn;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(ac.ff_u, ac.ff_g, n_MFFN);
        if (k == 0) {
            linear_fwd_ldw(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, active_ffn, FFN_SHARED);
        } else {
            linear_fwd(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, active_ffn);
        }
        add_kernel<<<g_MD, 256>>>(ac.y, d_tmp_MD1, z_out, n_MD);
    }

    void forward_bottom_head_wordkv(int B, int T, std::vector<uint8_t> &h_cls, bool compute_h0 = false) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, M);
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;
        for (int i = 0; i < N_BOT; ++i) {
            bottom_block_fwd(i, i, cur_z, nxt_z, B, T);
            std::swap(cur_z, nxt_z);
        }
        CUDA_CHECK(cudaMemcpy(d_z_bot, cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        if (compute_h0) {
            layernorm_fwd_kernel<<<M, 256>>>(d_z_bot, W.out_w, W.out_b, d_h0_state, d_exit_mean[0], d_exit_rstd[0], M);
        }

        // H-Net Boundary head
        layernorm_fwd_kernel<<<M, 256>>>(d_z_bot, W.bh.ln_w, W.bh.ln_b, d_bh_h, d_bh_ln_mean, d_bh_ln_rstd, M);
        linear_fwd(cublas, d_bh_h, W.bh.wq1, d_bh_q1, M, BH_DIM, D);
        linear_fwd(cublas, d_bh_h, W.bh.wk1, d_bh_k1, M, BH_DIM, D);
        linear_fwd(cublas, d_bh_h, W.bh.wq2, d_bh_q2, M, BH_DIM, D);
        linear_fwd(cublas, d_bh_h, W.bh.wk2, d_bh_k2, M, BH_DIM, D);
        hnet_route_fwd_kernel<<<M, 256>>>(
            d_bh_q1, d_bh_k1, d_bh_q2, d_bh_k2, d_bh_h,
            W.bh.w1, W.bh.w2, W.bh.alpha, W.bh.beta, d_seg,
            d_bh_p1, d_bh_p2, d_bh_pfine, d_bh_pcoarse, d_bh_dis1, d_bh_dis2, d_bh_cls,
            B, T);

        h_cls.resize(M);
        CUDA_CHECK(cudaMemcpy(h_cls.data(), d_bh_cls, (size_t)M, cudaMemcpyDeviceToHost));

        // Shared word KV written ONCE from d_z_bot
        for (int u = 0; u < N_UP; ++u) {
            BlockPtrs &bp = W.blk[N_BOT + u];
            layernorm_fwd_kernel<<<M, 256>>>(d_z_bot, bp.ln_w, bp.ln_b, d_mem_h[u], d_mem_ln_mean[u], d_mem_ln_rstd[u], M);
            linear_fwd(cublas, d_mem_h[u], bp.k_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_K_word[u], B, T);
            linear_fwd(cublas, d_mem_h[u], bp.v_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_V_word[u], B, T);
        }
    }

    void forward_upper_from_wordkv(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        build_unit_kv_fwd_kernel<<<B * H, HD>>>(
            d_K_word[0], d_V_word[0], d_para_id, d_n_para_open, d_n_para_closed,
            d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed, B, T);
        build_unit_kv_fwd_kernel<<<B * H, HD>>>(
            d_K_word[1], d_V_word[1], d_sent_id, d_n_sent_open, d_n_sent_closed,
            d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed, B, T);

        CUDA_CHECK(cudaMemcpy(d_tmp_MD2, d_z_bot, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;
        for (int k = 0; k < N_LOOP; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(cur_z, W.step_emb + k * D, nxt_z, M);
            std::swap(cur_z, nxt_z);
            for (int u = 0; u < N_UP; ++u) {
                shared_block_fwd(u, k, cur_z, nxt_z, B, T);
                std::swap(cur_z, nxt_z);
            }
            CUDA_CHECK(cudaMemcpy(d_exit_z[k], cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
            layernorm_fwd_kernel<<<M, 256>>>(d_exit_z[k], W.out_w, W.out_b, d_exit_state[k], d_exit_mean[k], d_exit_rstd[k], M);
            linear_fwd(cublas, d_exit_state[k], W.emb_w, d_logits + (size_t)k * M * V, M, V, D);
            if (k == 0) {
                int gM = (M + 255) / 256;
                hier_attn_entropy_kernel<<<gM, 256>>>(
                    acts[N_BOT + 0].P, d_log_alpha, d_para_first, d_para_id, d_eval_hpara, B, T);
                hier_attn_entropy_kernel<<<gM, 256>>>(
                    acts[N_BOT + 1].P, d_log_beta, d_sent_first, d_sent_id, d_eval_hsent, B, T);
                if (use_coop) {
                    pack_stop1_feat_kernel<<<(M * STOP1_IN + 255) / 256, 256>>>(
                        d_exit_state[0], d_eval_hpara, d_eval_hsent, d_s1_feat, M);
                    linear_fwd(cublas, d_s1_feat, W.stop_w1, d_s1_h, M, STOP_HID, STOP1_IN);
                    add_bias_2d_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_s1_h, W.stop_b1, M, STOP_HID);
                    gelu_fwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_s1_h, d_s1_act, M * STOP_HID);
                    linear_fwd(cublas, d_s1_act, W.stop_w2, d_s1_raw, M, 4, STOP_HID);
                    add_bias_2d_kernel<<<(M * 4 + 255) / 256, 256>>>(d_s1_raw, W.stop_b2, M, 4);
                    sub_col0_4_kernel<<<gM, 256>>>(d_s1_raw, d_s_pred, M);
                } else {
                    CUDA_CHECK(cudaMemset(d_s_pred, 0, (size_t)M * 4 * sizeof(float)));
                }
            }
        }
    }

    void forward_var_depth_mj(int B, int T, const uint8_t *h_depths) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        CUDA_CHECK(cudaMemcpy(d_depths, h_depths, (size_t)M, cudaMemcpyHostToDevice));

        build_unit_kv_fwd_kernel<<<B * H, HD>>>(
            d_K_word[0], d_V_word[0], d_para_id, d_n_para_open, d_n_para_closed,
            d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed, B, T);
        build_unit_kv_fwd_kernel<<<B * H, HD>>>(
            d_K_word[1], d_V_word[1], d_sent_id, d_n_sent_open, d_n_sent_closed,
            d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed, B, T);

        float *z_for_m = d_exit_z[0];
        CUDA_CHECK(cudaMemcpy(z_for_m, d_z_bot, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;

        for (int k = 0; k < N_LOOP; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(z_for_m, W.step_emb + k * D, nxt_z, M);
            float *tmp_in = nxt_z;
            float *tmp_out = cur_z;
            for (int u = 0; u < N_UP; ++u) {
                shared_block_fwd(u, k, tmp_in, tmp_out, B, T);
                std::swap(tmp_in, tmp_out);
            }
            select_active_z_kernel<<<g_MD, 256>>>(tmp_in, z_for_m, d_depths, d_exit_z[1], M, k);
            CUDA_CHECK(cudaMemcpy(z_for_m, d_exit_z[1], (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        layernorm_fwd_kernel<<<M, 256>>>(z_for_m, W.out_w, W.out_b, d_exit_state[0], d_exit_mean[0], d_exit_rstd[0], M);
        linear_fwd(cublas, d_exit_state[0], W.emb_w, d_logits, M, V, D);

        CUDA_CHECK(cudaMemcpy(d_tmp_MD2, d_z_bot, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        cur_z = d_tmp_MD2; nxt_z = d_tmp_MD3;
        for (int k = 0; k < 2; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(cur_z, W.step_emb + k * D, nxt_z, M);
            std::swap(cur_z, nxt_z);
            for (int u = 0; u < N_UP; ++u) {
                shared_block_fwd(u, k, cur_z, nxt_z, B, T);
                std::swap(cur_z, nxt_z);
            }
        }
        layernorm_fwd_kernel<<<M, 256>>>(cur_z, W.out_w, W.out_b, d_exit_state[1], d_exit_mean[1], d_exit_rstd[1], M);
        linear_fwd(cublas, d_exit_state[1], W.emb_w, d_logits + (size_t)M * V, M, V, D);
    }

    void compute_loss_bits(int B, int T, double exit_losses_bits[4], bool write_grad) {
        int M = B * T;
        CUDA_CHECK(cudaMemset(d_exit_loss_sum, 0, 4 * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_pos_wloss_bits, 0, (size_t)M * sizeof(double)));
        ce_softmax_r6a_kernel<<<4 * M, 256>>>(d_logits, d_y, d_exit_loss_sum, d_pos_wloss_bits, M, write_grad ? 1 : 0);
        if (exit_losses_bits) {
            double h_sum[4];
            CUDA_CHECK(cudaMemcpy(h_sum, d_exit_loss_sum, 4 * sizeof(double), cudaMemcpyDeviceToHost));
            for (int k = 0; k < 4; ++k) exit_losses_bits[k] = h_sum[k] / (double)M;
        }
    }

    StepDiag compute_loss_r8(int B, int T, float u_w, float tau, float eta, float lam, double r3_ref, bool write_grad) {
        int M = B * T;
        CUDA_CHECK(cudaMemset(d_stats, 0, 13 * sizeof(double)));
        ce_fwd_bits_kernel<<<4 * M, 256>>>(d_logits, d_y, d_ell_bits, d_lse_max, d_lse_invsum, M);
        r8_coop_loss_grad_kernel<<<(M + 255) / 256, 256>>>(
            d_ell_bits, d_s_pred, d_pos, d_para_id, d_para_first, d_sent_id, d_sent_first,
            d_ell_w, d_ds1_raw, d_stats, M, use_coop, u_w, tau, eta, lam, r3_ref);
        if (write_grad) {
            ce_bwd_bits_kernel<<<4 * M, 256>>>(d_logits, d_y, d_lse_max, d_lse_invsum, d_ell_w, M);
        }
        double hs[13];
        CUDA_CHECK(cudaMemcpy(hs, d_stats, 13 * sizeof(double), cudaMemcpyDeviceToHost));
        StepDiag dg{};
        for (int k = 0; k < 4; ++k) dg.exit_bits[k] = hs[k] / (double)M;
        dg.obj = hs[4] / (double)M;
        dg.soft_cost = hs[5] / (double)M;
        dg.hard_cost = hs[6] / (double)M;
        dg.soft_ell = hs[7] / (double)M;
        dg.hard_ell = hs[8] / (double)M;
        for (int k = 0; k < 4; ++k) dg.hard_ratios[k] = hs[9 + k] / (double)M;
        return dg;
    }

    void bottom_block_bwd(int blk_id, int slot, int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int n_MFFN = M * FFN_BOT;
        BlockPtrs &bp  = W.blk[blk_id];
        BlockPtrs &dbp = dW.blk[blk_id];
        BlockActs &ac  = acts[slot];

        CUDA_CHECK(cudaMemcpy(d_dy_buf, d_dz, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        linear_bwd_dw(cublas, d_dz, ac.ff_g, dbp.ff2_w, M, D, FFN_BOT);
        linear_bwd_dx(cublas, d_dz, bp.ff2_w, d_tmp_MFFN, M, D, FFN_BOT, 0.0f);
        gelu_bwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(d_tmp_MFFN, ac.ff_u, d_tmp_MFFN, n_MFFN);
        linear_bwd_dw(cublas, d_tmp_MFFN, ac.ff_h, dbp.ff1_w, M, FFN_BOT, D);
        linear_bwd_dx(cublas, d_tmp_MFFN, bp.ff1_w, d_tmp_MD1, M, FFN_BOT, D, 0.0f);
        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, ac.y, ac.ff_mean, ac.ff_rstd, dbp.ff_ln_w, dbp.ff_ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, ac.y, bp.ff_ln_w, ac.ff_mean, ac.ff_rstd, d_dy_buf, M, 1);

        CUDA_CHECK(cudaMemcpy(d_dz, d_dy_buf, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        linear_bwd_dw(cublas, d_dy_buf, ac.A_merged, dbp.o_w, M, D, D);
        linear_bwd_dx(cublas, d_dy_buf, bp.o_w, d_tmp_MD1, M, D, D, 0.0f);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_A, B, T);

        float one = 1.0f, zero = 0.0f;
        float scale = 1.0f / sqrtf((float)HD);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            HD, T, T, &one,
            d_tmp_A, HD, (long long)T * HD,
            ac.P,    T,  (long long)T * T,
            &zero, d_dV, HD, (long long)T * HD, B * H));

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &one,
            ac.V,    HD, (long long)T * HD,
            d_tmp_A, HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));

        word_softmax_bwd_kernel<<<B * H * T, 256>>>(ac.P, d_tmp_S, d_seg, nullptr, d_tmp_S, nullptr, B, T, 0);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HD, T, T, &scale,
            ac.K,    HD, (long long)T * HD,
            d_tmp_S, T,  (long long)T * T,
            &zero, d_dQ, HD, (long long)T * HD, B * H));

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            HD, T, T, &scale,
            ac.Q,    HD, (long long)T * HD,
            d_tmp_S, T,  (long long)T * T,
            &zero, d_dK, HD, (long long)T * HD, B * H));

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

    void shared_block_bwd(int u, int k, int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int active_ffn = (k == 0) ? FFN_LOOP1 : FFN_SHARED;
        int n_MFFN = M * active_ffn;
        int blk_id = N_BOT + u;
        int slot = N_BOT + k * N_UP + u;
        BlockPtrs &bp  = W.blk[blk_id];
        BlockPtrs &dbp = dW.blk[blk_id];
        BlockActs &ac  = acts[slot];

        CUDA_CHECK(cudaMemcpy(d_dy_buf, d_dz, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        if (k == 0) {
            linear_bwd_dw_ldw(cublas, d_dz, ac.ff_g, dbp.ff2_w, M, D, active_ffn, FFN_SHARED);
            linear_bwd_dx_ldw(cublas, d_dz, bp.ff2_w, d_tmp_MFFN, M, D, active_ffn, FFN_SHARED, 0.0f);
        } else {
            linear_bwd_dw(cublas, d_dz, ac.ff_g, dbp.ff2_w, M, D, active_ffn);
            linear_bwd_dx(cublas, d_dz, bp.ff2_w, d_tmp_MFFN, M, D, active_ffn, 0.0f);
        }
        gelu_bwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(d_tmp_MFFN, ac.ff_u, d_tmp_MFFN, n_MFFN);
        linear_bwd_dw(cublas, d_tmp_MFFN, ac.ff_h, dbp.ff1_w, M, active_ffn, D);
        linear_bwd_dx(cublas, d_tmp_MFFN, bp.ff1_w, d_tmp_MD1, M, active_ffn, D, 0.0f);
        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, ac.y, ac.ff_mean, ac.ff_rstd, dbp.ff_ln_w, dbp.ff_ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, ac.y, bp.ff_ln_w, ac.ff_mean, ac.ff_rstd, d_dy_buf, M, 1);

        CUDA_CHECK(cudaMemcpy(d_dz, d_dy_buf, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        linear_bwd_dw(cublas, d_dy_buf, ac.A_merged, dbp.o_w, M, D, D);
        linear_bwd_dx(cublas, d_dy_buf, bp.o_w, d_tmp_MD1, M, D, D, 0.0f);

        if (k == 0) {
            const float *p_eff = (u == 0) ? d_bh_pcoarse : d_bh_pfine;
            float *dp_eff = (u == 0) ? d_bh_dpcoarse : d_bh_dpfine;
            ema_smooth_bwd_kernel<<<B, D>>>(
                d_tmp_MD1, d_ema_Araw[u], d_ema_S[u], p_eff, d_seg,
                d_tmp_MD3, dp_eff, B, T, ema_gamma);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD3, d_tmp_A, B, T);
        } else {
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_A, B, T);
        }

        float one = 1.0f, zero = 0.0f;
        float scale = 1.0f / sqrtf((float)HD);

        if (k == 0 && u == 0) {
            CUDA_CHECK(cudaMemset(d_dK_unit_open, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_unit_open, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dK_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            hier_attn_bwd_kernel<<<B * H * T, 256>>>(
                ac.Q, d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed,
                ac.P, d_tmp_A, d_dlog_alpha,
                d_para_id, d_para_first, nullptr,
                d_dQ, d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                nullptr, B, T, 0, 0, scale);
            build_unit_kv_bwd_kernel<<<B * H, HD>>>(
                d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                d_para_id, d_n_para_open, d_n_para_closed,
                d_dK_word[0], d_dV_word[0], B, T);
        } else if (k == 0 && u == 1) {
            CUDA_CHECK(cudaMemset(d_dK_unit_open, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_unit_open, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dK_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            hier_attn_bwd_kernel<<<B * H * T, 256>>>(
                ac.Q, d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed,
                ac.P, d_tmp_A, d_dlog_beta,
                d_sent_id, d_sent_first, d_sent_parent_para,
                d_dQ, d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                d_dlog_alpha, B, T, 1, 1, scale);
            build_unit_kv_bwd_kernel<<<B * H, HD>>>(
                d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                d_sent_id, d_n_sent_open, d_n_sent_closed,
                d_dK_word[1], d_dV_word[1], B, T);
        } else {
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                HD, T, T, &one,
                d_tmp_A, HD, (long long)T * HD,
                ac.P,    T,  (long long)T * T,
                &one, d_dV_word[u], HD, (long long)T * HD, B * H));

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                T, T, HD, &one,
                d_V_word[u], HD, (long long)T * HD,
                d_tmp_A,     HD, (long long)T * HD,
                &zero, d_tmp_S, T, (long long)T * T, B * H));

            int use_bias = (k == 1) ? 1 : 0;
            word_softmax_bwd_kernel<<<B * H * T, 256>>>(
                ac.P, d_tmp_S, d_seg,
                use_bias ? d_sent_id : nullptr,
                d_tmp_S,
                use_bias ? d_dlog_beta : nullptr,
                B, T, use_bias);

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, T, T, &scale,
                d_K_word[u], HD, (long long)T * HD,
                d_tmp_S,     T,  (long long)T * T,
                &zero, d_dQ, HD, (long long)T * HD, B * H));

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                HD, T, T, &scale,
                ac.Q,    HD, (long long)T * HD,
                d_tmp_S, T,  (long long)T * T,
                &one, d_dK_word[u], HD, (long long)T * HD, B * H));
        }

        merge_heads_kernel<<<g_MD, 256>>>(d_dQ, d_tmp_MD1, B, T);
        linear_bwd_dw(cublas, d_tmp_MD1, ac.h, dbp.q_w, M, D, D);
        linear_bwd_dx(cublas, d_tmp_MD1, bp.q_w, d_tmp_MD2, M, D, D, 0.0f);

        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD2, ac.z_in, ac.ln_mean, ac.ln_rstd, dbp.ln_w, dbp.ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD2, ac.z_in, bp.ln_w, ac.ln_mean, ac.ln_rstd, d_dz, M, 1);
    }

    void backward_all(int B, int T, const std::vector<uint8_t> &h_cls, double lambda_ratio, double &out_ratio_loss) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int g_M = (M + 255) / 256;
        int g_MBH = (M * BH_DIM + 255) / 256;
        size_t sz_P = (size_t)B * H * T * T * sizeof(float);

        CUDA_CHECK(cudaMemset(d_grads, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dz, 0, (size_t)n_MD * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_bh_dpfine, 0, (size_t)M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_bh_dpcoarse, 0, (size_t)M * sizeof(float)));
        for (int u = 0; u < N_UP; ++u) {
            CUDA_CHECK(cudaMemset(d_dK_word[u], 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_word[u], 0, (size_t)n_MD * sizeof(float)));
        }
        CUDA_CHECK(cudaMemset(d_dlog_alpha, 0, sz_P));
        CUDA_CHECK(cudaMemset(d_dlog_beta, 0, sz_P));

        for (int k = N_LOOP - 1; k >= 0; --k) {
            float *d_log_k = d_logits + (size_t)k * M * V;
            linear_bwd_dw(cublas, d_log_k, d_exit_state[k], dW.emb_w, M, V, D);
            linear_bwd_dx(cublas, d_log_k, W.emb_w, d_tmp_MD1, M, V, D, 0.0f);

            if (k == 0 && use_coop) {
                bias_bwd_2d_kernel<<<4, 256>>>(d_ds1_raw, dW.stop_b2, M, 4);
                linear_bwd_dw(cublas, d_ds1_raw, d_s1_act, dW.stop_w2, M, 4, STOP_HID);
                linear_bwd_dx(cublas, d_ds1_raw, W.stop_w2, d_ds1_act, M, 4, STOP_HID, 0.0f);
                gelu_bwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_ds1_act, d_s1_h, d_ds1_h, M * STOP_HID);
                bias_bwd_2d_kernel<<<STOP_HID, 256>>>(d_ds1_h, dW.stop_b1, M, STOP_HID);
                linear_bwd_dw(cublas, d_ds1_h, d_s1_feat, dW.stop_w1, M, STOP_HID, STOP1_IN);
                linear_bwd_dx(cublas, d_ds1_h, W.stop_w1, d_ds1_feat, M, STOP_HID, STOP1_IN, 0.0f);
                add_stop_dh_kernel<<<g_MD, 256>>>(d_ds1_feat, d_tmp_MD1, M, STOP1_IN);
            }

            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_exit_z[k], d_exit_mean[k], d_exit_rstd[k], dW.out_w, dW.out_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_exit_z[k], W.out_w, d_exit_mean[k], d_exit_rstd[k], d_dz, M, 1);

            for (int u = N_UP - 1; u >= 0; --u) {
                shared_block_bwd(u, k, B, T);
            }
            step_emb_bwd_kernel<<<D, 256>>>(d_dz, dW.step_emb + k * D, M);
        }

        // Shared word KV backward into d_dz
        for (int u = 0; u < N_UP; ++u) {
            BlockPtrs &bp  = W.blk[N_BOT + u];
            BlockPtrs &dbp = dW.blk[N_BOT + u];

            merge_heads_kernel<<<g_MD, 256>>>(d_dK_word[u], d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, d_mem_h[u], dbp.k_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.k_w, d_tmp_MD2, M, D, D, 0.0f);

            merge_heads_kernel<<<g_MD, 256>>>(d_dV_word[u], d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, d_mem_h[u], dbp.v_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.v_w, d_tmp_MD2, M, D, D, 1.0f);

            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD2, d_z_bot, d_mem_ln_mean[u], d_mem_ln_rstd[u], dbp.ln_w, dbp.ln_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD2, d_z_bot, bp.ln_w, d_mem_ln_mean[u], d_mem_ln_rstd[u], d_dz, M, 1);
        }

        // Add H-Net Ratio Loss gradient to d_bh_dpfine, d_bh_dpcoarse
        int cnt_f = 0, cnt_c = 0;
        for (int m = 0; m < M; ++m) {
            if (h_cls[m] >= 1) cnt_f++;
            if (h_cls[m] == 2) cnt_c++;
        }
        double F1 = (double)cnt_f / (double)M;
        double F2 = (double)cnt_c / (double)M;
        double c1_d = lambda_ratio * (N_FINE / (N_FINE - 1.0)) * (N_FINE * F1 - 1.0) / (double)M;
        double c2_d = lambda_ratio * (N_COARSE / (N_COARSE - 1.0)) * (N_COARSE * F2 - 1.0) / (double)M;
        add_ratio_grad_kernel<<<g_M, 256>>>(d_bh_dpfine, d_bh_dpcoarse, (float)c1_d, (float)c2_d, M);

        // Compute ratio loss value (optional monitoring)
        std::vector<float> h_pf(M), h_pc(M);
        CUDA_CHECK(cudaMemcpy(h_pf.data(), d_bh_pfine, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pc.data(), d_bh_pcoarse, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
        double G1 = 0.0, G2 = 0.0;
        for (int m = 0; m < M; ++m) { G1 += h_pf[m]; G2 += h_pc[m]; }
        G1 /= (double)M; G2 /= (double)M;
        double r1 = (N_FINE / (N_FINE - 1.0)) * ((N_FINE - 1.0) * F1 * G1 + (1.0 - F1) * (1.0 - G1));
        double r2 = (N_COARSE / (N_COARSE - 1.0)) * ((N_COARSE - 1.0) * F2 * G2 + (1.0 - F2) * (1.0 - G2));
        out_ratio_loss = lambda_ratio * (r1 + r2);

        // H-Net Boundary head backward
        hnet_route_bwd_dz_kernel<<<g_M, 256>>>(d_bh_p1, d_bh_p2, d_bh_dpfine, d_bh_dpcoarse, d_bh_dz1, d_bh_dz2, M);
        hnet_route_bwd_ab_kernel<<<1, 256>>>(d_bh_dz1, d_bh_dz2, d_bh_dis1, d_bh_dis2, dW.bh.alpha, dW.bh.beta, M);
        hnet_route_bwd_lin_dw_kernel<<<D, 256>>>(d_bh_h, d_bh_dz1, d_bh_dz2, dW.bh.w1, dW.bh.w2, M);
        hnet_route_bwd_lin_dh_kernel<<<g_MD, 256>>>(d_bh_dz1, d_bh_dz2, W.bh.w1, W.bh.w2, d_tmp_MD2, M);

        // Channel 1 Q/K backward -> add into d_tmp_MD2 (dh)
        hnet_route_bwd_qk_kernel<<<M, BH_DIM>>>(d_bh_q1, d_bh_k1, d_seg, W.bh.alpha, 0, d_bh_dz1, d_bh_dq, d_bh_dkprev, B, T);
        hnet_route_gather_dk_kernel<<<g_MBH, 256>>>(d_bh_dkprev, d_seg, d_bh_dk, B, T);
        linear_bwd_dw(cublas, d_bh_dq, d_bh_h, dW.bh.wq1, M, BH_DIM, D);
        linear_bwd_dx(cublas, d_bh_dq, W.bh.wq1, d_tmp_MD2, M, BH_DIM, D, 1.0f);
        linear_bwd_dw(cublas, d_bh_dk, d_bh_h, dW.bh.wk1, M, BH_DIM, D);
        linear_bwd_dx(cublas, d_bh_dk, W.bh.wk1, d_tmp_MD2, M, BH_DIM, D, 1.0f);

        // Channel 2 Q/K backward -> add into d_tmp_MD2 (dh)
        hnet_route_bwd_qk_kernel<<<M, BH_DIM>>>(d_bh_q2, d_bh_k2, d_seg, W.bh.alpha, 1, d_bh_dz2, d_bh_dq, d_bh_dkprev, B, T);
        hnet_route_gather_dk_kernel<<<g_MBH, 256>>>(d_bh_dkprev, d_seg, d_bh_dk, B, T);
        linear_bwd_dw(cublas, d_bh_dq, d_bh_h, dW.bh.wq2, M, BH_DIM, D);
        linear_bwd_dx(cublas, d_bh_dq, W.bh.wq2, d_tmp_MD2, M, BH_DIM, D, 1.0f);
        linear_bwd_dw(cublas, d_bh_dk, d_bh_h, dW.bh.wk2, M, BH_DIM, D);
        linear_bwd_dx(cublas, d_bh_dk, W.bh.wk2, d_tmp_MD2, M, BH_DIM, D, 1.0f);

        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD2, d_z_bot, d_bh_ln_mean, d_bh_ln_rstd, dW.bh.ln_w, dW.bh.ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD2, d_z_bot, W.bh.ln_w, d_bh_ln_mean, d_bh_ln_rstd, d_dz, M, 1);

        // Bottom block + embedding backward
        for (int i = N_BOT - 1; i >= 0; --i) {
            bottom_block_bwd(i, i, B, T);
        }
        emb_bwd_kernel<<<g_MD, 256>>>(d_x, d_dz, dW.emb_w, M);
    }

    double compute_sub_grad_norm(const float *ptr, int n) {
        CUDA_CHECK(cudaMemset(d_nonfinite, 0, sizeof(int)));
        grad_norm_sq_kernel<<<256, 256>>>(ptr, d_norm_blocks, d_nonfinite, n);
        double h_blocks[256];
        CUDA_CHECK(cudaMemcpy(h_blocks, d_norm_blocks, 256 * sizeof(double), cudaMemcpyDeviceToHost));
        double s = 0.0;
        for (int i = 0; i < 256; ++i) s += h_blocks[i];
        return sqrt(s);
    }

    double adamw_update(int step_num, float lr = 0.0003f, float wd = 0.01f) {
        CUDA_CHECK(cudaMemset(d_nonfinite, 0, sizeof(int)));
        grad_norm_sq_masked_kernel<<<256, 256>>>(d_grads, d_norm_blocks, d_nonfinite, TOTAL_PARAMS, use_coop);
        double h_blocks[256];
        int h_bad = 0;
        CUDA_CHECK(cudaMemcpy(h_blocks, d_norm_blocks, 256 * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_bad, d_nonfinite, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_bad) { fprintf(stderr, "ERROR: Non-finite gradient at step %d!\n", step_num); exit(2); }
        double sum_sq = 0.0;
        for (int i = 0; i < 256; ++i) sum_sq += h_blocks[i];
        double total_norm = sqrt(sum_sq);
        if (!std::isfinite(total_norm)) { fprintf(stderr, "ERROR: Non-finite total_norm at step %d!\n", step_num); exit(2); }
        float clip_coef = (float)(1.0 / (total_norm + 1e-6));
        if (clip_coef > 1.0f) clip_coef = 1.0f;

        float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        float inv_bc1 = (float)(1.0 / (1.0 - pow((double)beta1, (double)step_num)));
        float inv_bc2 = (float)(1.0 / (1.0 - pow((double)beta2, (double)step_num)));
        int blocks = (TOTAL_PARAMS + 255) / 256;
        adamw_step_masked_kernel<<<blocks, 256>>>(
            d_params, d_grads, d_m, d_v,
            clip_coef, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, TOTAL_PARAMS, use_coop);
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
    size_t sz = (size_t)f.tellg();
    size_t n = sz / sizeof(T);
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


struct MonitorStats {
    double prob_fine = 0, prob_coarse = 0;
    double hard_fine = 0, hard_coarse = 0, hard_fine_only = 0;
    double consec_close_rate = 0;
    int max_span_fine = 0, max_span_coarse = 0;
    double p95_span_fine = 0, p95_span_coarse = 0;
    double avg_P = 0, avg_S = 0, avg_W = 0, row_red = 0;
};

static MonitorStats eval_monitor_slice(
    R7Engine &eng, const StreamData &sd, int64_t start_tok, int n_batches, int B, int T
) {
    MonitorStats st{};
    int M = B * T;
    std::vector<int> hx, hy, hseg, hpos;
    std::vector<uint8_t> h_cls;
    std::vector<float> h_pf(M), h_pc(M);
    BoundaryHost bh;
    std::vector<int> fine_spans, coarse_spans;
    int64_t total_n = 0, consec = 0;
    double sum_P = 0, sum_S = 0, sum_W = 0;

    for (int nb = 0; nb < n_batches; ++nb) {
        make_batch(sd, start_tok + (int64_t)nb * M, B, T, hx, hy, hseg, hpos);
        eng.upload_tokens(hx, hy, hseg, hpos, B, T);
        eng.forward_bottom_head_wordkv(B, T, h_cls, false);
        CUDA_CHECK(cudaMemcpy(h_pf.data(), eng.d_bh_pfine, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pc.data(), eng.d_bh_pcoarse, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));

        for (int m = 0; m < M; ++m) {
            st.prob_fine += h_pf[m];
            st.prob_coarse += h_pc[m];
            if (h_cls[m] >= 1) st.hard_fine += 1.0;
            if (h_cls[m] == 2) st.hard_coarse += 1.0;
            if (h_cls[m] == 1) st.hard_fine_only += 1.0;
        }
        compute_boundaries_from_z_host(h_cls, hseg, B, T, bh);
        for (int b = 0; b < B; ++b) {
            int base = b * T;
            int fl = 0, cl = 0;
            for (int t = 0; t < T; ++t) {
                int m = base + t;
                if (t > 0 && hseg[m] != hseg[m - 1]) {
                    if (fl > 0) fine_spans.push_back(fl);
                    if (cl > 0) coarse_spans.push_back(cl);
                    fl = 0; cl = 0;
                }
                if (t > 0 && hseg[m] == hseg[m - 1] && h_cls[m] >= 1 && h_cls[m - 1] >= 1) consec++;
                fl++; cl++;
                if (h_cls[m] == 2) { fine_spans.push_back(fl); coarse_spans.push_back(cl); fl = 0; cl = 0; }
                else if (h_cls[m] == 1) { fine_spans.push_back(fl); fl = 0; }
                sum_P += (double)(bh.para_id[m] - bh.para_first[m] + 1);
                sum_S += (double)(bh.sent_id[m] - bh.sent_first[m] + 1);
                sum_W += (double)(hpos[m] + 1);
            }
            if (fl > 0) fine_spans.push_back(fl);
            if (cl > 0) coarse_spans.push_back(cl);
        }
        total_n += M;
    }
    double dN = (double)total_n;
    st.prob_fine /= dN; st.prob_coarse /= dN;
    st.hard_fine /= dN; st.hard_coarse /= dN; st.hard_fine_only /= dN;
    st.consec_close_rate = (double)consec / dN;
    if (!fine_spans.empty()) {
        std::sort(fine_spans.begin(), fine_spans.end());
        st.max_span_fine = fine_spans.back();
        st.p95_span_fine = fine_spans[std::min(fine_spans.size() - 1, (size_t)(0.95 * fine_spans.size()))];
    }
    if (!coarse_spans.empty()) {
        std::sort(coarse_spans.begin(), coarse_spans.end());
        st.max_span_coarse = coarse_spans.back();
        st.p95_span_coarse = coarse_spans[std::min(coarse_spans.size() - 1, (size_t)(0.95 * coarse_spans.size()))];
    }
    st.avg_P = sum_P / dN; st.avg_S = sum_S / dN; st.avg_W = sum_W / dN;
    st.row_red = 1.0 - (sum_P + sum_S) / (2.0 * sum_W);
    return st;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --parity | --train | --extract | --eval-mj ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "--parity") {
        // --parity <arm> <init.bin> <pe.bin> <B> <T> <steps> <r3_ref> <u_w> <tau> <eta> <lam> <lambda_ratio> <x> <y> <seg> <pos> <out_dir>
        std::string arm = argv[2];
        int use_coop = parse_arm_use_coop(arm);
        std::string init_p = argv[3], pe_p = argv[4];
        int B = atoi(argv[5]), T = atoi(argv[6]), steps = atoi(argv[7]);
        double r3_ref = atof(argv[8]);
        float u_w = (float)atof(argv[9]), tau = (float)atof(argv[10]), eta = (float)atof(argv[11]);
        double lam = atof(argv[12]);
        double lambda_ratio = atof(argv[13]);
        std::string xp = argv[14], yp = argv[15], sp = argv[16], pp = argv[17], out_dir = argv[18];

        int M = B * T;
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);
        std::vector<int> all_x, all_y, all_seg, all_pos;
        read_bin(xp, all_x, (size_t)steps * M);
        read_bin(yp, all_y, (size_t)steps * M);
        read_bin(sp, all_seg, (size_t)steps * M);
        read_bin(pp, all_pos, (size_t)steps * M);

        R7Engine eng;
        eng.ema_gamma = arm_is_noema(arm) ? 0.0f : EMA_GAMMA;
        eng.alloc(B, T, use_coop);
        RandBoundaryGen rgen;
        rgen.init_from_env(arm_is_randema(arm));
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        int n_save = std::min(M, 64);
        std::vector<double> exit_losses_s1(4, 0.0), step_obj(steps, 0.0), step_rl(steps, 0.0), lam_hist(steps, 0.0);
        double ema_excess = 0.0;
        BoundaryHost bh;
        std::vector<uint8_t> h_cls;

        for (int s = 0; s < steps; ++s) {
            std::vector<int> hx(all_x.begin() + s * M, all_x.begin() + (s + 1) * M);
            std::vector<int> hy(all_y.begin() + s * M, all_y.begin() + (s + 1) * M);
            std::vector<int> hseg(all_seg.begin() + s * M, all_seg.begin() + (s + 1) * M);
            std::vector<int> hpos(all_pos.begin() + s * M, all_pos.begin() + (s + 1) * M);

            eng.upload_tokens(hx, hy, hseg, hpos, B, T);
            eng.forward_bottom_head_wordkv(B, T, h_cls, false);
            std::vector<uint8_t> h_cls_actual = h_cls;
            if (rgen.enabled) {
                std::vector<uint64_t> pkeys(M);
                for (int b = 0; b < B; ++b)
                    for (int t = 0; t < T; ++t)
                        pkeys[b * T + t] = ((uint64_t)s << 32) | ((uint64_t)b << 16) | (uint64_t)t;
                rgen.generate(hseg, pkeys, B, T, h_cls_actual);
            }
            compute_boundaries_from_z_host(h_cls_actual, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);

            if (s == 0) {
                std::vector<float> h_log((size_t)4 * n_save * V);
                for (int k = 0; k < 4; ++k) {
                    CUDA_CHECK(cudaMemcpy(
                        h_log.data() + (size_t)k * n_save * V,
                        eng.d_logits + (size_t)k * M * V,
                        (size_t)n_save * V * sizeof(float), cudaMemcpyDeviceToHost));
                }
                write_bin(out_dir + "/cuda_logits_s1.bin", h_log.data(), h_log.size());
                std::vector<float> h_s((size_t)M * 4);
                CUDA_CHECK(cudaMemcpy(h_s.data(), eng.d_s_pred, (size_t)M * 4 * sizeof(float), cudaMemcpyDeviceToHost));
                write_bin(out_dir + "/cuda_s_s1.bin", h_s.data(), h_s.size());
                std::vector<float> h_pf(M), h_pc(M);
                CUDA_CHECK(cudaMemcpy(h_pf.data(), eng.d_bh_pfine, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_pc.data(), eng.d_bh_pcoarse, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                write_bin(out_dir + "/cuda_pfine_s1.bin", h_pf.data(), M);
                write_bin(out_dir + "/cuda_pcoarse_s1.bin", h_pc.data(), M);
            }

            lam_hist[s] = lam;
            StepDiag dg = eng.compute_loss_r8(B, T, u_w, tau, eta, (float)lam, r3_ref, true);
            step_obj[s] = dg.obj;
            if (s == 0) for (int k = 0; k < 4; ++k) exit_losses_s1[k] = dg.exit_bits[k];

            double rl = 0.0;
            eng.backward_all(B, T, h_cls, lambda_ratio, rl);
            step_rl[s] = rl;

            if (s == 0) {
                std::vector<float> h_grads(TOTAL_PARAMS);
                CUDA_CHECK(cudaMemcpy(h_grads.data(), eng.d_grads, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                write_bin(out_dir + "/cuda_grads_s1.bin", h_grads.data(), TOTAL_PARAMS);
            }
            eng.adamw_update(s + 1);
            if (use_coop) {
                double excess = dg.soft_cost - 1.0;
                ema_excess = 0.95 * ema_excess + 0.05 * excess;
                lam = std::max(0.0, lam + 0.02 * ema_excess);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_after(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_after.data(), eng.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(out_dir + "/cuda_params_after.bin", h_after.data(), TOTAL_PARAMS);

        std::ofstream jf(out_dir + "/cuda_parity.json");
        jf << "{\n  \"exit_losses_s1\": [";
        for (int k = 0; k < 4; ++k) jf << (k ? ", " : "") << std::fixed << exit_losses_s1[k];
        jf << "],\n  \"step_obj\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << step_obj[s];
        jf << "],\n  \"step_ratio_loss\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << step_rl[s];
        jf << "],\n  \"lam_hist\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << lam_hist[s];
        jf << "]\n}\n";
        return 0;
    }

    if (cmd == "--train") {
        // --train <arm> <init.bin> <pe.bin> <train_prefix> <steps> <seed> <r3_ref> <out_w.bin> <out_log.json> [lambda_ratio=0.05]
        std::string arm = argv[2];
        int use_coop = parse_arm_use_coop(arm);
        std::string init_p = argv[3], pe_p = argv[4], train_p = argv[5];
        int steps = atoi(argv[6]);
        int seed = atoi(argv[7]);
        double r3_ref = atof(argv[8]);
        std::string out_w = argv[9], out_log = argv[10];
        double lambda_ratio = (argc > 11) ? atof(argv[11]) : 0.05;

        const int B = 8, T = 512, M = B * T;
        StreamData sd = load_stream(train_p);
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        R7Engine eng;
        eng.ema_gamma = arm_is_noema(arm) ? 0.0f : EMA_GAMMA;
        eng.alloc(B, T, use_coop);
        RandBoundaryGen rgen;
        rgen.init_from_env(arm_is_randema(arm));
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        int64_t mon_start = (int64_t)sd.tokens.size() - (int64_t)4 * M;
        std::vector<int> hx, hy, hseg, hpos;
        std::vector<uint8_t> h_cls;
        BoundaryHost bh;

        double lam = 0.0, ema_excess = 0.0;
        int collapse_streak = 0, max_collapse_streak = 0;
        auto t0 = std::chrono::steady_clock::now();
        StepDiag last_dg{};
        double last_rl = 0.0, last_gnorm = 0.0;
        std::vector<std::string> log_entries;

        for (int step = 1; step <= steps; ++step) {
            int64_t start = (int64_t)(step - 1) * M;
            make_batch(sd, start, B, T, hx, hy, hseg, hpos);
            eng.upload_tokens(hx, hy, hseg, hpos, B, T);
            eng.forward_bottom_head_wordkv(B, T, h_cls, false);
            std::vector<uint8_t> h_cls_actual = h_cls;
            if (rgen.enabled) {
                std::vector<uint64_t> pkeys(M);
                for (int b = 0; b < B; ++b)
                    for (int t = 0; t < T; ++t)
                        pkeys[b * T + t] = ((uint64_t)step << 32) | ((uint64_t)b << 16) | (uint64_t)t;
                rgen.generate(hseg, pkeys, B, T, h_cls_actual);
            }
            compute_boundaries_from_z_host(h_cls_actual, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);

            float u_w = 0.0f, tau = 0.25f, eta = 0.02f;
            if (use_coop) coop_schedule_host(step, u_w, tau, eta);

            StepDiag dg = eng.compute_loss_r8(B, T, u_w, tau, eta, (float)lam, r3_ref, true);
            double rl = 0.0;
            eng.backward_all(B, T, h_cls, lambda_ratio, rl);

            double gnorm_bh = 0.0, gnorm_stop = 0.0;
            if (step == 1 || step % 256 == 0 || step == steps) {
                gnorm_bh = eng.compute_sub_grad_norm(eng.d_grads + TOTAL_PARAMS_BASE, TOTAL_PARAMS_BH);
                if (use_coop) {
                    gnorm_stop = eng.compute_sub_grad_norm(eng.d_grads + TOTAL_PARAMS_BASE + TOTAL_PARAMS_BH, TOTAL_PARAMS_STOP);
                }
            }
            double gnorm = eng.adamw_update(step);

            if (use_coop) {
                double excess = dg.soft_cost - 1.0;
                ema_excess = 0.95 * ema_excess + 0.05 * excess;
                lam = std::max(0.0, lam + 0.02 * ema_excess);
            }

            last_dg = dg; last_rl = rl; last_gnorm = gnorm;

            if (step == 1 || step % 256 == 0 || step == steps) {
                CUDA_CHECK(cudaDeviceSynchronize());
                MonitorStats ms = eval_monitor_slice(eng, sd, mon_start, 4, B, T);
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tok_s = (double)step * M / std::max(dt, 1e-6);

                double max_hr = 0.0;
                for (int k = 0; k < 4; ++k) max_hr = std::max(max_hr, dg.hard_ratios[k]);
                if (use_coop && step >= 256) {
                    if (max_hr > 0.95) collapse_streak++;
                    else collapse_streak = 0;
                    max_collapse_streak = std::max(max_collapse_streak, collapse_streak);
                }

                printf("[%s] step=%4d/%d obj=%.4f rl=%.4f e=[%.4f,%.4f,%.4f,%.4f] "
                       "lam=%.4f cS=%.4f cH=%.4f d=[%.2f,%.2f,%.2f,%.2f] "
                       "hf=%.3f hc=%.3f red=%.2f%% gn=(%.2f,bh=%.3f,st=%.3f) dt=%.1fs tok/s=%.0f\n",
                       arm.c_str(), step, steps, dg.obj, rl,
                       dg.exit_bits[0], dg.exit_bits[1], dg.exit_bits[2], dg.exit_bits[3],
                       lam, dg.soft_cost, dg.hard_cost,
                       dg.hard_ratios[0], dg.hard_ratios[1], dg.hard_ratios[2], dg.hard_ratios[3],
                       ms.hard_fine, ms.hard_coarse, ms.row_red * 100.0,
                       gnorm, gnorm_bh, gnorm_stop, dt, tok_s);
                fflush(stdout);

                char buf[1400];
                snprintf(buf, sizeof(buf),
                    "{\"step\": %d, \"u\": %.5f, \"tau\": %.5f, \"eta\": %.5f, \"lam\": %.6f, "
                    "\"obj\": %.6f, \"ratio_loss\": %.6f, \"exit_bits\": [%.6f, %.6f, %.6f, %.6f], "
                    "\"soft_cost\": %.6f, \"hard_cost\": %.6f, \"soft_ell\": %.6f, \"hard_ell\": %.6f, "
                    "\"hard_ratios\": [%.6f, %.6f, %.6f, %.6f], "
                    "\"prob_fine\": %.6f, \"prob_coarse\": %.6f, \"hard_fine\": %.6f, \"hard_coarse\": %.6f, \"hard_fine_only\": %.6f, "
                    "\"avg_P_plus_S\": %.3f, \"row_red\": %.6f, \"max_span_fine\": %d, \"p95_span_fine\": %.1f, "
                    "\"grad_norm\": %.6f, \"grad_norm_bhead\": %.6f, \"grad_norm_stop\": %.6f, \"elapsed_s\": %.3f}",
                    step, u_w, tau, eta, lam,
                    dg.obj, rl, dg.exit_bits[0], dg.exit_bits[1], dg.exit_bits[2], dg.exit_bits[3],
                    dg.soft_cost, dg.hard_cost, dg.soft_ell, dg.hard_ell,
                    dg.hard_ratios[0], dg.hard_ratios[1], dg.hard_ratios[2], dg.hard_ratios[3],
                    ms.prob_fine, ms.prob_coarse, ms.hard_fine, ms.hard_coarse, ms.hard_fine_only,
                    ms.avg_P + ms.avg_S, ms.row_red, ms.max_span_fine, ms.p95_span_fine,
                    gnorm, gnorm_bh, gnorm_stop, dt);
                log_entries.push_back(buf);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double tok_s = (double)steps * M / std::max(total_s, 1e-6);

        std::vector<float> h_w(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_w.data(), eng.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        write_bin(out_w, h_w.data(), TOTAL_PARAMS);

        int prev_steps = (arm == "r8_warmup" || arm == "r8_randema_warmup") ? 0 : 4096;
        std::ofstream lf(out_log);
        lf << "{\n";
        lf << "  \"arm\": \"" << arm << "\",\n";
        lf << "  \"use_coop\": " << (use_coop ? "true" : "false") << ",\n";
        lf << "  \"seed\": " << seed << ",\n";
        lf << "  \"steps\": " << steps << ",\n";
        lf << "  \"total_steps_from_scratch\": " << (prev_steps + steps) << ",\n";
        lf << "  \"tokens\": " << (int64_t)steps * M << ",\n";
        lf << "  \"cumulative_tokens\": " << (int64_t)(prev_steps + steps) * M << ",\n";
        lf << "  \"lambda_ratio\": " << lambda_ratio << ",\n";
        lf << "  \"ema_gamma\": " << eng.ema_gamma << ",\n";
        lf << "  \"r3_ref_flops_train\": " << std::fixed << r3_ref << ",\n";
        lf << "  \"elapsed_s\": " << total_s << ",\n";
        lf << "  \"tok_per_s\": " << tok_s << ",\n";
        lf << "  \"final_lam\": " << lam << ",\n";
        lf << "  \"max_collapse_streak\": " << max_collapse_streak << ",\n";
        lf << "  \"final_obj\": " << last_dg.obj << ",\n";
        lf << "  \"final_ratio_loss\": " << last_rl << ",\n";
        lf << "  \"final_exit_bits\": [" << last_dg.exit_bits[0] << ", " << last_dg.exit_bits[1] << ", "
           << last_dg.exit_bits[2] << ", " << last_dg.exit_bits[3] << "],\n";
        lf << "  \"final_grad_norm\": " << last_gnorm << ",\n";
        lf << "  \"checkpoints\": [\n";
        for (size_t i = 0; i < log_entries.size(); ++i) {
            lf << "    " << log_entries[i] << (i + 1 < log_entries.size() ? "," : "") << "\n";
        }
        lf << "  ]\n}\n";
        return 0;
    }

    if (cmd == "--dump-cls") {
        // --dump-cls <arm> <w.bin> <pe.bin> <split_prefix> <out_cls.u8>
        std::string arm = argv[2], w_p = argv[3], pe_p = argv[4], split_p = argv[5], out_p = argv[6];
        int use_coop = parse_arm_use_coop(arm);
        StreamData sd = load_stream(split_p);
        size_t N_tok = sd.tokens.size();
        size_t n_docs = sd.offsets.size() - 1;
        std::vector<float> h_w, h_pe;
        read_bin(w_p, h_w, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);
        struct ChunkSpec { size_t doc_start, chunk_start; int len; };
        std::vector<ChunkSpec> chunks;
        chunks.reserve(n_docs * 2);
        for (size_t d = 0; d < n_docs; ++d) {
            size_t s0 = sd.offsets[d], s1 = sd.offsets[d + 1];
            for (size_t c = s0; c < s1; c += L_MAX) {
                chunks.push_back({s0, c, (int)std::min((size_t)L_MAX, s1 - c)});
            }
        }
        const int BATCH = 16;
        R7Engine eng;
        eng.alloc(BATCH, L_MAX, use_coop);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_w.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<uint8_t> out_cls(N_tok, 0), h_cls;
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
            eng.forward_bottom_head_wordkv(B_cur, L_MAX, h_cls, false);
            for (int r = 0; r < B_cur; ++r) {
                const auto &ck = chunks[ci + r];
                for (int t = 0; t < ck.len; ++t) {
                    out_cls[ck.chunk_start + t] = h_cls[r * L_MAX + t];
                }
            }
        }
        write_bin(out_p, out_cls.data(), out_cls.size());
        return 0;
    }

    if (cmd == "--extract" || cmd == "--eval-mj") {
        std::string arm = argv[2];
        int use_coop = parse_arm_use_coop(arm);
        std::string w_p = argv[3], pe_p = argv[4], split_p = argv[5];
        StreamData sd = load_stream(split_p);
        size_t N_tok = sd.tokens.size();
        size_t n_docs = sd.offsets.size() - 1;

        std::vector<float> h_w, h_pe;
        read_bin(w_p, h_w, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        struct ChunkSpec { size_t doc_id, doc_start, chunk_start; int chunk_idx, len; };
        std::vector<ChunkSpec> chunks;
        chunks.reserve(n_docs * 2);
        for (size_t d = 0; d < n_docs; ++d) {
            size_t s0 = sd.offsets[d], s1 = sd.offsets[d + 1];
            int ck_i = 0;
            for (size_t c = s0; c < s1; c += L_MAX, ++ck_i) {
                int clen = (int)std::min((size_t)L_MAX, s1 - c);
                chunks.push_back({d, s0, c, ck_i, clen});
            }
        }

        const int BATCH = 8;
        R7Engine eng;
        eng.ema_gamma = arm_is_noema(arm) ? 0.0f : EMA_GAMMA;
        eng.alloc(BATCH, L_MAX, use_coop);
        RandBoundaryGen rgen;
        rgen.init_from_env(arm_is_randema(arm));
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_w.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        if (cmd == "--extract") {
            std::string p_l4 = argv[6], p_h1 = argv[7], p_sc = argv[8], p_ent = argv[9], p_rows = argv[10], p_cls = argv[11], p_scoop = argv[12];
            std::vector<double> out_l4(N_tok * 4, 0.0);
            std::vector<float> out_h1(N_tok * D, 0.0f);
            std::vector<float> out_sc(N_tok * 7, 0.0f);
            std::vector<double> out_ent(N_tok, 0.0);
            std::vector<int32_t> out_rows(N_tok * 4, 0);
            std::vector<uint8_t> out_cls(N_tok, 0);
            std::vector<float> out_scoop(N_tok * 4, 0.0f);

            std::vector<double> b_l4((size_t)BATCH * L_MAX * 4), b_ent((size_t)BATCH * L_MAX);
            std::vector<float> b_h1((size_t)BATCH * L_MAX * D);
            std::vector<float> b_maxp((size_t)BATCH * L_MAX), b_marg((size_t)BATCH * L_MAX), b_del1((size_t)BATCH * L_MAX);
            std::vector<float> b_hpara((size_t)BATCH * L_MAX), b_hsent((size_t)BATCH * L_MAX);
            std::vector<float> b_scoop((size_t)BATCH * L_MAX * 4);
            std::vector<uint8_t> h_cls;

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
                eng.forward_bottom_head_wordkv(B_cur, L_MAX, h_cls, true);
                if (rgen.enabled) {
                    std::vector<uint64_t> pkeys(M, 0);
                    for (int r = 0; r < B_cur; ++r) {
                        const auto &ck = chunks[ci + r];
                        for (int t = 0; t < ck.len; ++t) {
                            pkeys[r * L_MAX + t] = ((uint64_t)ck.doc_id << 32) | (uint64_t)(ck.chunk_start - ck.doc_start + t);
                        }
                    }
                    std::vector<uint8_t> h_cls_actual;
                    rgen.generate(hseg, pkeys, B_cur, L_MAX, h_cls_actual);
                    h_cls.swap(h_cls_actual);
                }
                BoundaryHost bh;
                compute_boundaries_from_z_host(h_cls, hseg, B_cur, L_MAX, bh);
                eng.upload_boundaries(bh, B_cur, L_MAX);
                eng.forward_upper_from_wordkv(B_cur, L_MAX);

                eval_logits_stats_kernel<<<4 * M, 256>>>(
                    eng.d_logits, eng.d_y, eng.d_eval_losses4, eng.d_eval_ent1,
                    eng.d_eval_maxp1, eng.d_eval_margin1, M);
                l2_diff_kernel<<<M, 256>>>(eng.d_exit_state[0], eng.d_h0_state, eng.d_eval_delta1, M);

                CUDA_CHECK(cudaMemcpy(b_hpara.data(), eng.d_eval_hpara, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_hsent.data(), eng.d_eval_hsent, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_l4.data(), eng.d_eval_losses4, (size_t)M * 4 * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_ent.data(), eng.d_eval_ent1, (size_t)M * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_h1.data(), eng.d_exit_state[0], (size_t)M * D * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_maxp.data(), eng.d_eval_maxp1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_marg.data(), eng.d_eval_margin1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_del1.data(), eng.d_eval_delta1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_scoop.data(), eng.d_s_pred, (size_t)M * 4 * sizeof(float), cudaMemcpyDeviceToHost));

                for (int r = 0; r < B_cur; ++r) {
                    const auto &ck = chunks[ci + r];
                    for (int t = 0; t < ck.len; ++t) {
                        size_t g = ck.chunk_start + t;
                        int m = r * L_MAX + t;
                        for (int k = 0; k < 4; ++k) {
                            out_l4[g * 4 + k] = b_l4[m * 4 + k];
                            out_scoop[g * 4 + k] = b_scoop[m * 4 + k];
                        }
                        out_ent[g] = b_ent[m];
                        memcpy(&out_h1[g * D], &b_h1[m * D], (size_t)D * sizeof(float));
                        out_sc[g * 7 + 0] = (float)b_ent[m];
                        out_sc[g * 7 + 1] = b_maxp[m];
                        out_sc[g * 7 + 2] = b_marg[m];
                        out_sc[g * 7 + 3] = log1pf((float)t);
                        out_sc[g * 7 + 4] = b_del1[m];
                        out_sc[g * 7 + 5] = b_hpara[m];
                        out_sc[g * 7 + 6] = b_hsent[m];
                        out_rows[g * 4 + 0] = t + 1;
                        out_rows[g * 4 + 1] = bh.para_id[m] - bh.para_first[m] + 1;
                        out_rows[g * 4 + 2] = bh.sent_id[m] - bh.sent_first[m] + 1;
                        out_rows[g * 4 + 3] = bh.n_sent_open[m];
                        out_cls[g] = h_cls[m];
                    }
                }
            }
            write_bin(p_l4, out_l4.data(), out_l4.size());
            write_bin(p_h1, out_h1.data(), out_h1.size());
            write_bin(p_sc, out_sc.data(), out_sc.size());
            write_bin(p_ent, out_ent.data(), out_ent.size());
            write_bin(p_rows, out_rows.data(), out_rows.size());
            write_bin(p_cls, out_cls.data(), out_cls.size());
            write_bin(p_scoop, out_scoop.data(), out_scoop.size());
            return 0;
        } else {
            std::string p_dep = argv[6], p_m = argv[7], p_j = argv[8];
            std::vector<uint8_t> depths;
            read_bin(p_dep, depths, N_tok);
            std::vector<double> out_m(N_tok, 0.0), out_j(N_tok, 0.0);
            std::vector<double> b_l4((size_t)BATCH * L_MAX * 4);
            std::vector<uint8_t> h_cls;

            for (size_t ci = 0; ci < chunks.size(); ci += BATCH) {
                int B_cur = (int)std::min((size_t)BATCH, chunks.size() - ci);
                int M = B_cur * L_MAX;
                std::vector<int> hx(M, 0), hy(M, 1), hseg(M, 0), hpos(M, 0);
                std::vector<uint8_t> hdep(M, 2);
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
                            hdep[idx] = depths[g];
                        } else {
                            hx[idx] = 0; hy[idx] = 1; hseg[idx] = r + 100000 + t; hpos[idx] = 0; hdep[idx] = 1;
                        }
                    }
                }
                eng.upload_tokens(hx, hy, hseg, hpos, B_cur, L_MAX);
                eng.forward_bottom_head_wordkv(B_cur, L_MAX, h_cls, false);
                if (rgen.enabled) {
                    std::vector<uint64_t> pkeys(M, 0);
                    for (int r = 0; r < B_cur; ++r) {
                        const auto &ck = chunks[ci + r];
                        for (int t = 0; t < ck.len; ++t) {
                            pkeys[r * L_MAX + t] = ((uint64_t)ck.doc_id << 32) | (uint64_t)(ck.chunk_start - ck.doc_start + t);
                        }
                    }
                    std::vector<uint8_t> h_cls_actual;
                    rgen.generate(hseg, pkeys, B_cur, L_MAX, h_cls_actual);
                    h_cls.swap(h_cls_actual);
                }
                BoundaryHost bh;
                compute_boundaries_from_z_host(h_cls, hseg, B_cur, L_MAX, bh);
                eng.upload_boundaries(bh, B_cur, L_MAX);
                eng.forward_var_depth_mj(B_cur, L_MAX, hdep.data());

                eval_logits_stats_kernel<<<2 * M, 256>>>(
                    eng.d_logits, eng.d_y, eng.d_eval_losses4, eng.d_eval_ent1,
                    eng.d_eval_maxp1, eng.d_eval_margin1, M);
                CUDA_CHECK(cudaMemcpy(b_l4.data(), eng.d_eval_losses4, (size_t)M * 4 * sizeof(double), cudaMemcpyDeviceToHost));

                for (int r = 0; r < B_cur; ++r) {
                    const auto &ck = chunks[ci + r];
                    for (int t = 0; t < ck.len; ++t) {
                        size_t g = ck.chunk_start + t;
                        int m = r * L_MAX + t;
                        out_m[g] = b_l4[m * 4 + 0];
                        out_j[g] = b_l4[m * 4 + 1];
                    }
                }
            }
            write_bin(p_m, out_m.data(), out_m.size());
            write_bin(p_j, out_j.data(), out_j.size());
            return 0;
        }
    }

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    return 1;
}
