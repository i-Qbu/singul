// Consultation 077 (Astra 072 Step 1: R6a - Universal Causal Learned Discrete Boundaries)
// Zero language/character rules in training and inference.
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 train_r6a_077.cu -lcublas -o train_r6a_077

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

static constexpr int D = 256;
static constexpr int V = 4096;
static constexpr int L_MAX = 512;
static constexpr int H = 4;
static constexpr int HD = D / H;   // 64
static constexpr int FFN = 4 * D;  // 1024
static constexpr int N_BOT = 1;
static constexpr int N_UP = 2;
static constexpr int N_LOOP = 4;
static constexpr int N_BLK = N_BOT + N_UP;            // 3
static constexpr int N_SLOTS = N_BOT + N_LOOP * N_UP; // 9

static constexpr int BH_HID = 32;
static constexpr int BH_CLASSES = 3;
static constexpr int TOTAL_PARAMS_BASE = 3412480;
static constexpr int TOTAL_PARAMS_BH = D + D + BH_HID * D + BH_CLASSES * BH_HID + BH_CLASSES; // 8803
static constexpr int TOTAL_PARAMS = TOTAL_PARAMS_BASE + TOTAL_PARAMS_BH; // 3421283

static constexpr double RHO[3] = {45.0 / 48.0, 1.0 / 48.0, 2.0 / 48.0};
static constexpr double RHO_FINE = 3.0 / 48.0;
static constexpr double RHO_COARSE = 2.0 / 48.0;
static constexpr double INV_LN2 = 1.44269504088896340736;

__device__ __constant__ float D_EXIT_W[4] = {0.10f, 0.15f, 0.25f, 0.50f};
__device__ __constant__ float D_INV_LN2 = 1.4426950408889634f;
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

static inline uint64_t splitmix64_u64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double pos_rand_u01(int seed, int step, int b, int t) {
    uint64_t key = ((uint64_t)(uint32_t)seed * 0x9E3779B97F4A7C15ULL)
                 ^ ((uint64_t)(uint32_t)step * 0xBF58476D1CE4E5B9ULL)
                 ^ ((uint64_t)(uint32_t)(b * 1024 + t) * 0x94D049BB133111EBULL);
    uint64_t u = splitmix64_u64(key) >> 11;
    return (double)u * (1.0 / 9007199254740992.0);
}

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
    float *ln_w, *ln_b;
    float *w1; // (BH_HID, D)
    float *w2; // (BH_CLASSES, BH_HID)
    float *c;  // (BH_CLASSES)
};

struct ModelPtrs {
    float *emb_w;
    BlockPtrs blk[N_BLK]; // 0 bottom, 1..2 shared
    float *step_emb;      // (N_LOOP, D)
    float *out_w, *out_b;
    BoundaryHeadPtrs bh;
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
    p.bh.c    = take(BH_CLASSES);
    p.bh.ln_w = take(D);
    p.bh.ln_b = take(D);
    p.bh.w1   = take((size_t)BH_HID * D);
    p.bh.w2   = take((size_t)BH_CLASSES * BH_HID);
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

__global__ void add_bias3_kernel(float *__restrict__ a, const float *__restrict__ c, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * 3) a[idx] += c[idx % 3];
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

struct R6aEngine {
    cublasHandle_t cublas;
    int max_B, max_T, max_M;

    float *d_params, *d_grads, *d_m, *d_v;
    float *d_pe;
    ModelPtrs W, dW;

    int *d_x, *d_y, *d_seg, *d_pos;
    int *d_para_id, *d_sent_id, *d_para_first, *d_sent_first;
    int *d_sent_parent_para;
    int *d_n_para_closed, *d_n_sent_closed, *d_n_para_open, *d_n_sent_open;
    uint8_t *d_depths;

    BlockActs acts[N_SLOTS];

    float *d_z_bot;
    float *d_mem_ln_mean[N_UP], *d_mem_ln_rstd[N_UP], *d_mem_h[N_UP];
    float *d_K_word[N_UP], *d_V_word[N_UP];
    float *d_dK_word[N_UP], *d_dV_word[N_UP];

    // Boundary head activations
    float *d_bh_ln_mean, *d_bh_ln_rstd, *d_bh_h;
    float *d_bh_u, *d_bh_g, *d_bh_a;
    float *d_bh_da, *d_bh_du;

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
        CUDA_CHECK(cudaMalloc(&d_bh_u, (size_t)max_M * BH_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bh_g, (size_t)max_M * BH_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bh_a, (size_t)max_M * BH_CLASSES * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bh_da, (size_t)max_M * BH_CLASSES * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bh_du, (size_t)max_M * BH_HID * sizeof(float)));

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
    }

    void upload_tokens(
        const std::vector<int> &hx, const std::vector<int> &hy,
        const std::vector<int> &hseg, const std::vector<int> &hpos, int B, int T
    ) {
        int M = B * T;
        size_t sz = (size_t)M * sizeof(int);
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y, hy.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seg, hseg.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, hpos.data(), sz, cudaMemcpyHostToDevice));
    }

    void upload_boundaries(const BoundaryHost &bh, int B, int T) {
        int M = B * T;
        size_t sz = (size_t)M * sizeof(int);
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
        layernorm_fwd_kernel<<<M, 256>>>(ac.z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);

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
        add_kernel<<<g_MD, 256>>>(ac.z_in, d_tmp_MD1, ac.y, n_MD);

        layernorm_fwd_kernel<<<M, 256>>>(ac.y, bp.ff_ln_w, bp.ff_ln_b, ac.ff_h, ac.ff_mean, ac.ff_rstd, M);
        linear_fwd(cublas, ac.ff_h, bp.ff1_w, ac.ff_u, M, FFN, D);
        int n_MFFN = M * FFN;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(ac.ff_u, ac.ff_g, n_MFFN);
        linear_fwd(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, FFN);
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
        layernorm_fwd_kernel<<<M, 256>>>(ac.z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);

        linear_fwd(cublas, ac.h, bp.q_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.Q, B, T);

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;

        if (k == 0) {
            if (u == 0) {
                hier_attn_fwd_kernel<<<B * H * T, 256>>>(
                    ac.Q, d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed,
                    d_para_id, d_para_first, d_n_para_open, d_n_para_closed,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    d_log_alpha, ac.P, d_tmp_A, B, T, 0, 0, scale);
            } else {
                hier_attn_fwd_kernel<<<B * H * T, 256>>>(
                    ac.Q, d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed,
                    d_sent_id, d_sent_first, d_n_sent_open, d_n_sent_closed,
                    d_sent_parent_para, d_para_id, d_n_para_open, d_n_para_closed, d_log_alpha,
                    d_log_beta, ac.P, d_tmp_A, B, T, 1, 1, scale);
            }
        } else {
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                T, T, HD, &scale,
                d_K_word[u], HD, (long long)T * HD,
                ac.Q,        HD, (long long)T * HD,
                &zero, d_tmp_S, T, (long long)T * T, B * H));

            int use_beta = (k == 1) ? 1 : 0;
            word_softmax_fwd_kernel<<<B * H * T, 256>>>(
                d_tmp_S, d_seg, d_sent_id, d_n_sent_open, d_n_sent_closed,
                use_beta ? d_log_beta : nullptr, ac.P, B, T, use_beta);

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, T, T, &one,
                d_V_word[u], HD, (long long)T * HD,
                ac.P,        T,  (long long)T * T,
                &zero, d_tmp_A, HD, (long long)T * HD, B * H));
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

    // Stage 1: bottom layer + boundary head logits a_i + shared word KV (independent of boundaries!)
    void forward_bottom_head_wordkv(int B, int T, std::vector<float> &h_bh_a, bool compute_h0 = false) {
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

        // Boundary head: a_i = W2 GELU(W1 LN(b_i)) + c
        layernorm_fwd_kernel<<<M, 256>>>(d_z_bot, W.bh.ln_w, W.bh.ln_b, d_bh_h, d_bh_ln_mean, d_bh_ln_rstd, M);
        linear_fwd(cublas, d_bh_h, W.bh.w1, d_bh_u, M, BH_HID, D);
        int n_MBH = M * BH_HID;
        gelu_fwd_kernel<<<(n_MBH + 255) / 256, 256>>>(d_bh_u, d_bh_g, n_MBH);
        linear_fwd(cublas, d_bh_g, W.bh.w2, d_bh_a, M, BH_CLASSES, BH_HID);
        add_bias3_kernel<<<(M * 3 + 255) / 256, 256>>>(d_bh_a, W.bh.c, M);

        h_bh_a.resize((size_t)M * 3);
        CUDA_CHECK(cudaMemcpy(h_bh_a.data(), d_bh_a, (size_t)M * 3 * sizeof(float), cudaMemcpyDeviceToHost));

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

    // Stage 2: given uploaded boundaries, build unit KV summaries & run shared loops 0..3 -> logits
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

        CUDA_CHECK(cudaMemcpy(cur_z, d_z_bot, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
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

    void compute_loss_bits(int B, int T, double exit_losses_bits[4], std::vector<double> &h_pos_wloss, bool write_grad) {
        int M = B * T;
        CUDA_CHECK(cudaMemset(d_exit_loss_sum, 0, 4 * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_pos_wloss_bits, 0, (size_t)M * sizeof(double)));
        ce_softmax_r6a_kernel<<<4 * M, 256>>>(d_logits, d_y, d_exit_loss_sum, d_pos_wloss_bits, M, write_grad ? 1 : 0);
        if (exit_losses_bits) {
            double h_sum[4];
            CUDA_CHECK(cudaMemcpy(h_sum, d_exit_loss_sum, 4 * sizeof(double), cudaMemcpyDeviceToHost));
            for (int k = 0; k < 4; ++k) exit_losses_bits[k] = h_sum[k] / (double)M;
        }
        h_pos_wloss.resize(M);
        CUDA_CHECK(cudaMemcpy(h_pos_wloss.data(), d_pos_wloss_bits, (size_t)M * sizeof(double), cudaMemcpyDeviceToHost));
    }

    void bottom_block_bwd(int blk_id, int slot, int B, int T) {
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
        int n_MFFN = M * FFN;
        int blk_id = N_BOT + u;
        int slot = N_BOT + k * N_UP + u;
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

        float one = 1.0f, zero = 0.0f;
        float scale = 1.0f / sqrtf((float)HD);

        if (k == 0) {
            CUDA_CHECK(cudaMemset(d_dK_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            if (u == 1) {
                hier_attn_bwd_kernel<<<B * H * T, 256>>>(
                    ac.Q, d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed,
                    ac.P, d_tmp_A, d_dlog_beta,
                    d_sent_id, d_sent_first, d_sent_parent_para,
                    d_dQ, d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                    d_dlog_alpha,
                    B, T, 1, 1, scale);
                build_unit_kv_bwd_kernel<<<B * H, HD>>>(
                    d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                    d_sent_id, d_n_sent_open, d_n_sent_closed,
                    d_dK_word[1], d_dV_word[1], B, T);
            } else {
                hier_attn_bwd_kernel<<<B * H * T, 256>>>(
                    ac.Q, d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed,
                    ac.P, d_tmp_A, d_dlog_alpha,
                    d_para_id, d_para_first, nullptr,
                    d_dQ, d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                    nullptr,
                    B, T, 0, 0, scale);
                build_unit_kv_bwd_kernel<<<B * H, HD>>>(
                    d_dK_unit_open, d_dV_unit_open, d_dK_unit_closed, d_dV_unit_closed,
                    d_para_id, d_n_para_open, d_n_para_closed,
                    d_dK_word[0], d_dV_word[0], B, T);
            }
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

            int use_beta = (k == 1) ? 1 : 0;
            word_softmax_bwd_kernel<<<B * H * T, 256>>>(
                ac.P, d_tmp_S, d_seg, d_sent_id, d_tmp_S,
                use_beta ? d_dlog_beta : nullptr, B, T, use_beta);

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

    // Backward Stage A: upper shared loops + public word KV -> accumulates into d_dz (z_bot) and dW (shared+out+emb)
    // Leaves acts[0] (bottom) and d_z_bot / d_K_word / d_V_word intact!
    void backward_upper_and_wordkv(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        size_t sz_P = (size_t)B * H * T * T * sizeof(float);

        CUDA_CHECK(cudaMemset(d_grads, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dz, 0, (size_t)n_MD * sizeof(float)));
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

            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_exit_z[k], d_exit_mean[k], d_exit_rstd[k], dW.out_w, dW.out_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_exit_z[k], W.out_w, d_exit_mean[k], d_exit_rstd[k], d_dz, M, 1);

            for (int u = N_UP - 1; u >= 0; --u) {
                shared_block_bwd(u, k, B, T);
            }
            step_emb_bwd_kernel<<<D, 256>>>(d_dz, dW.step_emb + k * D, M);
        }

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
    }

    // Backward Stage B: boundary head backward (adds into d_dz) + bottom block backward + emb backward
    void backward_bhead_and_bottom(int B, int T, const std::vector<float> &h_bh_da) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;
        int n_MBH = M * BH_HID;

        CUDA_CHECK(cudaMemcpy(d_bh_da, h_bh_da.data(), (size_t)M * 3 * sizeof(float), cudaMemcpyHostToDevice));
        float h_dc[3] = {0.0f, 0.0f, 0.0f};
        double dc_acc[3] = {0.0, 0.0, 0.0};
        for (int m = 0; m < M; ++m) {
            dc_acc[0] += (double)h_bh_da[m * 3 + 0];
            dc_acc[1] += (double)h_bh_da[m * 3 + 1];
            dc_acc[2] += (double)h_bh_da[m * 3 + 2];
        }
        for (int c = 0; c < 3; ++c) h_dc[c] = (float)dc_acc[c];
        CUDA_CHECK(cudaMemcpy(dW.bh.c, h_dc, 3 * sizeof(float), cudaMemcpyHostToDevice));

        linear_bwd_dw(cublas, d_bh_da, d_bh_g, dW.bh.w2, M, BH_CLASSES, BH_HID);
        linear_bwd_dx(cublas, d_bh_da, W.bh.w2, d_bh_du, M, BH_CLASSES, BH_HID, 0.0f);
        gelu_bwd_kernel<<<(n_MBH + 255) / 256, 256>>>(d_bh_du, d_bh_u, d_bh_du, n_MBH);
        linear_bwd_dw(cublas, d_bh_du, d_bh_h, dW.bh.w1, M, BH_HID, D);
        linear_bwd_dx(cublas, d_bh_du, W.bh.w1, d_tmp_MD1, M, BH_HID, D, 0.0f);
        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_z_bot, d_bh_ln_mean, d_bh_ln_rstd, dW.bh.ln_w, dW.bh.ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_z_bot, W.bh.ln_w, d_bh_ln_mean, d_bh_ln_rstd, d_dz, M, 1);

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
        grad_norm_sq_kernel<<<256, 256>>>(d_grads, d_norm_blocks, d_nonfinite, TOTAL_PARAMS);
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
        adamw_step_kernel<<<blocks, 256>>>(
            d_params, d_grads, d_m, d_v,
            clip_coef, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, TOTAL_PARAMS);
        return total_norm;
    }
};

// ---------------- Host Helpers: Softmax, Reg, Counterfactual Grad, Monitoring ----------------
static void compute_s_and_p(
    const std::vector<float> &h_a, int M, double tau, double eps,
    std::vector<double> &h_s, std::vector<double> &h_p
) {
    h_s.resize((size_t)M * 3);
    h_p.resize((size_t)M * 3);
    for (int m = 0; m < M; ++m) {
        double a0 = (double)h_a[m * 3 + 0] / tau;
        double a1 = (double)h_a[m * 3 + 1] / tau;
        double a2 = (double)h_a[m * 3 + 2] / tau;
        double am = std::max(a0, std::max(a1, a2));
        double e0 = exp(a0 - am), e1 = exp(a1 - am), e2 = exp(a2 - am);
        double inv = 1.0 / (e0 + e1 + e2);
        double s0 = e0 * inv, s1 = e1 * inv, s2 = e2 * inv;
        h_s[m * 3 + 0] = s0; h_s[m * 3 + 1] = s1; h_s[m * 3 + 2] = s2;
        h_p[m * 3 + 0] = (1.0 - eps) * s0 + eps * RHO[0];
        h_p[m * 3 + 1] = (1.0 - eps) * s1 + eps * RHO[1];
        h_p[m * 3 + 2] = (1.0 - eps) * s2 + eps * RHO[2];
    }
}

static uint8_t argmax3_tie_small(float a0, float a1, float a2) {
    uint8_t best = 0;
    float bv = a0;
    if (a1 > bv) { best = 1; bv = a1; }
    if (a2 > bv) { best = 2; }
    return best;
}

static void compute_reg_and_dp(
    const std::vector<double> &h_p, const std::vector<int> &hseg,
    int B, int T, double w_rate, double w_len,
    std::vector<double> &h_dp, double &out_rate_loss, double &out_len_loss
) {
    int M = B * T;
    std::vector<double> g1(M), g2(M);
    double sum_g1 = 0.0, sum_g2 = 0.0;
    for (int m = 0; m < M; ++m) {
        double v1 = std::min(1.0 - 1e-7, std::max(1e-7, h_p[m * 3 + 1] + h_p[m * 3 + 2]));
        double v2 = std::min(1.0 - 1e-7, std::max(1e-7, h_p[m * 3 + 2]));
        g1[m] = v1; g2[m] = v2;
        sum_g1 += v1; sum_g2 += v2;
    }
    double m1 = sum_g1 / (double)M;
    double m2 = sum_g2 / (double)M;
    double kl1 = RHO_FINE * log(RHO_FINE / m1) + (1.0 - RHO_FINE) * log((1.0 - RHO_FINE) / (1.0 - m1));
    double kl2 = RHO_COARSE * log(RHO_COARSE / m2) + (1.0 - RHO_COARSE) * log((1.0 - RHO_COARSE) / (1.0 - m2));
    out_rate_loss = w_rate * (kl1 + kl2);

    double dg1_rate = (w_rate / (double)M) * (-RHO_FINE / m1 + (1.0 - RHO_FINE) / (1.0 - m1));
    double dg2_rate = (w_rate / (double)M) * (-RHO_COARSE / m2 + (1.0 - RHO_COARSE) / (1.0 - m2));

    for (int m = 0; m < M; ++m) {
        double p1_raw = h_p[m * 3 + 1] + h_p[m * 3 + 2];
        double p2_raw = h_p[m * 3 + 2];
        double d1 = (p1_raw > 1e-7 && p1_raw < 1.0 - 1e-7) ? dg1_rate : 0.0;
        double d2 = (p2_raw > 1e-7 && p2_raw < 1.0 - 1e-7) ? dg2_rate : 0.0;
        h_dp[m * 3 + 1] += d1;
        h_dp[m * 3 + 2] += d1 + d2;
    }

    auto add_span_pen = [&](const std::vector<double> &g, int win, bool is_coarse) -> double {
        if (T < win || w_len <= 0.0) return 0.0;
        int n_valid = 0;
        std::vector<double> win_prob((size_t)B * T, 0.0);
        std::vector<uint8_t> win_ok((size_t)B * T, 0);
        double prob_sum = 0.0;
        std::vector<double> csum(T + 1, 0.0);
        for (int b = 0; b < B; ++b) {
            int base = b * T;
            csum[0] = 0.0;
            int run = 0;
            for (int t = 0; t < T; ++t) {
                csum[t + 1] = csum[t] + log1p(-g[base + t]);
                if (t > 0 && hseg[base + t] == hseg[base + t - 1]) run += 1;
                else run = 1;
                if (t >= win - 1 && run >= win) {
                    double pw = exp(csum[t + 1] - csum[t + 1 - win]);
                    win_prob[base + t] = pw;
                    win_ok[base + t] = 1;
                    prob_sum += pw;
                    n_valid += 1;
                }
            }
        }
        if (n_valid == 0) return 0.0;
        double coeff = -w_len / (double)n_valid;
        std::vector<double> diff(T + 1, 0.0);
        for (int b = 0; b < B; ++b) {
            int base = b * T;
            std::fill(diff.begin(), diff.end(), 0.0);
            for (int t = win - 1; t < T; ++t) {
                if (win_ok[base + t]) {
                    double pw = win_prob[base + t];
                    diff[t - win + 1] += pw;
                    diff[t + 1] -= pw;
                }
            }
            double acc = 0.0;
            for (int t = 0; t < T; ++t) {
                acc += diff[t];
                if (acc != 0.0) {
                    int m = base + t;
                    double raw_g = is_coarse ? h_p[m * 3 + 2] : (h_p[m * 3 + 1] + h_p[m * 3 + 2]);
                    if (raw_g > 1e-7 && raw_g < 1.0 - 1e-7) {
                        double dg = coeff * acc / (1.0 - g[m]);
                        if (is_coarse) {
                            h_dp[m * 3 + 2] += dg;
                        } else {
                            h_dp[m * 3 + 1] += dg;
                            h_dp[m * 3 + 2] += dg;
                        }
                    }
                }
            }
        }
        return w_len * (prob_sum / (double)n_valid);
    };

    double l1 = add_span_pen(g1, 64, false);
    double l2 = add_span_pen(g2, 128, true);
    out_len_loss = l1 + l2;
}

static void dp_to_da(
    const std::vector<double> &h_s, const std::vector<double> &h_dp,
    int M, double tau, double eps, std::vector<float> &h_da
) {
    h_da.resize((size_t)M * 3);
    double scale = (1.0 - eps) / tau;
    for (int m = 0; m < M; ++m) {
        double s0 = h_s[m * 3 + 0], s1 = h_s[m * 3 + 1], s2 = h_s[m * 3 + 2];
        double d0 = h_dp[m * 3 + 0], d1 = h_dp[m * 3 + 1], d2 = h_dp[m * 3 + 2];
        double dot = s0 * d0 + s1 * d1 + s2 * d2;
        h_da[m * 3 + 0] = (float)(scale * s0 * (d0 - dot));
        h_da[m * 3 + 1] = (float)(scale * s1 * (d1 - dot));
        h_da[m * 3 + 2] = (float)(scale * s2 * (d2 - dot));
    }
}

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
    double prob_fine, prob_coarse, prob_fine_only;
    double samp_fine, samp_coarse, samp_fine_only;
    double argmax_fine, argmax_coarse, argmax_fine_only;
    double consec_close_rate;
    int max_span_fine, max_span_coarse;
    double p95_span_fine, p95_span_coarse;
    double avg_P, avg_S, avg_W, row_red;
};

static MonitorStats eval_monitor_slice(
    R6aEngine &eng, const StreamData &sd, int64_t mon_start, int n_batches, int B, int T,
    double tau, double eps, int seed
) {
    int M = B * T;
    std::vector<int> hx, hy, hseg, hpos;
    std::vector<float> h_a;
    std::vector<double> h_s, h_p;
    std::vector<uint8_t> z_arg(M), z_samp(M);
    BoundaryHost bh;

    double sum_pf = 0, sum_pc = 0, sum_pfo = 0;
    double sum_sf = 0, sum_sc = 0, sum_sfo = 0;
    double sum_af = 0, sum_ac = 0, sum_afo = 0;
    double sum_consec = 0;
    double sum_P = 0, sum_S = 0, sum_W = 0;
    int64_t tot_pos = 0;
    std::vector<int> fine_spans, coarse_spans;

    for (int bi = 0; bi < n_batches; ++bi) {
        make_batch(sd, mon_start + (int64_t)bi * M, B, T, hx, hy, hseg, hpos);
        eng.upload_tokens(hx, hy, hseg, hpos, B, T);
        eng.forward_bottom_head_wordkv(B, T, h_a, false);
        compute_s_and_p(h_a, M, tau, eps, h_s, h_p);
        for (int b = 0; b < B; ++b) {
            int f_len = 0, c_len = 0;
            for (int t = 0; t < T; ++t) {
                int m = b * T + t;
                if (t > 0 && hseg[m] != hseg[m - 1]) {
                    if (f_len > 0) fine_spans.push_back(f_len);
                    if (c_len > 0) coarse_spans.push_back(c_len);
                    f_len = 0; c_len = 0;
                }
                double p1 = h_p[m * 3 + 1], p2 = h_p[m * 3 + 2];
                sum_pf += (p1 + p2);
                sum_pc += p2;
                sum_pfo += p1;

                double u = pos_rand_u01(seed + 77777, bi, b, t);
                uint8_t zs = (u < h_p[m * 3 + 0]) ? 0 : ((u < h_p[m * 3 + 0] + p1) ? 1 : 2);
                z_samp[m] = zs;
                if (zs >= 1) sum_sf += 1.0;
                if (zs == 2) sum_sc += 1.0;
                if (zs == 1) sum_sfo += 1.0;

                uint8_t za = argmax3_tie_small(h_a[m * 3 + 0], h_a[m * 3 + 1], h_a[m * 3 + 2]);
                z_arg[m] = za;
                if (za >= 1) sum_af += 1.0;
                if (za == 2) sum_ac += 1.0;
                if (za == 1) sum_afo += 1.0;
                if (t > 0 && hseg[m] == hseg[m - 1] && za >= 1 && z_arg[m - 1] >= 1) sum_consec += 1.0;

                f_len += 1; c_len += 1;
                if (za == 2) {
                    fine_spans.push_back(f_len); coarse_spans.push_back(c_len);
                    f_len = 0; c_len = 0;
                } else if (za == 1) {
                    fine_spans.push_back(f_len);
                    f_len = 0;
                }
                tot_pos += 1;
            }
            if (f_len > 0) fine_spans.push_back(f_len);
            if (c_len > 0) coarse_spans.push_back(c_len);
        }
        compute_boundaries_from_z_host(z_arg, hseg, B, T, bh);
        for (int m = 0; m < M; ++m) {
            sum_P += (double)(bh.para_id[m] - bh.para_first[m] + 1);
            sum_S += (double)(bh.sent_id[m] - bh.sent_first[m] + 1);
            sum_W += (double)(hpos[m] + 1);
        }
    }

    auto pct95 = [](std::vector<int> &v) -> std::pair<int, double> {
        if (v.empty()) return {0, 0.0};
        std::sort(v.begin(), v.end());
        size_t idx = (size_t)floor(0.95 * (double)(v.size() - 1));
        return {v.back(), (double)v[idx]};
    };
    auto [mf, p95f] = pct95(fine_spans);
    auto [mc, p95c] = pct95(coarse_spans);

    MonitorStats st{};
    double dN = (double)tot_pos;
    st.prob_fine = sum_pf / dN; st.prob_coarse = sum_pc / dN; st.prob_fine_only = sum_pfo / dN;
    st.samp_fine = sum_sf / dN; st.samp_coarse = sum_sc / dN; st.samp_fine_only = sum_sfo / dN;
    st.argmax_fine = sum_af / dN; st.argmax_coarse = sum_ac / dN; st.argmax_fine_only = sum_afo / dN;
    st.consec_close_rate = sum_consec / dN;
    st.max_span_fine = mf; st.max_span_coarse = mc;
    st.p95_span_fine = p95f; st.p95_span_coarse = p95c;
    st.avg_P = sum_P / dN; st.avg_S = sum_S / dN; st.avg_W = sum_W / dN;
    st.row_red = 1.0 - (sum_P + sum_S) / (2.0 * sum_W);
    return st;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --parity-r6a | --train-r6a | --extract-r6a | --eval-mj-r6a ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "--parity-r6a") {
        // --parity-r6a <init.bin> <pe.bin> <B> <T> <steps> <tau> <eps> <w_rate> <w_len>
        //              <x.i32> <y.i32> <seg.i32> <pos.i32> <z.u8> <chosen_i.i32> <chosen_q.f64> <out_dir>
        std::string init_p = argv[2], pe_p = argv[3];
        int B = atoi(argv[4]), T = atoi(argv[5]), steps = atoi(argv[6]);
        double tau = atof(argv[7]), eps = atof(argv[8]), w_rate = atof(argv[9]), w_len = atof(argv[10]);
        std::string xp = argv[11], yp = argv[12], sp = argv[13], pp = argv[14];
        std::string zp = argv[15], cip = argv[16], cqp = argv[17], out_dir = argv[18];

        int M = B * T;
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);
        std::vector<int> all_x, all_y, all_seg, all_pos, all_ci;
        std::vector<uint8_t> all_z;
        std::vector<double> all_cq;
        read_bin(xp, all_x, (size_t)steps * M);
        read_bin(yp, all_y, (size_t)steps * M);
        read_bin(sp, all_seg, (size_t)steps * M);
        read_bin(pp, all_pos, (size_t)steps * M);
        read_bin(zp, all_z, (size_t)steps * M);
        read_bin(cip, all_ci, (size_t)steps * B);
        read_bin(cqp, all_cq, (size_t)steps * B);

        R6aEngine eng;
        eng.alloc(B, T);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        int n_save = std::min(M, 64);
        std::vector<double> exit_losses_s1(4, 0.0), step_ce_bits(steps, 0.0);
        BoundaryHost bh;
        std::vector<float> h_a, h_da;
        std::vector<double> h_s, h_p, h_dp(M * 3), lpos0, lpos1, lpos2;

        for (int s = 0; s < steps; ++s) {
            std::vector<int> hx(all_x.begin() + s * M, all_x.begin() + (s + 1) * M);
            std::vector<int> hy(all_y.begin() + s * M, all_y.begin() + (s + 1) * M);
            std::vector<int> hseg(all_seg.begin() + s * M, all_seg.begin() + (s + 1) * M);
            std::vector<int> hpos(all_pos.begin() + s * M, all_pos.begin() + (s + 1) * M);
            std::vector<uint8_t> hz(all_z.begin() + s * M, all_z.begin() + (s + 1) * M);

            eng.upload_tokens(hx, hy, hseg, hpos, B, T);
            eng.forward_bottom_head_wordkv(B, T, h_a, false);
            compute_s_and_p(h_a, M, tau, eps, h_s, h_p);

            compute_boundaries_from_z_host(hz, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);

            if (s == 0) {
                std::vector<float> h_log((size_t)4 * n_save * V);
                for (int k = 0; k < 4; ++k) {
                    CUDA_CHECK(cudaMemcpy(
                        h_log.data() + (size_t)k * n_save * V,
                        eng.d_logits + (size_t)k * M * V,
                        (size_t)n_save * V * sizeof(float),
                        cudaMemcpyDeviceToHost));
                }
                write_bin(out_dir + "/cuda_logits_s1.bin", h_log.data(), h_log.size());
            }

            double el[4];
            eng.compute_loss_bits(B, T, el, lpos0, true);
            double ce_b = 0.0;
            for (int k = 0; k < 4; ++k) ce_b += H_EXIT_W[k] * el[k];
            step_ce_bits[s] = ce_b;
            if (s == 0) for (int k = 0; k < 4; ++k) exit_losses_s1[k] = el[k];

            // Stage A backward (upper + word KV)
            eng.backward_upper_and_wordkv(B, T);

            // Counterfactual 2 alternate choices (shared d_z_bot & word KV, no grad)
            std::vector<uint8_t> z_alt1 = hz, z_alt2 = hz;
            for (int b = 0; b < B; ++b) {
                int ci = all_ci[s * B + b];
                if (ci >= 0) {
                    uint8_t c0 = hz[b * T + ci];
                    z_alt1[b * T + ci] = (uint8_t)((c0 + 1) % 3);
                    z_alt2[b * T + ci] = (uint8_t)((c0 + 2) % 3);
                }
            }
            compute_boundaries_from_z_host(z_alt1, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);
            eng.compute_loss_bits(B, T, nullptr, lpos1, false);

            compute_boundaries_from_z_host(z_alt2, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);
            eng.compute_loss_bits(B, T, nullptr, lpos2, false);

            std::fill(h_dp.begin(), h_dp.end(), 0.0);
            for (int b = 0; b < B; ++b) {
                int ci = all_ci[s * B + b];
                if (ci < 0) continue;
                double q_i = all_cq[s * B + b];
                int base = b * T;
                int sg0 = hseg[base + ci];
                int t_end = ci + 1;
                while (t_end < T && hseg[base + t_end] == sg0) ++t_end;
                if (t_end <= ci + 1) continue;
                int c0 = (int)hz[base + ci];
                int c1 = (c0 + 1) % 3, c2 = (c0 + 2) % 3;
                double L_val[3] = {0.0, 0.0, 0.0};
                for (int t = ci + 1; t < t_end; ++t) {
                    L_val[c0] += lpos0[base + t];
                    L_val[c1] += lpos1[base + t];
                    L_val[c2] += lpos2[base + t];
                }
                int m = base + ci;
                double L_bar = h_p[m * 3 + 0] * L_val[0] + h_p[m * 3 + 1] * L_val[1] + h_p[m * 3 + 2] * L_val[2];
                for (int c = 0; c < 3; ++c) {
                    h_dp[m * 3 + c] += (L_val[c] - L_bar) / ((double)M * q_i);
                }
            }
            double rl = 0.0, ll = 0.0;
            compute_reg_and_dp(h_p, hseg, B, T, w_rate, w_len, h_dp, rl, ll);
            dp_to_da(h_s, h_dp, M, tau, eps, h_da);
            eng.backward_bhead_and_bottom(B, T, h_da);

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
        jf << "{\n  \"exit_losses_s1\": [";
        for (int k = 0; k < 4; ++k) jf << (k ? ", " : "") << std::fixed << exit_losses_s1[k];
        jf << "],\n  \"step_ce_bits\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << step_ce_bits[s];
        jf << "]\n}\n";
        return 0;
    }

    if (cmd == "--train-r6a") {
        // --train-r6a <init.bin> <pe.bin> <train_prefix> <steps> <seed> <out_w.bin> <out_log.json>
        //             [w_rate=0.01] [w_len=0.01] [eps_floor=0.01] [long_focus=0] [ckpt_dir=""]
        std::string init_p = argv[2], pe_p = argv[3], train_p = argv[4];
        int steps = atoi(argv[5]);
        int seed = atoi(argv[6]);
        std::string out_w = argv[7], out_log = argv[8];
        double w_rate = (argc > 9) ? atof(argv[9]) : 0.01;
        double w_len  = (argc > 10) ? atof(argv[10]) : 0.01;
        double eps_floor = (argc > 11) ? atof(argv[11]) : 0.01;
        int long_focus = (argc > 12) ? atoi(argv[12]) : 0;
        std::string ckpt_dir = (argc > 13) ? argv[13] : "";

        const int B = 8, T = 512, M = B * T;
        StreamData sd = load_stream(train_p);
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        R6aEngine eng;
        eng.alloc(B, T);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        int anneal_steps = std::max(1, (int)llround(0.75 * (double)steps));
        // Fixed monitor slice inside train_main (last 4 batches = 16,384 tokens)
        int64_t mon_start = (int64_t)sd.tokens.size() - (int64_t)4 * M;

        std::vector<int> hx, hy, hseg, hpos;
        std::vector<float> h_a, h_da;
        std::vector<double> h_s, h_p, h_dp(M * 3), lpos0, lpos1, lpos2;
        std::vector<uint8_t> hz(M), z_alt1(M), z_alt2(M);
        std::vector<int> chosen_i(B);
        std::vector<double> chosen_q(B);
        BoundaryHost bh;

        auto t0 = std::chrono::steady_clock::now();
        double t_main_fb_256 = 0.0, t_cf_256 = 0.0, t_other_256 = 0.0;
        double last_el[4] = {0, 0, 0, 0};
        double last_ce = 0.0, last_gnorm = 0.0;
        std::vector<std::string> mon_entries;

        int bad_streak = 0;
        bool collapsed = false;
        int collapse_step = -1;
        std::string collapse_reason = "";

        for (int step = 1; step <= steps; ++step) {
            double r_ann = std::min(1.0, (double)(step - 1) / (double)anneal_steps);
            double tau = 1.0 - 0.5 * r_ann;
            double eps = 0.10 - (0.10 - eps_floor) * r_ann;

            auto ts0 = std::chrono::steady_clock::now();
            int64_t start = (int64_t)(step - 1) * M;
            make_batch(sd, start, B, T, hx, hy, hseg, hpos);
            eng.upload_tokens(hx, hy, hseg, hpos, B, T);
            eng.forward_bottom_head_wordkv(B, T, h_a, false);
            compute_s_and_p(h_a, M, tau, eps, h_s, h_p);

            // Sample discrete boundaries z_i ~ Cat(p_i) with position-deterministic RNG
            for (int b = 0; b < B; ++b) {
                for (int t = 0; t < T; ++t) {
                    int m = b * T + t;
                    double u = pos_rand_u01(seed, step, b, t);
                    double p0 = h_p[m * 3 + 0], p1 = h_p[m * 3 + 1];
                    hz[m] = (u < p0) ? 0 : ((u < p0 + p1) ? 1 : 2);
                }
            }

            compute_boundaries_from_z_host(hz, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);
            double el[4];
            eng.compute_loss_bits(B, T, el, lpos0, true);
            double ce_b = 0.0;
            for (int k = 0; k < 4; ++k) ce_b += H_EXIT_W[k] * el[k];
            eng.backward_upper_and_wordkv(B, T);
            if (step <= 256) CUDA_CHECK(cudaDeviceSynchronize());
            auto ts1 = std::chrono::steady_clock::now();

            // Select 1 candidate position per row (uniform, or 50% uniform + 50% long open span if long_focus)
            z_alt1 = hz; z_alt2 = hz;
            for (int b = 0; b < B; ++b) {
                int base = b * T;
                std::vector<int> cands;
                cands.reserve(T);
                std::vector<int> long_cands;
                int open_len = 0;
                for (int t = 0; t < T - 1; ++t) {
                    if (t > 0 && hseg[base + t] != hseg[base + t - 1]) open_len = 0;
                    open_len += 1;
                    if (hseg[base + t + 1] == hseg[base + t]) {
                        cands.push_back(t);
                        if (open_len >= 32) long_cands.push_back(t);
                    }
                    if (hz[base + t] >= 1) open_len = 0;
                }
                if (cands.empty()) {
                    chosen_i[b] = -1; chosen_q[b] = 1.0;
                    continue;
                }
                double u_sel = pos_rand_u01(seed + 55555, step, b, 0);
                if (!long_focus || long_cands.empty()) {
                    int idx_c = std::min((int)cands.size() - 1, (int)(u_sel * (double)cands.size()));
                    chosen_i[b] = cands[idx_c];
                    chosen_q[b] = 1.0 / (double)cands.size();
                } else {
                    // Mixture: 0.5 uniform over cands + 0.5 uniform over long_cands
                    double u_mix = pos_rand_u01(seed + 66666, step, b, 1);
                    int ci;
                    if (u_mix < 0.5) {
                        int idx_c = std::min((int)cands.size() - 1, (int)(u_sel * (double)cands.size()));
                        ci = cands[idx_c];
                    } else {
                        int idx_l = std::min((int)long_cands.size() - 1, (int)(u_sel * (double)long_cands.size()));
                        ci = long_cands[idx_l];
                    }
                    bool in_long = std::binary_search(long_cands.begin(), long_cands.end(), ci);
                    chosen_i[b] = ci;
                    chosen_q[b] = 0.5 / (double)cands.size() + (in_long ? (0.5 / (double)long_cands.size()) : 0.0);
                }
                uint8_t c0 = hz[base + chosen_i[b]];
                z_alt1[base + chosen_i[b]] = (uint8_t)((c0 + 1) % 3);
                z_alt2[base + chosen_i[b]] = (uint8_t)((c0 + 2) % 3);
            }

            compute_boundaries_from_z_host(z_alt1, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);
            eng.compute_loss_bits(B, T, nullptr, lpos1, false);

            compute_boundaries_from_z_host(z_alt2, hseg, B, T, bh);
            eng.upload_boundaries(bh, B, T);
            eng.forward_upper_from_wordkv(B, T);
            eng.compute_loss_bits(B, T, nullptr, lpos2, false);
            if (step <= 256) CUDA_CHECK(cudaDeviceSynchronize());
            auto ts2 = std::chrono::steady_clock::now();

            std::fill(h_dp.begin(), h_dp.end(), 0.0);
            for (int b = 0; b < B; ++b) {
                int ci = chosen_i[b];
                if (ci < 0) continue;
                double q_i = chosen_q[b];
                int base = b * T;
                int sg0 = hseg[base + ci];
                int t_end = ci + 1;
                while (t_end < T && hseg[base + t_end] == sg0) ++t_end;
                if (t_end <= ci + 1) continue;
                int c0 = (int)hz[base + ci];
                int c1 = (c0 + 1) % 3, c2 = (c0 + 2) % 3;
                double L_val[3] = {0.0, 0.0, 0.0};
                for (int t = ci + 1; t < t_end; ++t) {
                    L_val[c0] += lpos0[base + t];
                    L_val[c1] += lpos1[base + t];
                    L_val[c2] += lpos2[base + t];
                }
                int m = base + ci;
                double L_bar = h_p[m * 3 + 0] * L_val[0] + h_p[m * 3 + 1] * L_val[1] + h_p[m * 3 + 2] * L_val[2];
                for (int c = 0; c < 3; ++c) {
                    h_dp[m * 3 + c] += (L_val[c] - L_bar) / ((double)M * q_i);
                }
            }
            double rl = 0.0, ll = 0.0;
            compute_reg_and_dp(h_p, hseg, B, T, w_rate, w_len, h_dp, rl, ll);
            dp_to_da(h_s, h_dp, M, tau, eps, h_da);
            eng.backward_bhead_and_bottom(B, T, h_da);

            double gnorm_bh = 0.0, gnorm_kv = 0.0;
            if (step == 1 || step % 256 == 0 || step == steps) {
                gnorm_bh = eng.compute_sub_grad_norm(eng.d_grads + TOTAL_PARAMS_BASE, TOTAL_PARAMS_BH);
                gnorm_kv = eng.compute_sub_grad_norm(eng.dW.blk[1].k_w, D * D);
            }
            double gnorm = eng.adamw_update(step);
            if (step <= 256) CUDA_CHECK(cudaDeviceSynchronize());
            auto ts3 = std::chrono::steady_clock::now();

            if (step <= 256) {
                t_main_fb_256 += std::chrono::duration<double>(ts1 - ts0).count();
                t_cf_256      += std::chrono::duration<double>(ts2 - ts1).count();
                t_other_256   += std::chrono::duration<double>(ts3 - ts2).count();
            }

            for (int k = 0; k < 4; ++k) last_el[k] = el[k];
            last_ce = ce_b; last_gnorm = gnorm;

            if (step == 1 || step % 256 == 0 || step == steps) {
                CUDA_CHECK(cudaDeviceSynchronize());
                MonitorStats ms = eval_monitor_slice(eng, sd, mon_start, 4, B, T, tau, eps, seed);
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tok_s = (double)step * M / std::max(dt, 1e-6);

                if (step >= 512) {
                    bool fine_ok = (ms.argmax_fine >= 1.0 / 32.0 && ms.argmax_fine <= 1.0 / 8.0);
                    bool coarse_ok = (ms.argmax_coarse >= 1.0 / 48.0 && ms.argmax_coarse <= 1.0 / 12.0);
                    bool fonly_ok = (ms.argmax_fine_only >= 0.005);
                    if (!fine_ok || !coarse_ok || !fonly_ok) {
                        bad_streak += 1;
                        if (bad_streak >= 2 && !collapsed) {
                            collapsed = true;
                            collapse_step = step;
                            char rbuf[256];
                            snprintf(rbuf, sizeof(rbuf), "argmax_f=%.4f argmax_c=%.4f f_only=%.4f (prob_f=%.4f prob_c=%.4f)",
                                     ms.argmax_fine, ms.argmax_coarse, ms.argmax_fine_only, ms.prob_fine, ms.prob_coarse);
                            collapse_reason = rbuf;
                        }
                    } else {
                        bad_streak = 0;
                        if (!ckpt_dir.empty()) {
                            std::vector<float> hw(TOTAL_PARAMS);
                            CUDA_CHECK(cudaMemcpy(hw.data(), eng.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                            write_bin(ckpt_dir + "/healthy_latest.bin", hw.data(), TOTAL_PARAMS);
                        }
                    }
                }

                printf("[TRAIN-r6a] step=%4d/%d ce=%.4fb reg=%.4f tau=%.3f eps=%.3f "
                       "p(f,c)=(%.4f,%.4f) arg(f,c,fo)=(%.4f,%.4f,%.4f) P+S=%.2f red=%.2f%% maxF=%d p95F=%.0f "
                       "gn=(%.2f,bh=%.3f,kv=%.3f) dt=%.1fs tok/s=%.0f\n",
                       step, steps, ce_b, rl + ll, tau, eps,
                       ms.prob_fine, ms.prob_coarse, ms.argmax_fine, ms.argmax_coarse, ms.argmax_fine_only,
                       ms.avg_P + ms.avg_S, ms.row_red * 100.0, ms.max_span_fine, ms.p95_span_fine,
                       gnorm, gnorm_bh, gnorm_kv, dt, tok_s);
                fflush(stdout);

                char buf[1024];
                snprintf(buf, sizeof(buf),
                    "{\"step\": %d, \"ce_bits\": %.6f, \"exit_bits\": [%.6f, %.6f, %.6f, %.6f], "
                    "\"reg_rate\": %.6f, \"reg_len\": %.6f, \"tau\": %.4f, \"eps\": %.4f, "
                    "\"prob_fine\": %.6f, \"prob_coarse\": %.6f, \"prob_fine_only\": %.6f, "
                    "\"samp_fine\": %.6f, \"samp_coarse\": %.6f, \"samp_fine_only\": %.6f, "
                    "\"argmax_fine\": %.6f, \"argmax_coarse\": %.6f, \"argmax_fine_only\": %.6f, "
                    "\"consec_close_rate\": %.6f, \"max_span_fine\": %d, \"max_span_coarse\": %d, "
                    "\"p95_span_fine\": %.1f, \"p95_span_coarse\": %.1f, "
                    "\"avg_P\": %.3f, \"avg_S\": %.3f, \"avg_P_plus_S\": %.3f, \"row_red\": %.6f, "
                    "\"grad_norm\": %.6f, \"grad_norm_bhead\": %.6f, \"grad_norm_kv\": %.6f, \"elapsed_s\": %.3f}",
                    step, ce_b, el[0], el[1], el[2], el[3], rl, ll, tau, eps,
                    ms.prob_fine, ms.prob_coarse, ms.prob_fine_only,
                    ms.samp_fine, ms.samp_coarse, ms.samp_fine_only,
                    ms.argmax_fine, ms.argmax_coarse, ms.argmax_fine_only,
                    ms.consec_close_rate, ms.max_span_fine, ms.max_span_coarse,
                    ms.p95_span_fine, ms.p95_span_coarse,
                    ms.avg_P, ms.avg_S, ms.avg_P + ms.avg_S, ms.row_red,
                    gnorm, gnorm_bh, gnorm_kv, dt);
                mon_entries.push_back(buf);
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
        lf << "  \"mode\": \"r6a\",\n";
        lf << "  \"seed\": " << seed << ",\n";
        lf << "  \"steps\": " << steps << ",\n";
        lf << "  \"tokens\": " << (int64_t)steps * M << ",\n";
        lf << "  \"w_rate\": " << w_rate << ",\n";
        lf << "  \"w_len\": " << w_len << ",\n";
        lf << "  \"eps_floor\": " << eps_floor << ",\n";
        lf << "  \"long_focus\": " << long_focus << ",\n";
        lf << "  \"elapsed_s\": " << total_s << ",\n";
        lf << "  \"tok_per_s\": " << tok_s << ",\n";
        lf << "  \"first_256_timing_s\": {\"main_fwd_bwd\": " << t_main_fb_256
           << ", \"cf_2alt_replay\": " << t_cf_256
           << ", \"bhead_bottom_adamw\": " << t_other_256
           << ", \"total\": " << (t_main_fb_256 + t_cf_256 + t_other_256) << "},\n";
        lf << "  \"collapsed_2x_rule\": " << (collapsed ? "true" : "false") << ",\n";
        lf << "  \"collapse_step\": " << collapse_step << ",\n";
        lf << "  \"collapse_reason\": \"" << collapse_reason << "\",\n";
        lf << "  \"final_ce_bits\": " << last_ce << ",\n";
        lf << "  \"final_exit_bits\": [" << last_el[0] << ", " << last_el[1] << ", " << last_el[2] << ", " << last_el[3] << "],\n";
        lf << "  \"final_grad_norm\": " << last_gnorm << ",\n";
        lf << "  \"monitor_256\": [\n";
        for (size_t i = 0; i < mon_entries.size(); ++i) {
            lf << "    " << mon_entries[i] << (i + 1 < mon_entries.size() ? "," : "") << "\n";
        }
        lf << "  ]\n}\n";
        return 0;
    }

    if (cmd == "--extract-r6a" || cmd == "--eval-mj-r6a") {
        // --extract-r6a <w.bin> <pe.bin> <split_prefix> <out_l4.f64> <out_h1.f32> <out_sc.f32> <out_ent.f64> <out_rows.i32> <out_close.u8>
        // --eval-mj-r6a <w.bin> <pe.bin> <split_prefix> <depths.u8> <out_m.f64> <out_j.f64>
        std::string w_p = argv[2], pe_p = argv[3], split_p = argv[4];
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
        R6aEngine eng;
        eng.alloc(BATCH, L_MAX);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_w.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        if (cmd == "--extract-r6a") {
            std::string p_l4 = argv[5], p_h1 = argv[6], p_sc = argv[7], p_ent = argv[8], p_rows = argv[9], p_cls = argv[10];
            std::vector<double> out_l4(N_tok * 4, 0.0);
            std::vector<float> out_h1(N_tok * D, 0.0f);
            std::vector<float> out_sc(N_tok * 7, 0.0f);
            std::vector<double> out_ent(N_tok, 0.0);
            std::vector<int32_t> out_rows(N_tok * 4, 0);
            std::vector<uint8_t> out_cls(N_tok, 0);

            std::vector<double> b_l4((size_t)BATCH * L_MAX * 4);
            std::vector<double> b_ent((size_t)BATCH * L_MAX);
            std::vector<float> b_h1((size_t)BATCH * L_MAX * D);
            std::vector<float> b_maxp((size_t)BATCH * L_MAX);
            std::vector<float> b_marg((size_t)BATCH * L_MAX);
            std::vector<float> b_del1((size_t)BATCH * L_MAX);
            std::vector<float> b_hpara((size_t)BATCH * L_MAX, 0.0f);
            std::vector<float> b_hsent((size_t)BATCH * L_MAX, 0.0f);
            std::vector<float> h_a;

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
                eng.forward_bottom_head_wordkv(B_cur, L_MAX, h_a, true);

                std::vector<uint8_t> hz(M, 0);
                for (int m = 0; m < M; ++m) {
                    hz[m] = argmax3_tie_small(h_a[m * 3 + 0], h_a[m * 3 + 1], h_a[m * 3 + 2]);
                }
                BoundaryHost bh;
                compute_boundaries_from_z_host(hz, hseg, B_cur, L_MAX, bh);
                eng.upload_boundaries(bh, B_cur, L_MAX);
                eng.forward_upper_from_wordkv(B_cur, L_MAX);

                eval_logits_stats_kernel<<<4 * M, 256>>>(
                    eng.d_logits, eng.d_y, eng.d_eval_losses4, eng.d_eval_ent1,
                    eng.d_eval_maxp1, eng.d_eval_margin1, M);
                l2_diff_kernel<<<M, 256>>>(eng.d_exit_state[0], eng.d_h0_state, eng.d_eval_delta1, M);

                int gM = (M + 255) / 256;
                hier_attn_entropy_kernel<<<gM, 256>>>(
                    eng.acts[N_BOT + 0].P, eng.d_log_alpha, eng.d_para_first, eng.d_para_id,
                    eng.d_eval_hpara, B_cur, L_MAX);
                hier_attn_entropy_kernel<<<gM, 256>>>(
                    eng.acts[N_BOT + 1].P, eng.d_log_beta, eng.d_sent_first, eng.d_sent_id,
                    eng.d_eval_hsent, B_cur, L_MAX);

                CUDA_CHECK(cudaMemcpy(b_hpara.data(), eng.d_eval_hpara, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_hsent.data(), eng.d_eval_hsent, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_l4.data(), eng.d_eval_losses4, (size_t)M * 4 * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_ent.data(), eng.d_eval_ent1, (size_t)M * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_h1.data(), eng.d_exit_state[0], (size_t)M * D * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_maxp.data(), eng.d_eval_maxp1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_marg.data(), eng.d_eval_margin1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_del1.data(), eng.d_eval_delta1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));

                for (int r = 0; r < B_cur; ++r) {
                    const auto &ck = chunks[ci + r];
                    for (int t = 0; t < ck.len; ++t) {
                        size_t g = ck.chunk_start + t;
                        int m = r * L_MAX + t;
                        for (int k = 0; k < 4; ++k) out_l4[g * 4 + k] = b_l4[m * 4 + k];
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
                        out_cls[g] = hz[m];
                    }
                }
            }
            write_bin(p_l4, out_l4.data(), out_l4.size());
            write_bin(p_h1, out_h1.data(), out_h1.size());
            write_bin(p_sc, out_sc.data(), out_sc.size());
            write_bin(p_ent, out_ent.data(), out_ent.size());
            write_bin(p_rows, out_rows.data(), out_rows.size());
            write_bin(p_cls, out_cls.data(), out_cls.size());
            return 0;
        } else {
            std::string p_dep = argv[5], p_m = argv[6], p_j = argv[7];
            std::vector<uint8_t> depths;
            read_bin(p_dep, depths, N_tok);
            std::vector<double> out_m(N_tok, 0.0), out_j(N_tok, 0.0);
            std::vector<double> b_l4((size_t)BATCH * L_MAX * 4);
            std::vector<float> h_a;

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
                eng.forward_bottom_head_wordkv(B_cur, L_MAX, h_a, false);
                std::vector<uint8_t> hz(M, 0);
                for (int m = 0; m < M; ++m) hz[m] = argmax3_tie_small(h_a[m * 3 + 0], h_a[m * 3 + 1], h_a[m * 3 + 2]);
                BoundaryHost bh;
                compute_boundaries_from_z_host(hz, hseg, B_cur, L_MAX, bh);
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
