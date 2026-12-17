// Consultation 080 (Astra 072 Q3 Step 2):
// Direct Showdown on Tesla P40 (GPU 1): Plan B (2-Stage Stop) vs Plan C (Asymmetric FFN)
// Arms:
//   - planb_2stage (use_planb=1, use_coop_1stage=0, use_asym_ffn=0)
//   - planc_asym   (use_planb=0, use_coop_1stage=1, use_asym_ffn=1)
//   - planc_base   (use_planb=0, use_coop_1stage=0, use_asym_ffn=1)
//
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 train_planbc_p40.cu -lcublas -o train_planbc_p40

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
static constexpr int HD = D / H;        // 64
static constexpr int FFN = 4 * D;       // 1024
static constexpr int FFN_HALF = FFN / 2;// 512
static constexpr int N_BOT = 1;
static constexpr int N_UP = 2;
static constexpr int N_LOOP = 4;
static constexpr int N_BLK = N_BOT + N_UP;            // 3
static constexpr int N_SLOTS = N_BOT + N_LOOP * N_UP; // 9

static constexpr int BASE_PARAMS = 3412480;
static constexpr int STOP1_IN = D + 2;  // 258
static constexpr int STOP2_IN = D + 3;  // 259
static constexpr int STOP_HID = 64;

static constexpr int S1C_PARAMS = STOP_HID * STOP1_IN + STOP_HID + 4 * STOP_HID + 4; // 16836
static constexpr int PB1_PARAMS = STOP_HID * STOP1_IN + STOP_HID + 1 * STOP_HID + 1; // 16641
static constexpr int PB2_PARAMS = STOP_HID * STOP2_IN + STOP_HID + 3 * STOP_HID + 3; // 16835
static constexpr int PLANB_PARAMS = PB1_PARAMS + PB2_PARAMS;                         // 33476
static constexpr int TOTAL_PARAMS = BASE_PARAMS + S1C_PARAMS + PLANB_PARAMS;         // 3462792

static constexpr double INV_LN2_D = 1.44269504088896340736;
static constexpr float INV_LN2_F = 1.44269504088896340736f;

__device__ __constant__ float D_EXIT_W[4] = {0.10f, 0.15f, 0.25f, 0.50f};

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

#include "r6b_base.cuh"

// Strided GEMM helpers for Asymmetric FFN (Plan C: W has leading dim ldw=1024, active cols K=512)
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

struct ArmConfig {
    std::string name;
    int use_planb = 0;
    int use_coop_1stage = 0;
    int use_asym_ffn = 0;
};

static ArmConfig parse_arm(const std::string &s) {
    if (s == "planb_2stage") return {s, 1, 0, 0};
    if (s == "planc_asym")   return {s, 0, 1, 1};
    if (s == "planc_base")   return {s, 0, 0, 1};
    fprintf(stderr, "Unknown arm: %s (expected planb_2stage|planc_asym|planc_base)\n", s.c_str());
    exit(1);
}

// ---------------- Parameter Layout ----------------
struct BlockPtrs {
    float *ln_w, *ln_b;
    float *q_w, *k_w, *v_w, *o_w;
    float *ff_ln_w, *ff_ln_b;
    float *ff1_w, *ff2_w;
};

struct ModelPtrs {
    float *emb_w;
    BlockPtrs blk[N_BLK];
    float *step_emb;
    float *out_w, *out_b;
    // 1-stage stopper (Plan C coop)
    float *s1c_w1, *s1c_b1, *s1c_w2, *s1c_b2;
    // 2-stage stopper (Plan B)
    float *pb1_w1, *pb1_b1, *pb1_w2, *pb1_b2;
    float *pb2_w1, *pb2_b1, *pb2_w2, *pb2_b2;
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

    p.s1c_w1 = take((size_t)STOP_HID * STOP1_IN);
    p.s1c_b1 = take(STOP_HID);
    p.s1c_w2 = take((size_t)4 * STOP_HID);
    p.s1c_b2 = take(4);

    p.pb1_w1 = take((size_t)STOP_HID * STOP1_IN);
    p.pb1_b1 = take(STOP_HID);
    p.pb1_w2 = take((size_t)1 * STOP_HID);
    p.pb1_b2 = take(1);

    p.pb2_w1 = take((size_t)STOP_HID * STOP2_IN);
    p.pb2_b1 = take(STOP_HID);
    p.pb2_w2 = take((size_t)3 * STOP_HID);
    p.pb2_b2 = take(3);

    if (off != TOTAL_PARAMS) {
        fprintf(stderr, "Param layout mismatch: %zu != %d\n", off, TOTAL_PARAMS);
        exit(1);
    }
    return p;
}

// ---------------- Word Softmax Fwd & Bwd (bias_mode: 0=none, 1=log_beta-log_ns) ----------------
__global__ void word_softmax_fwd_kernel(
    const float *__restrict__ S,
    const int *__restrict__ seg,
    const int *__restrict__ sent_id,
    const int *__restrict__ n_sent_open,
    const int *__restrict__ n_sent_closed,
    const float *__restrict__ log_beta,
    float *__restrict__ P,
    int B, int T, int bias_mode
) {
    int row = blockIdx.x;
    if (row >= B * H * T) return;
    int t = row % T;
    int bh = row / T;
    int b = bh / H;
    int tid = threadIdx.x;
    int my_seg = seg[b * T + t];
    int s_hi = (bias_mode == 1) ? sent_id[b * T + t] : 0;

    const float *s_row = S + (size_t)row * T;
    const float *b_row = (bias_mode == 1) ? (log_beta + (size_t)row * T) : nullptr;
    float *p_row = P + (size_t)row * T;

    __shared__ float vals_s[L_MAX];
    __shared__ float smem[8];

    float lmax = -1e30f;
    for (int j = tid; j < T; j += blockDim.x) {
        if (j <= t && seg[b * T + j] == my_seg) {
            float v = s_row[j];
            if (bias_mode == 1) {
                int s = sent_id[b * T + j];
                int n_s = (s == s_hi) ? n_sent_open[b * T + t] : n_sent_closed[b * T + s];
                v += b_row[s] - logf((float)n_s);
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
    float *__restrict__ dlog_beta,
    int B, int T, int bias_mode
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

    float *db_row = (bias_mode == 1 && dlog_beta) ? (dlog_beta + (size_t)row * T) : nullptr;
    for (int j = tid; j < T; j += blockDim.x) {
        float ds = p_row[j] * (dp_row[j] - dot);
        ds_row[j] = ds;
        if (db_row && j <= t && seg[b * T + j] == my_seg) {
            atomicAdd(&db_row[sent_id[b * T + j]], ds);
        }
    }
}

// ---------------- Loop-2 Word Attention Stats & Parent Mass Shift (Plan B Stage 2 input) ----------------
__global__ void word_attn_stats_kernel(
    const float *__restrict__ P_word,   // (B*H*T, T) from k=1, u=1
    const float *__restrict__ log_beta, // (B*H*T, T) from k=0, u=1
    const int *__restrict__ seg,
    const int *__restrict__ sent_id,
    const int *__restrict__ sent_first,
    float *__restrict__ out_dm_parent,  // (B*T,)
    float *__restrict__ out_ent_word2,  // (B*T,)
    float *__restrict__ out_max_word2,  // (B*T,)
    int B, int T
) {
    int m = blockIdx.x;
    if (m >= B * T) return;
    int b = m / T;
    int t = m % T;
    int tid = threadIdx.x; // 256
    int my_seg = seg[m];
    int s_lo = sent_first[m];
    int s_hi = sent_id[m];

    __shared__ double ms[L_MAX];
    __shared__ double smem[8];
    __shared__ int sid_s[L_MAX];

    for (int j = tid; j <= t; j += blockDim.x) {
        sid_s[j] = (seg[b * T + j] == my_seg) ? sent_id[b * T + j] : -1;
    }
    __syncthreads();

    double dm_sum_h = 0.0;
    double ent_sum_h = 0.0;
    double max_sum_h = 0.0;

    for (int h = 0; h < H; ++h) {
        size_t row_off = ((size_t)(b * H + h) * T + t) * T;
        const float *p_row = P_word + row_off;
        const float *lb_row = log_beta + row_off;

        for (int s = s_lo + tid; s <= s_hi; s += blockDim.x) ms[s] = 0.0;
        __syncthreads();

        double lent = 0.0;
        double lmax = 0.0;
        for (int j = tid; j <= t; j += blockDim.x) {
            int sid = sid_s[j];
            if (sid >= 0) {
                double p = (double)p_row[j];
                if (p > 0.0) lent -= p * log(p);
                if (p > lmax) lmax = p;
                // Accumulate into parent sentence mass
                atomicAdd(&ms[sid], p);
            }
        }
        __syncthreads();

        // Reduce ent
        int lane = tid & 31, wid = tid >> 5;
        double we = warp_reduce_sum_d(lent);
        if (lane == 0) smem[wid] = we;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < 8) ? smem[lane] : 0.0;
            v = warp_reduce_sum_d(v);
            if (lane == 0) smem[0] = v;
        }
        __syncthreads();
        ent_sum_h += smem[0] * INV_LN2_D;

        // Reduce max
        double wm = lmax;
        for (int offset = 16; offset > 0; offset >>= 1) {
            double o = __shfl_down_sync(0xffffffff, wm, offset);
            if (o > wm) wm = o;
        }
        if (lane == 0) smem[wid] = wm;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < 8) ? smem[lane] : 0.0;
            for (int offset = 4; offset > 0; offset >>= 1) {
                double o = __shfl_down_sync(0xffffffff, v, offset);
                if (o > v) v = o;
            }
            if (lane == 0) smem[0] = v;
        }
        __syncthreads();
        max_sum_h += smem[0];

        // Reduce dm_parent = sum_{s=s_lo..s_hi} |ms[s] - exp(log_beta[s])|
        double ldm = 0.0;
        for (int s = s_lo + tid; s <= s_hi; s += blockDim.x) {
            double beta_s = exp((double)lb_row[s]);
            ldm += fabs(ms[s] - beta_s);
        }
        double wdm = warp_reduce_sum_d(ldm);
        if (lane == 0) smem[wid] = wdm;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < 8) ? smem[lane] : 0.0;
            v = warp_reduce_sum_d(v);
            if (lane == 0) smem[0] = v;
        }
        __syncthreads();
        dm_sum_h += smem[0];
        __syncthreads();
    }

    if (tid == 0) {
        out_dm_parent[m] = (float)(dm_sum_h / (double)H);
        out_ent_word2[m] = (float)(ent_sum_h / (double)H);
        out_max_word2[m] = (float)(max_sum_h / (double)H);
    }
}

// ---------------- Stopper Feature Builders & Helpers ----------------
__global__ void build_stop1_feat_kernel(
    const float *__restrict__ h1, const float *__restrict__ ent_para, const float *__restrict__ ent_sent,
    float *__restrict__ out, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * STOP1_IN) return;
    int m = idx / STOP1_IN;
    int c = idx % STOP1_IN;
    if (c < D) out[idx] = h1[(size_t)m * D + c];
    else if (c == D) out[idx] = ent_para[m];
    else out[idx] = ent_sent[m];
}

__global__ void build_stop2_feat_kernel(
    const float *__restrict__ h2,
    const float *__restrict__ dm_parent, const float *__restrict__ ent_word2, const float *__restrict__ max_word2,
    float *__restrict__ out, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * STOP2_IN) return;
    int m = idx / STOP2_IN;
    int c = idx % STOP2_IN;
    if (c < D) out[idx] = h2[(size_t)m * D + c];
    else if (c == D) out[idx] = dm_parent[m];
    else if (c == D + 1) out[idx] = ent_word2[m];
    else out[idx] = max_word2[m];
}

__global__ void add_dstop_h_kernel(const float *__restrict__ d_stop_x, float *__restrict__ d_h, int M, int in_dim) {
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

__global__ void pack_planb_s_kernel(
    const float *__restrict__ pb_s1,     // (M, 1)
    const float *__restrict__ pb_s2_raw, // (M, 3)
    float *__restrict__ s_out,           // (M, 4): [s1, 0, s2_1-s2_0, s2_2-s2_0]
    int M
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float r0 = pb_s2_raw[m * 3 + 0];
    s_out[m * 4 + 0] = pb_s1[m];
    s_out[m * 4 + 1] = 0.0f;
    s_out[m * 4 + 2] = pb_s2_raw[m * 3 + 1] - r0;
    s_out[m * 4 + 3] = pb_s2_raw[m * 3 + 2] - r0;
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
        ell_bits[m * 4 + k] = (float)(nats * INV_LN2_D);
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

// ---------------- Unified Plan B / Plan C Loss & Grad Kernel ----------------
__global__ void planbc_loss_grad_kernel(
    const float *__restrict__ ell_bits, // (M, 4)
    const float *__restrict__ s_pred,   // (M, 4)
    const int *__restrict__ pos,
    const int *__restrict__ para_id,
    const int *__restrict__ para_first,
    const int *__restrict__ sent_id,
    const int *__restrict__ sent_first,
    float *__restrict__ d_ell_w,        // (M, 4)
    float *__restrict__ d_ds1c_raw,     // (M, 4) for 1-stage coop
    float *__restrict__ d_dpb1,         // (M, 1) for Plan B stage 1
    float *__restrict__ d_dpb2_raw,     // (M, 3) for Plan B stage 2
    double *__restrict__ stats,         // (13,)
    int M, int use_planb, int use_coop_1stage, int use_asym_ffn,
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

    if (!use_planb && !use_coop_1stage) {
        for (int k = 0; k < 4; ++k) {
            d_ell_w[m * 4 + k] = D_EXIT_W[k] / (float)M;
            d_ds1c_raw[m * 4 + k] = 0.0f;
        }
        d_dpb1[m] = 0.0f;
        for (int j = 0; j < 3; ++j) d_dpb2_raw[m * 3 + j] = 0.0f;
        atomicAdd(&stats[4], l_base);
        return;
    }

    // Exact per-position FLOPs matching model_planbc.cost_planbc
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
    if (use_asym_ffn) {
        double saved = 2.0 * (double)(N_UP * 2 * D * (FFN - FFN_HALF));
        for (int k = 0; k < 4; ++k) c_flops[k] -= saved;
    }

    if (use_coop_1stage) {
        double s1_flops = 2.0 * (double)((STOP1_IN + 4) * STOP_HID) + 2.0 * (double)H * (p_rows + s_rows);
        for (int k = 0; k < 4; ++k) c_flops[k] += s1_flops;
    } else if (use_planb) {
        double s1_flops = 2.0 * (double)((STOP1_IN + 1) * STOP_HID) + 2.0 * (double)H * (p_rows + s_rows);
        double s2_flops = 2.0 * (double)((STOP2_IN + 3) * STOP_HID) + 2.0 * (double)H * (3.0 * n + s_rows);
        for (int k = 0; k < 4; ++k) c_flops[k] += s1_flops;
        for (int k = 1; k < 4; ++k) c_flops[k] += s2_flops;
    }

    double cn[4];
    for (int k = 0; k < 4; ++k) cn[k] = c_flops[k] / r3_f2_ref_flops;

    double inv_M = 1.0 / (double)M;

    if (use_coop_1stage) {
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
            h_pi_bits -= pi[k] * log_pi[k] * INV_LN2_D;
            soft_cost += pi[k] * cn[k];
            soft_ell += pi[k] * ell[k];
            l_route += pi[k] * (ell[k] + (double)lam * (cn[k] - 1.0));
            v_k[k] = ell[k] + (double)lam * (cn[k] - 1.0) + (double)eta * (log_pi[k] * INV_LN2_D);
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
        d_ds1c_raw[m * 4 + 0] = (float)(-(g_s[1] + g_s[2] + g_s[3]) * inv_M);
        for (int k = 1; k < 4; ++k) d_ds1c_raw[m * 4 + k] = (float)(g_s[k] * inv_M);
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
        return;
    }

    // Plan B: 2-stage hierarchical stopping (Astra 072 §3.3)
    double s1 = (double)s_pred[m * 4 + 0];
    double s2[3] = {0.0, (double)s_pred[m * 4 + 2], (double)s_pred[m * 4 + 3]};

    double a1 = (s1 - (double)lam * (cn[1] - cn[0])) / (double)tau;
    double p_cont, pi1, log_p_cont, log_pi1;
    if (a1 >= 0.0) {
        double ea = exp(-a1);
        p_cont = 1.0 / (1.0 + ea);
        pi1 = ea * p_cont;
        log_p_cont = -log1p(ea);
        log_pi1 = -a1 - log1p(ea);
    } else {
        double ea = exp(a1);
        p_cont = ea / (1.0 + ea);
        pi1 = 1.0 / (1.0 + ea);
        log_p_cont = a1 - log1p(ea);
        log_pi1 = -log1p(ea);
    }

    double a2[3];
    double max_a2 = -1e30;
    for (int j = 0; j < 3; ++j) {
        a2[j] = (s2[j] - (double)lam * (cn[j + 1] - cn[1])) / (double)tau;
        if (a2[j] > max_a2) max_a2 = a2[j];
    }
    double sum_e2 = 0.0;
    for (int j = 0; j < 3; ++j) sum_e2 += exp(a2[j] - max_a2);
    double lse2 = max_a2 + log(sum_e2);
    double pi2[3], log_pi2[3];
    for (int j = 0; j < 3; ++j) {
        log_pi2[j] = a2[j] - lse2;
        pi2[j] = exp(log_pi2[j]);
    }

    double U[4];
    for (int k = 0; k < 4; ++k) U[k] = ell[k] + (double)lam * (cn[k] - 1.0);
    double ell2_bar = 0.0, c2_bar = 0.0, U2_bar = 0.0, h2_bits = 0.0;
    double v2[3];
    for (int j = 0; j < 3; ++j) {
        ell2_bar += pi2[j] * ell[j + 1];
        c2_bar += pi2[j] * cn[j + 1];
        U2_bar += pi2[j] * U[j + 1];
        h2_bits -= pi2[j] * log_pi2[j] * INV_LN2_D;
        v2[j] = U[j + 1] + (double)eta * (log_pi2[j] * INV_LN2_D);
    }
    double h1_bits = -(pi1 * log_pi1 + p_cont * log_p_cont) * INV_LN2_D;
    double h_full = h1_bits + p_cont * h2_bits;
    double l_route = pi1 * U[0] + p_cont * U2_bar - (double)eta * h_full;

    // L_gain: Stage 1 uses Stage 2 actual policy expected loss+cost (stopgrad)
    double y1 = (ell[0] - ell2_bar) - (double)lam * (c2_bar - cn[1]);
    double e1 = s1 - y1;
    double ae1 = fabs(e1);
    double hub1 = (ae1 <= 1.0) ? (0.5 * e1 * e1) : (ae1 - 0.5);
    double dhub1 = (ae1 <= 1.0) ? e1 : ((e1 > 0.0) ? 1.0 : -1.0);

    double l_gain = hub1 / 3.0;
    double g_s1 = (0.2 / 3.0) * dhub1;
    double g_s2[3] = {0.0, 0.0, 0.0};
    for (int j = 1; j < 3; ++j) {
        double e2 = s2[j] - (ell[1] - ell[j + 1]);
        double ae2 = fabs(e2);
        double hub2 = (ae2 <= 1.0) ? (0.5 * e2 * e2) : (ae2 - 0.5);
        double dhub2 = (ae2 <= 1.0) ? e2 : ((e2 > 0.0) ? 1.0 : -1.0);
        l_gain += hub2 / 3.0;
        g_s2[j] += (0.2 / 3.0) * dhub2;
    }

    // Route gradient w.r.t. s1
    double dl_dpcont = (U2_bar - (double)eta * h2_bits) - U[0] + (double)eta * (a1 * INV_LN2_D);
    g_s1 += (double)u_weight * (p_cont * pi1 / (double)tau) * dl_dpcont;

    // Route gradient w.r.t. s2[j]
    double v2_mean = 0.0;
    for (int j = 0; j < 3; ++j) v2_mean += pi2[j] * v2[j];
    for (int j = 0; j < 3; ++j) {
        g_s2[j] += (double)u_weight * p_cont * (pi2[j] * (v2[j] - v2_mean) / (double)tau);
    }

    d_dpb1[m] = (float)(g_s1 * inv_M);
    d_dpb2_raw[m * 3 + 0] = (float)(-(g_s2[1] + g_s2[2]) * inv_M);
    d_dpb2_raw[m * 3 + 1] = (float)(g_s2[1] * inv_M);
    d_dpb2_raw[m * 3 + 2] = (float)(g_s2[2] * inv_M);

    // Marginal exit probs P_k
    double P_marg[4] = {pi1, p_cont * pi2[0], p_cont * pi2[1], p_cont * pi2[2]};
    for (int k = 0; k < 4; ++k) {
        double w_k = (1.0 - (double)u_weight) * (double)D_EXIT_W[k] + (double)u_weight * P_marg[k];
        d_ell_w[m * 4 + k] = (float)(w_k * inv_M);
    }

    // Hard 2-stage selection (Stage 2 skipped if s1 <= lam*(c1-c0))
    int best_k = 0;
    if (s1 > (double)lam * (cn[1] - cn[0])) {
        int best_j = 0;
        double best_sc2 = s2[0] - (double)lam * (cn[1] - cn[1]);
        for (int j = 1; j < 3; ++j) {
            double sc2 = s2[j] - (double)lam * (cn[j + 1] - cn[1]);
            if (sc2 > best_sc2) { best_sc2 = sc2; best_j = j; }
        }
        best_k = best_j + 1;
    }

    double soft_cost = pi1 * cn[0] + p_cont * c2_bar;
    double soft_ell = pi1 * ell[0] + p_cont * ell2_bar;
    double total_m = (1.0 - (double)u_weight) * l_base + (double)u_weight * l_route + 0.2 * l_gain;
    atomicAdd(&stats[4], total_m);
    atomicAdd(&stats[5], soft_cost);
    atomicAdd(&stats[6], cn[best_k]);
    atomicAdd(&stats[7], soft_ell);
    atomicAdd(&stats[8], ell[best_k]);
    atomicAdd(&stats[9 + best_k], 1.0);
}

// ---------------- Masked Grad Norm & AdamW ----------------
__device__ __forceinline__ bool is_param_active(int i, int use_planb, int use_coop_1stage) {
    if (i < BASE_PARAMS) return true;
    if (i < BASE_PARAMS + S1C_PARAMS) return use_coop_1stage != 0;
    return use_planb != 0;
}

__global__ void grad_norm_sq_masked_kernel(
    const float *__restrict__ g, double *__restrict__ block_out, int *__restrict__ nonfinite_flag,
    int N, int use_planb, int use_coop_1stage
) {
    double acc = 0.0;
    int bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        if (!is_param_active(i, use_planb, use_coop_1stage)) continue;
        float v = g[i];
        if (!isfinite(v)) bad = 1;
        else acc += (double)v * (double)v;
    }
    if (bad) atomicExch(nonfinite_flag, 1);
    __shared__ double smem[8];
    double ws = warp_reduce_sum_d(acc);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? smem[lane] : 0.0;
        v = warp_reduce_sum_d(v);
        if (lane == 0) block_out[blockIdx.x] = v;
    }
}

__global__ void adamw_step_masked_kernel(
    float *__restrict__ p, const float *__restrict__ g,
    float *__restrict__ m, float *__restrict__ v,
    float clip_coef, float lr, float beta1, float beta2, float eps, float wd,
    float inv_bc1, float inv_bc2, int N, int use_planb, int use_coop_1stage
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (!is_param_active(i, use_planb, use_coop_1stage)) return;
    float gi = g[i] * clip_coef;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    float pi = p[i];
    pi -= lr * wd * pi;
    pi -= lr * m_hat / (sqrtf(v_hat) + eps);
    p[i] = pi;
}

// ---------------- Plan B/C Engine ----------------
struct BlockActs {
    float *z_in, *h, *ln_mean, *ln_rstd;
    float *Q, *K, *V;
    float *P;
    float *A_merged, *y;
    float *ff_h, *ff_mean, *ff_rstd, *ff_u, *ff_g;
};

struct StepDiag {
    double exit_bits[4];
    double obj;
    double soft_cost;
    double hard_cost;
    double soft_ell;
    double hard_ell;
    double hard_ratios[4];
};

struct PlanBCEngine {
    cublasHandle_t cublas = nullptr;
    int maxB = 0, maxT = 0;
    int use_planb = 0, use_coop_1stage = 0, use_asym_ffn = 0;

    float *d_params = nullptr, *d_grads = nullptr, *d_m = nullptr, *d_v = nullptr;
    float *d_pe = nullptr;
    ModelPtrs W{}, dW{};

    int *d_x = nullptr, *d_y = nullptr, *d_seg = nullptr, *d_pos = nullptr;
    int *d_para_id = nullptr, *d_sent_id = nullptr;
    int *d_para_first = nullptr, *d_sent_first = nullptr;
    int *d_sent_parent_para = nullptr;
    int *d_n_para_closed = nullptr, *d_n_sent_closed = nullptr;
    int *d_n_para_open = nullptr, *d_n_sent_open = nullptr;
    uint8_t *d_depths = nullptr;

    float *d_z_bot = nullptr, *d_h0_state = nullptr;
    float *d_mem_h[N_UP]{}, *d_mem_ln_mean[N_UP]{}, *d_mem_ln_rstd[N_UP]{};
    float *d_K_word[N_UP]{}, *d_V_word[N_UP]{};
    float *d_dK_word[N_UP]{}, *d_dV_word[N_UP]{};

    float *d_K_para_open = nullptr, *d_V_para_open = nullptr;
    float *d_K_para_closed = nullptr, *d_V_para_closed = nullptr;
    float *d_K_sent_open = nullptr, *d_V_sent_open = nullptr;
    float *d_K_sent_closed = nullptr, *d_V_sent_closed = nullptr;
    float *d_dK_unit_open = nullptr, *d_dV_unit_open = nullptr;
    float *d_dK_unit_closed = nullptr, *d_dV_unit_closed = nullptr;
    float *d_log_alpha = nullptr, *d_log_beta = nullptr;
    float *d_dlog_alpha = nullptr, *d_dlog_beta = nullptr;

    // Stopper buffers (Stage 1 & Stage 2)
    float *d_stop1_x = nullptr, *d_stop1_u1 = nullptr, *d_stop1_g1 = nullptr;
    float *d_stop2_x = nullptr, *d_stop2_u1 = nullptr, *d_stop2_g1 = nullptr;
    float *d_s1c_raw = nullptr, *d_ds1c_raw = nullptr;
    float *d_pb1_out = nullptr, *d_dpb1 = nullptr;
    float *d_pb2_raw = nullptr, *d_dpb2_raw = nullptr;
    float *d_s_pred = nullptr;
    float *d_dstop_g1 = nullptr, *d_dstop1_x = nullptr, *d_dstop2_x = nullptr;

    BlockActs acts[N_SLOTS]{};
    float *d_exit_z[N_LOOP]{}, *d_exit_state[N_LOOP]{}, *d_exit_mean[N_LOOP]{}, *d_exit_rstd[N_LOOP]{};
    float *d_logits = nullptr;

    float *d_ell_bits = nullptr, *d_lse_max = nullptr, *d_lse_invsum = nullptr, *d_ell_w = nullptr;
    double *d_stats = nullptr;

    float *d_tmp_MD1 = nullptr, *d_tmp_MD2 = nullptr, *d_tmp_MD3 = nullptr;
    float *d_tmp_MFFN = nullptr;
    float *d_tmp_S = nullptr, *d_tmp_A = nullptr;
    float *d_dQ = nullptr, *d_dK = nullptr, *d_dV = nullptr;
    float *d_dz = nullptr, *d_dy_buf = nullptr;
    double *d_norm_blocks = nullptr;
    int *d_nonfinite = nullptr;

    double *d_eval_losses4 = nullptr, *d_eval_ent1 = nullptr;
    float *d_eval_maxp1 = nullptr, *d_eval_margin1 = nullptr, *d_eval_delta1 = nullptr;
    float *d_eval_hpara = nullptr, *d_eval_hsent = nullptr;
    float *d_eval_dmparent = nullptr, *d_eval_entw2 = nullptr, *d_eval_maxw2 = nullptr;

    void alloc(int B, int T, const ArmConfig &arm) {
        maxB = B; maxT = T;
        use_planb = arm.use_planb;
        use_coop_1stage = arm.use_coop_1stage;
        use_asym_ffn = arm.use_asym_ffn;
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

        int M = B * T;
        size_t sz_M  = (size_t)M * sizeof(float);
        size_t sz_Mi = (size_t)M * sizeof(int);
        size_t sz_MD = (size_t)M * D * sizeof(float);
        size_t sz_MFFN = (size_t)M * FFN * sizeof(float);
        size_t sz_P  = (size_t)B * H * T * T * sizeof(float);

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
        CUDA_CHECK(cudaMalloc(&d_depths, (size_t)M));

        CUDA_CHECK(cudaMalloc(&d_z_bot, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_h0_state, sz_MD));
        for (int u = 0; u < N_UP; ++u) {
            CUDA_CHECK(cudaMalloc(&d_mem_h[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_mem_ln_mean[u], sz_M));
            CUDA_CHECK(cudaMalloc(&d_mem_ln_rstd[u], sz_M));
            CUDA_CHECK(cudaMalloc(&d_K_word[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_V_word[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_dK_word[u], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_dV_word[u], sz_MD));
        }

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

        CUDA_CHECK(cudaMalloc(&d_stop1_x, (size_t)M * STOP1_IN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stop1_u1, (size_t)M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stop1_g1, (size_t)M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stop2_x, (size_t)M * STOP2_IN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stop2_u1, (size_t)M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stop2_g1, (size_t)M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s1c_raw, (size_t)M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ds1c_raw, (size_t)M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pb1_out, sz_M));
        CUDA_CHECK(cudaMalloc(&d_dpb1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_pb2_raw, (size_t)M * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dpb2_raw, (size_t)M * 3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s_pred, (size_t)M * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dstop_g1, (size_t)M * STOP_HID * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dstop1_x, (size_t)M * STOP1_IN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dstop2_x, (size_t)M * STOP2_IN * sizeof(float)));

        for (int s = 0; s < N_SLOTS; ++s) {
            CUDA_CHECK(cudaMalloc(&acts[s].z_in, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].h, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].ln_mean, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].ln_rstd, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].Q, sz_MD));
            if (s < N_BOT) {
                CUDA_CHECK(cudaMalloc(&acts[s].K, sz_MD));
                CUDA_CHECK(cudaMalloc(&acts[s].V, sz_MD));
            }
            CUDA_CHECK(cudaMalloc(&acts[s].P, sz_P));
            CUDA_CHECK(cudaMalloc(&acts[s].A_merged, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].y, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_h, sz_MD));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_mean, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_rstd, sz_M));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_u, sz_MFFN));
            CUDA_CHECK(cudaMalloc(&acts[s].ff_g, sz_MFFN));
        }

        for (int k = 0; k < N_LOOP; ++k) {
            CUDA_CHECK(cudaMalloc(&d_exit_z[k], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_exit_state[k], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_exit_mean[k], sz_M));
            CUDA_CHECK(cudaMalloc(&d_exit_rstd[k], sz_M));
        }
        CUDA_CHECK(cudaMalloc(&d_logits, (size_t)4 * M * V * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_ell_bits, (size_t)4 * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lse_max, (size_t)4 * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lse_invsum, (size_t)4 * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ell_w, (size_t)4 * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_stats, 13 * sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_tmp_MD1, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MD2, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MD3, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MFFN, sz_MFFN));
        CUDA_CHECK(cudaMalloc(&d_tmp_S, sz_P));
        CUDA_CHECK(cudaMalloc(&d_tmp_A, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dQ, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dK, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dV, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dz, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_dy_buf, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_norm_blocks, 256 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_nonfinite, sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_eval_losses4, (size_t)M * 4 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_eval_ent1, (size_t)M * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_eval_maxp1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_margin1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_delta1, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_hpara, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_hsent, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_dmparent, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_entw2, sz_M));
        CUDA_CHECK(cudaMalloc(&d_eval_maxw2, sz_M));
    }

    void upload_batch(
        const std::vector<int> &hx, const std::vector<int> &hy,
        const std::vector<int> &hseg, const std::vector<int> &hpos,
        const BoundaryHost &bh, int B, int T
    ) {
        size_t sz = (size_t)B * T * sizeof(int);
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y, hy.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seg, hseg.data(), sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, hpos.data(), sz, cudaMemcpyHostToDevice));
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
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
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

        float scale = 1.0f / sqrtf((float)HD), zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &scale,
            ac.K, HD, (long long)T * HD, ac.Q, HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));
        word_softmax_fwd_kernel<<<B * H * T, 256>>>(
            d_tmp_S, d_seg, nullptr, nullptr, nullptr, nullptr, ac.P, B, T, 0);
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &one,
            ac.V, HD, (long long)T * HD, ac.P, T, (long long)T * T,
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
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
        int blk_id = N_BOT + u;
        int slot = N_BOT + k * N_UP + u;
        BlockPtrs &bp = W.blk[blk_id];
        BlockActs &ac = acts[slot];

        CUDA_CHECK(cudaMemcpy(ac.z_in, z_in, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        layernorm_fwd_kernel<<<M, 256>>>(ac.z_in, bp.ln_w, bp.ln_b, ac.h, ac.ln_mean, ac.ln_rstd, M);
        linear_fwd(cublas, ac.h, bp.q_w, d_tmp_MD1, M, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, ac.Q, B, T);

        float scale = 1.0f / sqrtf((float)HD), zero = 0.0f, one = 1.0f;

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
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &scale,
                d_K_word[u], HD, (long long)T * HD, ac.Q, HD, (long long)T * HD,
                &zero, d_tmp_S, T, (long long)T * T, B * H));
            int bmode = (k == 1) ? 1 : 0;
            word_softmax_fwd_kernel<<<B * H * T, 256>>>(
                d_tmp_S, d_seg, d_sent_id, d_n_sent_open, d_n_sent_closed,
                (bmode == 1) ? d_log_beta : nullptr, ac.P, B, T, bmode);
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &one,
                d_V_word[u], HD, (long long)T * HD, ac.P, T, (long long)T * T,
                &zero, d_tmp_A, HD, (long long)T * HD, B * H));
        }

        merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, ac.A_merged, B, T);
        linear_fwd(cublas, ac.A_merged, bp.o_w, d_tmp_MD1, M, D, D);
        add_kernel<<<g_MD, 256>>>(ac.z_in, d_tmp_MD1, ac.y, n_MD);

        layernorm_fwd_kernel<<<M, 256>>>(ac.y, bp.ff_ln_w, bp.ff_ln_b, ac.ff_h, ac.ff_mean, ac.ff_rstd, M);
        // Plan C Asymmetric FFN: shrink GEMM dimensions to FFN_HALF=512 on loop 1 (k==0)
        int ffn_w = (use_asym_ffn && k == 0) ? FFN_HALF : FFN;
        linear_fwd(cublas, ac.ff_h, bp.ff1_w, ac.ff_u, M, ffn_w, D);
        int n_MFFN = M * ffn_w;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(ac.ff_u, ac.ff_g, n_MFFN);
        if (ffn_w < FFN) {
            linear_fwd_ldw(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, ffn_w, FFN);
        } else {
            linear_fwd(cublas, ac.ff_g, bp.ff2_w, d_tmp_MD1, M, D, FFN);
        }
        add_kernel<<<g_MD, 256>>>(ac.y, d_tmp_MD1, z_out, n_MD);
    }

    void build_public_memory(int B, int T) {
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
        for (int u = 0; u < N_UP; ++u) {
            BlockPtrs &bp = W.blk[N_BOT + u];
            layernorm_fwd_kernel<<<M, 256>>>(d_z_bot, bp.ln_w, bp.ln_b, d_mem_h[u], d_mem_ln_mean[u], d_mem_ln_rstd[u], M);
            linear_fwd(cublas, d_mem_h[u], bp.k_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_K_word[u], B, T);
            linear_fwd(cublas, d_mem_h[u], bp.v_w, d_tmp_MD1, M, D, D);
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_V_word[u], B, T);
        }
        build_unit_kv_fwd_kernel<<<B * H, HD>>>(
            d_K_word[0], d_V_word[0], d_para_id, d_n_para_open, d_n_para_closed,
            d_K_para_open, d_V_para_open, d_K_para_closed, d_V_para_closed, B, T);
        build_unit_kv_fwd_kernel<<<B * H, HD>>>(
            d_K_word[1], d_V_word[1], d_sent_id, d_n_sent_open, d_n_sent_closed,
            d_K_sent_open, d_V_sent_open, d_K_sent_closed, d_V_sent_closed, B, T);
    }

    void forward(int B, int T, bool compute_h0 = false) {
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, M);
        float *cur_z = d_tmp_MD2, *nxt_z = d_tmp_MD3;

        for (int i = 0; i < N_BOT; ++i) {
            bottom_block_fwd(i, i, cur_z, nxt_z, B, T);
            std::swap(cur_z, nxt_z);
        }
        CUDA_CHECK(cudaMemcpy(d_z_bot, cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        if (compute_h0) {
            layernorm_fwd_kernel<<<M, 256>>>(d_z_bot, W.out_w, W.out_b, d_h0_state, d_exit_mean[0], d_exit_rstd[0], M);
        }
        build_public_memory(B, T);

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

            int gM = (M + 255) / 256;
            if (k == 0) {
                hier_attn_entropy_kernel<<<gM, 256>>>(
                    acts[N_BOT + 0].P, d_log_alpha, d_para_first, d_para_id, d_eval_hpara, B, T);
                hier_attn_entropy_kernel<<<gM, 256>>>(
                    acts[N_BOT + 1].P, d_log_beta, d_sent_first, d_sent_id, d_eval_hsent, B, T);

                if (use_coop_1stage) {
                    build_stop1_feat_kernel<<<(M * STOP1_IN + 255) / 256, 256>>>(
                        d_exit_state[0], d_eval_hpara, d_eval_hsent, d_stop1_x, M);
                    linear_fwd(cublas, d_stop1_x, W.s1c_w1, d_stop1_u1, M, STOP_HID, STOP1_IN);
                    add_bias_2d_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_stop1_u1, W.s1c_b1, M, STOP_HID);
                    gelu_fwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_stop1_u1, d_stop1_g1, M * STOP_HID);
                    linear_fwd(cublas, d_stop1_g1, W.s1c_w2, d_s1c_raw, M, 4, STOP_HID);
                    add_bias_2d_kernel<<<(M * 4 + 255) / 256, 256>>>(d_s1c_raw, W.s1c_b2, M, 4);
                    sub_col0_4_kernel<<<gM, 256>>>(d_s1c_raw, d_s_pred, M);
                } else if (use_planb) {
                    build_stop1_feat_kernel<<<(M * STOP1_IN + 255) / 256, 256>>>(
                        d_exit_state[0], d_eval_hpara, d_eval_hsent, d_stop1_x, M);
                    linear_fwd(cublas, d_stop1_x, W.pb1_w1, d_stop1_u1, M, STOP_HID, STOP1_IN);
                    add_bias_2d_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_stop1_u1, W.pb1_b1, M, STOP_HID);
                    gelu_fwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_stop1_u1, d_stop1_g1, M * STOP_HID);
                    linear_fwd(cublas, d_stop1_g1, W.pb1_w2, d_pb1_out, M, 1, STOP_HID);
                    add_bias_2d_kernel<<<gM, 256>>>(d_pb1_out, W.pb1_b2, M, 1);
                } else {
                    CUDA_CHECK(cudaMemset(d_s_pred, 0, (size_t)M * 4 * sizeof(float)));
                }
            } else if (k == 1) {
                word_attn_stats_kernel<<<M, 256>>>(
                    acts[N_BOT + 1 * N_UP + 1].P, d_log_beta, d_seg, d_sent_id, d_sent_first,
                    d_eval_dmparent, d_eval_entw2, d_eval_maxw2, B, T);
                if (use_planb) {
                    build_stop2_feat_kernel<<<(M * STOP2_IN + 255) / 256, 256>>>(
                        d_exit_state[1], d_eval_dmparent, d_eval_entw2, d_eval_maxw2, d_stop2_x, M);
                    linear_fwd(cublas, d_stop2_x, W.pb2_w1, d_stop2_u1, M, STOP_HID, STOP2_IN);
                    add_bias_2d_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_stop2_u1, W.pb2_b1, M, STOP_HID);
                    gelu_fwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_stop2_u1, d_stop2_g1, M * STOP_HID);
                    linear_fwd(cublas, d_stop2_g1, W.pb2_w2, d_pb2_raw, M, 3, STOP_HID);
                    add_bias_2d_kernel<<<(M * 3 + 255) / 256, 256>>>(d_pb2_raw, W.pb2_b2, M, 3);
                    pack_planb_s_kernel<<<gM, 256>>>(d_pb1_out, d_pb2_raw, d_s_pred, M);
                }
            }
        }
    }

    void forward_var_depth_mj(int B, int T, const uint8_t *h_depths) {
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
        CUDA_CHECK(cudaMemcpy(d_depths, h_depths, (size_t)M, cudaMemcpyHostToDevice));

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, M);
        float *cur_z = d_tmp_MD2, *nxt_z = d_tmp_MD3;
        for (int i = 0; i < N_BOT; ++i) {
            bottom_block_fwd(i, i, cur_z, nxt_z, B, T);
            std::swap(cur_z, nxt_z);
        }
        CUDA_CHECK(cudaMemcpy(d_z_bot, cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        build_public_memory(B, T);

        float *z_for_m = d_exit_z[0];
        CUDA_CHECK(cudaMemcpy(z_for_m, cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        for (int k = 0; k < N_LOOP; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(z_for_m, W.step_emb + k * D, nxt_z, M);
            float *tmp_in = nxt_z, *tmp_out = cur_z;
            for (int u = 0; u < N_UP; ++u) {
                shared_block_fwd(u, k, tmp_in, tmp_out, B, T);
                std::swap(tmp_in, tmp_out);
            }
            select_active_z_kernel<<<g_MD, 256>>>(tmp_in, z_for_m, d_depths, d_exit_z[1], M, k);
            CUDA_CHECK(cudaMemcpy(z_for_m, d_exit_z[1], (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        layernorm_fwd_kernel<<<M, 256>>>(z_for_m, W.out_w, W.out_b, d_exit_state[0], d_exit_mean[0], d_exit_rstd[0], M);
        linear_fwd(cublas, d_exit_state[0], W.emb_w, d_logits, M, V, D);

        // J pass: exact 2-loop reading against SAME public memory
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

    StepDiag compute_loss(
        int B, int T, float u_weight, float tau, float eta, float lam,
        double r3_f2_ref_flops, bool write_grad
    ) {
        int M = B * T;
        CUDA_CHECK(cudaMemset(d_stats, 0, 13 * sizeof(double)));
        ce_fwd_bits_kernel<<<4 * M, 256>>>(d_logits, d_y, d_ell_bits, d_lse_max, d_lse_invsum, M);
        planbc_loss_grad_kernel<<<(M + 255) / 256, 256>>>(
            d_ell_bits, d_s_pred, d_pos, d_para_id, d_para_first, d_sent_id, d_sent_first,
            d_ell_w, d_ds1c_raw, d_dpb1, d_dpb2_raw, d_stats,
            M, use_planb, use_coop_1stage, use_asym_ffn,
            u_weight, tau, eta, lam, r3_f2_ref_flops);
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
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256, n_MFFN = M * FFN;
        BlockPtrs &bp = W.blk[blk_id], &dbp = dW.blk[blk_id];
        BlockActs &ac = acts[slot];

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

        float one = 1.0f, zero = 0.0f, scale = 1.0f / sqrtf((float)HD);
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &one,
            d_tmp_A, HD, (long long)T * HD, ac.P, T, (long long)T * T,
            &zero, d_dV, HD, (long long)T * HD, B * H));
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &one,
            ac.V, HD, (long long)T * HD, d_tmp_A, HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));
        word_softmax_bwd_kernel<<<B * H * T, 256>>>(ac.P, d_tmp_S, d_seg, nullptr, d_tmp_S, nullptr, B, T, 0);
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &scale,
            ac.K, HD, (long long)T * HD, d_tmp_S, T, (long long)T * T,
            &zero, d_dQ, HD, (long long)T * HD, B * H));
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &scale,
            ac.Q, HD, (long long)T * HD, d_tmp_S, T, (long long)T * T,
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
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
        int ffn_w = (use_asym_ffn && k == 0) ? FFN_HALF : FFN;
        int n_MFFN = M * ffn_w;
        int blk_id = N_BOT + u;
        int slot = N_BOT + k * N_UP + u;
        BlockPtrs &bp = W.blk[blk_id], &dbp = dW.blk[blk_id];
        BlockActs &ac = acts[slot];

        CUDA_CHECK(cudaMemcpy(d_dy_buf, d_dz, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        if (ffn_w < FFN) {
            linear_bwd_dw_ldw(cublas, d_dz, ac.ff_g, dbp.ff2_w, M, D, ffn_w, FFN);
            linear_bwd_dx_ldw(cublas, d_dz, bp.ff2_w, d_tmp_MFFN, M, D, ffn_w, FFN, 0.0f);
        } else {
            linear_bwd_dw(cublas, d_dz, ac.ff_g, dbp.ff2_w, M, D, FFN);
            linear_bwd_dx(cublas, d_dz, bp.ff2_w, d_tmp_MFFN, M, D, FFN, 0.0f);
        }
        gelu_bwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(d_tmp_MFFN, ac.ff_u, d_tmp_MFFN, n_MFFN);
        linear_bwd_dw(cublas, d_tmp_MFFN, ac.ff_h, dbp.ff1_w, M, ffn_w, D);
        linear_bwd_dx(cublas, d_tmp_MFFN, bp.ff1_w, d_tmp_MD1, M, ffn_w, D, 0.0f);
        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, ac.y, ac.ff_mean, ac.ff_rstd, dbp.ff_ln_w, dbp.ff_ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, ac.y, bp.ff_ln_w, ac.ff_mean, ac.ff_rstd, d_dy_buf, M, 1);

        CUDA_CHECK(cudaMemcpy(d_dz, d_dy_buf, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        linear_bwd_dw(cublas, d_dy_buf, ac.A_merged, dbp.o_w, M, D, D);
        linear_bwd_dx(cublas, d_dy_buf, bp.o_w, d_tmp_MD1, M, D, D, 0.0f);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_A, B, T);

        float one = 1.0f, zero = 0.0f, scale = 1.0f / sqrtf((float)HD);

        if (k == 0) {
            CUDA_CHECK(cudaMemset(d_dK_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_dV_unit_closed, 0, (size_t)n_MD * sizeof(float)));
            if (u == 1) {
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
            }
        } else {
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &one,
                d_tmp_A, HD, (long long)T * HD, ac.P, T, (long long)T * T,
                &one, d_dV_word[u], HD, (long long)T * HD, B * H));
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &one,
                d_V_word[u], HD, (long long)T * HD, d_tmp_A, HD, (long long)T * HD,
                &zero, d_tmp_S, T, (long long)T * T, B * H));

            int bmode = (k == 1) ? 1 : 0;
            word_softmax_bwd_kernel<<<B * H * T, 256>>>(
                ac.P, d_tmp_S, d_seg, d_sent_id, d_tmp_S, (bmode == 1) ? d_dlog_beta : nullptr, B, T, bmode);

            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &scale,
                d_K_word[u], HD, (long long)T * HD, d_tmp_S, T, (long long)T * T,
                &zero, d_dQ, HD, (long long)T * HD, B * H));
            CUBLAS_CHECK(cublasSgemmStridedBatched(
                cublas, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &scale,
                ac.Q, HD, (long long)T * HD, d_tmp_S, T, (long long)T * T,
                &one, d_dK_word[u], HD, (long long)T * HD, B * H));
        }

        merge_heads_kernel<<<g_MD, 256>>>(d_dQ, d_tmp_MD1, B, T);
        linear_bwd_dw(cublas, d_tmp_MD1, ac.h, dbp.q_w, M, D, D);
        linear_bwd_dx(cublas, d_tmp_MD1, bp.q_w, d_tmp_MD2, M, D, D, 0.0f);

        layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD2, ac.z_in, ac.ln_mean, ac.ln_rstd, dbp.ln_w, dbp.ln_b, M);
        layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD2, ac.z_in, bp.ln_w, ac.ln_mean, ac.ln_rstd, d_dz, M, 1);
    }

    void backward(int B, int T) {
        int M = B * T, n_MD = M * D, g_MD = (n_MD + 255) / 256;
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
            float *dlog_k = d_logits + (size_t)k * M * V;
            linear_bwd_dw(cublas, dlog_k, d_exit_state[k], dW.emb_w, M, V, D);
            linear_bwd_dx(cublas, dlog_k, W.emb_w, d_tmp_MD1, M, V, D, 0.0f);

            if (k == 1 && use_planb) {
                bias_bwd_2d_kernel<<<3, 256>>>(d_dpb2_raw, dW.pb2_b2, M, 3);
                linear_bwd_dw(cublas, d_dpb2_raw, d_stop2_g1, dW.pb2_w2, M, 3, STOP_HID);
                linear_bwd_dx(cublas, d_dpb2_raw, W.pb2_w2, d_dstop_g1, M, 3, STOP_HID, 0.0f);
                gelu_bwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_dstop_g1, d_stop2_u1, d_dstop_g1, M * STOP_HID);
                bias_bwd_2d_kernel<<<STOP_HID, 256>>>(d_dstop_g1, dW.pb2_b1, M, STOP_HID);
                linear_bwd_dw(cublas, d_dstop_g1, d_stop2_x, dW.pb2_w1, M, STOP_HID, STOP2_IN);
                linear_bwd_dx(cublas, d_dstop_g1, W.pb2_w1, d_dstop2_x, M, STOP_HID, STOP2_IN, 0.0f);
                add_dstop_h_kernel<<<g_MD, 256>>>(d_dstop2_x, d_tmp_MD1, M, STOP2_IN);
            } else if (k == 0 && use_planb) {
                bias_bwd_2d_kernel<<<1, 256>>>(d_dpb1, dW.pb1_b2, M, 1);
                linear_bwd_dw(cublas, d_dpb1, d_stop1_g1, dW.pb1_w2, M, 1, STOP_HID);
                linear_bwd_dx(cublas, d_dpb1, W.pb1_w2, d_dstop_g1, M, 1, STOP_HID, 0.0f);
                gelu_bwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_dstop_g1, d_stop1_u1, d_dstop_g1, M * STOP_HID);
                bias_bwd_2d_kernel<<<STOP_HID, 256>>>(d_dstop_g1, dW.pb1_b1, M, STOP_HID);
                linear_bwd_dw(cublas, d_dstop_g1, d_stop1_x, dW.pb1_w1, M, STOP_HID, STOP1_IN);
                linear_bwd_dx(cublas, d_dstop_g1, W.pb1_w1, d_dstop1_x, M, STOP_HID, STOP1_IN, 0.0f);
                add_dstop_h_kernel<<<g_MD, 256>>>(d_dstop1_x, d_tmp_MD1, M, STOP1_IN);
            } else if (k == 0 && use_coop_1stage) {
                bias_bwd_2d_kernel<<<4, 256>>>(d_ds1c_raw, dW.s1c_b2, M, 4);
                linear_bwd_dw(cublas, d_ds1c_raw, d_stop1_g1, dW.s1c_w2, M, 4, STOP_HID);
                linear_bwd_dx(cublas, d_ds1c_raw, W.s1c_w2, d_dstop_g1, M, 4, STOP_HID, 0.0f);
                gelu_bwd_kernel<<<(M * STOP_HID + 255) / 256, 256>>>(d_dstop_g1, d_stop1_u1, d_dstop_g1, M * STOP_HID);
                bias_bwd_2d_kernel<<<STOP_HID, 256>>>(d_dstop_g1, dW.s1c_b1, M, STOP_HID);
                linear_bwd_dw(cublas, d_dstop_g1, d_stop1_x, dW.s1c_w1, M, STOP_HID, STOP1_IN);
                linear_bwd_dx(cublas, d_dstop_g1, W.s1c_w1, d_dstop1_x, M, STOP_HID, STOP1_IN, 0.0f);
                add_dstop_h_kernel<<<g_MD, 256>>>(d_dstop1_x, d_tmp_MD1, M, STOP1_IN);
            }

            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_exit_z[k], d_exit_mean[k], d_exit_rstd[k], dW.out_w, dW.out_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_exit_z[k], W.out_w, d_exit_mean[k], d_exit_rstd[k], d_dz, M, 1);

            for (int u = N_UP - 1; u >= 0; --u) shared_block_bwd(u, k, B, T);
            step_emb_bwd_kernel<<<D, 256>>>(d_dz, dW.step_emb + k * D, M);
        }

        for (int u = 0; u < N_UP; ++u) {
            BlockPtrs &bp = W.blk[N_BOT + u], &dbp = dW.blk[N_BOT + u];
            merge_heads_kernel<<<g_MD, 256>>>(d_dK_word[u], d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, d_mem_h[u], dbp.k_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.k_w, d_tmp_MD2, M, D, D, 0.0f);
            merge_heads_kernel<<<g_MD, 256>>>(d_dV_word[u], d_tmp_MD1, B, T);
            linear_bwd_dw(cublas, d_tmp_MD1, d_mem_h[u], dbp.v_w, M, D, D);
            linear_bwd_dx(cublas, d_tmp_MD1, bp.v_w, d_tmp_MD2, M, D, D, 1.0f);
            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD2, d_z_bot, d_mem_ln_mean[u], d_mem_ln_rstd[u], dbp.ln_w, dbp.ln_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD2, d_z_bot, bp.ln_w, d_mem_ln_mean[u], d_mem_ln_rstd[u], d_dz, M, 1);
        }

        for (int i = N_BOT - 1; i >= 0; --i) bottom_block_bwd(i, i, B, T);
        emb_bwd_kernel<<<g_MD, 256>>>(d_x, d_dz, dW.emb_w, M);
    }

    double adamw_update(int step_num, float lr = 0.0003f, float wd = 0.01f) {
        CUDA_CHECK(cudaMemset(d_nonfinite, 0, sizeof(int)));
        grad_norm_sq_masked_kernel<<<256, 256>>>(d_grads, d_norm_blocks, d_nonfinite, TOTAL_PARAMS, use_planb, use_coop_1stage);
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
            clip_coef, lr, beta1, beta2, eps, wd, inv_bc1, inv_bc2, TOTAL_PARAMS, use_planb, use_coop_1stage);
        return total_norm;
    }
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

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --parity-pattern | --train | --extract | --eval-mj ...\n", argv[0]);
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "--parity-pattern") {
        ArmConfig arm = parse_arm(argv[2]);
        VocabBytes vb = load_vocab_bytes(argv[3]);
        std::string init_p = argv[4], pe_p = argv[5];
        int B = atoi(argv[6]), T = atoi(argv[7]), steps = atoi(argv[8]);
        double r3_ref = atof(argv[9]);
        float u_w = (float)atof(argv[10]), tau = (float)atof(argv[11]), eta = (float)atof(argv[12]);
        double lam = atof(argv[13]);
        std::string xp = argv[14], yp = argv[15], sp = argv[16], pp = argv[17], out_dir = argv[18];

        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);
        int M = B * T;
        std::vector<int> all_x, all_y, all_seg, all_pos;
        read_bin(xp, all_x, (size_t)steps * M);
        read_bin(yp, all_y, (size_t)steps * M);
        read_bin(sp, all_seg, (size_t)steps * M);
        read_bin(pp, all_pos, (size_t)steps * M);

        PlanBCEngine eng;
        eng.alloc(B, T, arm);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        int n_save = std::min(M, 64);
        std::vector<double> exit_s1(4, 0.0), step_losses(steps, 0.0), lam_hist(steps, 0.0);
        double ema_excess = 0.0;
        BoundaryHost bh;

        for (int s = 0; s < steps; ++s) {
            std::vector<int> hx(all_x.begin() + s * M, all_x.begin() + (s + 1) * M);
            std::vector<int> hy(all_y.begin() + s * M, all_y.begin() + (s + 1) * M);
            std::vector<int> hseg(all_seg.begin() + s * M, all_seg.begin() + (s + 1) * M);
            std::vector<int> hpos(all_pos.begin() + s * M, all_pos.begin() + (s + 1) * M);
            compute_boundaries_host(vb, hx, hseg, B, T, bh);
            eng.upload_batch(hx, hy, hseg, hpos, bh, B, T);
            eng.forward(B, T);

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
            }

            lam_hist[s] = lam;
            StepDiag dg = eng.compute_loss(B, T, u_w, tau, eta, (float)lam, r3_ref, true);
            step_losses[s] = dg.obj;
            if (s == 0) for (int k = 0; k < 4; ++k) exit_s1[k] = dg.exit_bits[k];

            eng.backward(B, T);
            if (s == 0) {
                std::vector<float> h_grads(TOTAL_PARAMS);
                CUDA_CHECK(cudaMemcpy(h_grads.data(), eng.d_grads, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                write_bin(out_dir + "/cuda_grads_s1.bin", h_grads.data(), TOTAL_PARAMS);
            }
            eng.adamw_update(s + 1);
            if (arm.use_planb || arm.use_coop_1stage) {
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
        for (int k = 0; k < 4; ++k) jf << (k ? ", " : "") << std::fixed << exit_s1[k];
        jf << "],\n  \"step_losses\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << step_losses[s];
        jf << "],\n  \"lam_hist\": [";
        for (int s = 0; s < steps; ++s) jf << (s ? ", " : "") << std::fixed << lam_hist[s];
        jf << "]\n}\n";
        return 0;
    }

    if (cmd == "--train") {
        ArmConfig arm = parse_arm(argv[2]);
        VocabBytes vb = load_vocab_bytes(argv[3]);
        std::string init_p = argv[4], pe_p = argv[5], train_p = argv[6];
        int steps = atoi(argv[7]), seed = atoi(argv[8]);
        double r3_ref = atof(argv[9]);
        std::string out_w = argv[10], out_log = argv[11];

        const int B = 8, T = 512, M = B * T;
        StreamData sd = load_stream(train_p);
        std::vector<float> h_init, h_pe;
        read_bin(init_p, h_init, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        PlanBCEngine eng;
        eng.alloc(B, T, arm);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_init.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> hx, hy, hseg, hpos;
        BoundaryHost bh;

        double lam = 0.0, ema_excess = 0.0;
        int collapse_streak = 0, max_collapse_streak = 0;
        bool is_coop = (arm.use_planb || arm.use_coop_1stage);
        auto t0 = std::chrono::steady_clock::now();
        StepDiag last_dg{};
        double last_gnorm = 0.0;
        std::vector<std::string> log_entries;

        for (int step = 1; step <= steps; ++step) {
            int64_t start = (int64_t)(step - 1) * M;
            make_batch(sd, start, B, T, hx, hy, hseg, hpos);
            compute_boundaries_host(vb, hx, hseg, B, T, bh);
            eng.upload_batch(hx, hy, hseg, hpos, bh, B, T);

            float u_w = 0.0f, tau = 0.25f, eta = 0.02f;
            if (is_coop) coop_schedule_host(step, u_w, tau, eta);

            eng.forward(B, T);
            StepDiag dg = eng.compute_loss(B, T, u_w, tau, eta, (float)lam, r3_ref, true);
            eng.backward(B, T);
            double gnorm = eng.adamw_update(step);

            if (is_coop) {
                double excess = dg.soft_cost - 1.0;
                ema_excess = 0.95 * ema_excess + 0.05 * excess;
                lam = std::max(0.0, lam + 0.02 * ema_excess);
            }

            last_dg = dg;
            last_gnorm = gnorm;

            if (step == 1 || step % 256 == 0 || step == steps) {
                CUDA_CHECK(cudaDeviceSynchronize());
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

                double max_hr = 0.0;
                for (int k = 0; k < 4; ++k) max_hr = std::max(max_hr, dg.hard_ratios[k]);
                if (is_coop && step >= 256) {
                    if (max_hr > 0.95) collapse_streak++;
                    else collapse_streak = 0;
                    max_collapse_streak = std::max(max_collapse_streak, collapse_streak);
                }

                printf("[%s] step=%4d/%d obj=%.4f e=[%.4f,%.4f,%.4f,%.4f] lam=%.4f cS=%.4f cH=%.4f d=[%.2f,%.2f,%.2f,%.2f] sh=%.4f gn=%.2f dt=%.1fs\n",
                       arm.name.c_str(), step, steps, dg.obj,
                       dg.exit_bits[0], dg.exit_bits[1], dg.exit_bits[2], dg.exit_bits[3],
                       lam, dg.soft_cost, dg.hard_cost,
                       dg.hard_ratios[0], dg.hard_ratios[1], dg.hard_ratios[2], dg.hard_ratios[3],
                       dg.hard_ell - dg.soft_ell, gnorm, dt);
                fflush(stdout);

                char buf[1024];
                snprintf(buf, sizeof(buf),
                    "{\"step\": %d, \"u\": %.5f, \"tau\": %.5f, \"eta\": %.5f, \"lam\": %.6f, "
                    "\"obj\": %.6f, \"exit_bits\": [%.6f, %.6f, %.6f, %.6f], "
                    "\"soft_cost\": %.6f, \"hard_cost\": %.6f, \"soft_ell\": %.6f, \"hard_ell\": %.6f, "
                    "\"hard_ratios\": [%.6f, %.6f, %.6f, %.6f], \"grad_norm\": %.6f, \"elapsed_s\": %.3f}",
                    step, u_w, tau, eta, lam, dg.obj,
                    dg.exit_bits[0], dg.exit_bits[1], dg.exit_bits[2], dg.exit_bits[3],
                    dg.soft_cost, dg.hard_cost, dg.soft_ell, dg.hard_ell,
                    dg.hard_ratios[0], dg.hard_ratios[1], dg.hard_ratios[2], dg.hard_ratios[3],
                    gnorm, dt);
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
        lf << "  \"arm\": \"" << arm.name << "\",\n";
        lf << "  \"use_planb\": " << (arm.use_planb ? "true" : "false") << ",\n";
        lf << "  \"use_coop_1stage\": " << (arm.use_coop_1stage ? "true" : "false") << ",\n";
        lf << "  \"use_asym_ffn\": " << (arm.use_asym_ffn ? "true" : "false") << ",\n";
        lf << "  \"seed\": " << seed << ",\n";
        lf << "  \"steps\": " << steps << ",\n";
        lf << "  \"total_steps_from_scratch\": " << (4096 + steps) << ",\n";
        lf << "  \"unique_tokens\": " << (int64_t)steps * M << ",\n";
        lf << "  \"cumulative_tokens\": " << (int64_t)(4096 + steps) * M << ",\n";
        lf << "  \"r3_ref_flops_train\": " << std::fixed << r3_ref << ",\n";
        lf << "  \"elapsed_s\": " << total_s << ",\n";
        lf << "  \"tok_per_s\": " << tok_s << ",\n";
        lf << "  \"final_lam\": " << lam << ",\n";
        lf << "  \"max_collapse_streak\": " << max_collapse_streak << ",\n";
        lf << "  \"final_obj\": " << last_dg.obj << ",\n";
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

    if (cmd == "--extract" || cmd == "--eval-mj") {
        ArmConfig arm = parse_arm(argv[2]);
        VocabBytes vb = load_vocab_bytes(argv[3]);
        std::string w_p = argv[4], pe_p = argv[5], split_p = argv[6];

        StreamData sd = load_stream(split_p);
        size_t N_tok = sd.tokens.size();
        size_t n_docs = sd.offsets.size() - 1;

        std::vector<float> h_w, h_pe;
        read_bin(w_p, h_w, TOTAL_PARAMS);
        read_bin(pe_p, h_pe, (size_t)L_MAX * D);

        struct ChunkSpec { size_t doc_id, doc_start, chunk_start; int len; };
        std::vector<ChunkSpec> chunks;
        chunks.reserve(n_docs * 2);
        for (size_t d = 0; d < n_docs; ++d) {
            size_t s0 = sd.offsets[d], s1 = sd.offsets[d + 1];
            for (size_t c = s0; c < s1; c += L_MAX) {
                int clen = (int)std::min((size_t)L_MAX, s1 - c);
                chunks.push_back({d, s0, c, clen});
            }
        }

        const int BATCH = 8;
        PlanBCEngine eng;
        eng.alloc(BATCH, L_MAX, arm);
        CUDA_CHECK(cudaMemcpy(eng.d_params, h_w.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eng.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        if (cmd == "--extract") {
            std::string p_l4 = argv[7], p_h1 = argv[8], p_sc = argv[9], p_ent = argv[10], p_rows = argv[11], p_scoop = argv[12];
            std::vector<double> out_l4(N_tok * 4, 0.0);
            std::vector<float> out_h1(N_tok * D, 0.0f);
            std::vector<float> out_sc(N_tok * 10, 0.0f);
            std::vector<double> out_ent(N_tok, 0.0);
            std::vector<int32_t> out_rows(N_tok * 4, 0);
            std::vector<float> out_scoop(N_tok * 4, 0.0f);

            std::vector<double> b_l4((size_t)BATCH * L_MAX * 4), b_ent((size_t)BATCH * L_MAX);
            std::vector<float> b_h1((size_t)BATCH * L_MAX * D);
            std::vector<float> b_maxp((size_t)BATCH * L_MAX), b_marg((size_t)BATCH * L_MAX), b_del1((size_t)BATCH * L_MAX);
            std::vector<float> b_hpara((size_t)BATCH * L_MAX), b_hsent((size_t)BATCH * L_MAX);
            std::vector<float> b_dmp((size_t)BATCH * L_MAX), b_ew2((size_t)BATCH * L_MAX), b_mw2((size_t)BATCH * L_MAX);
            std::vector<float> b_scoop((size_t)BATCH * L_MAX * 4);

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
                BoundaryHost bh;
                compute_boundaries_host(vb, hx, hseg, B_cur, L_MAX, bh);
                eng.upload_batch(hx, hy, hseg, hpos, bh, B_cur, L_MAX);
                eng.forward(B_cur, L_MAX, true);

                eval_logits_stats_kernel<<<4 * M, 256>>>(
                    eng.d_logits, eng.d_y, eng.d_eval_losses4, eng.d_eval_ent1,
                    eng.d_eval_maxp1, eng.d_eval_margin1, M);
                l2_diff_kernel<<<M, 256>>>(eng.d_exit_state[0], eng.d_h0_state, eng.d_eval_delta1, M);

                CUDA_CHECK(cudaMemcpy(b_l4.data(), eng.d_eval_losses4, (size_t)M * 4 * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_ent.data(), eng.d_eval_ent1, (size_t)M * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_h1.data(), eng.d_exit_state[0], (size_t)M * D * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_maxp.data(), eng.d_eval_maxp1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_marg.data(), eng.d_eval_margin1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_del1.data(), eng.d_eval_delta1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_hpara.data(), eng.d_eval_hpara, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_hsent.data(), eng.d_eval_hsent, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_dmp.data(), eng.d_eval_dmparent, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_ew2.data(), eng.d_eval_entw2, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b_mw2.data(), eng.d_eval_maxw2, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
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
                        out_sc[g * 10 + 0] = (float)b_ent[m];
                        out_sc[g * 10 + 1] = b_maxp[m];
                        out_sc[g * 10 + 2] = b_marg[m];
                        out_sc[g * 10 + 3] = log1pf((float)t);
                        out_sc[g * 10 + 4] = b_del1[m];
                        out_sc[g * 10 + 5] = b_hpara[m];
                        out_sc[g * 10 + 6] = b_hsent[m];
                        out_sc[g * 10 + 7] = b_dmp[m];
                        out_sc[g * 10 + 8] = b_ew2[m];
                        out_sc[g * 10 + 9] = b_mw2[m];
                        out_rows[g * 4 + 0] = t + 1;
                        out_rows[g * 4 + 1] = bh.para_id[m] - bh.para_first[m] + 1;
                        out_rows[g * 4 + 2] = bh.sent_id[m] - bh.sent_first[m] + 1;
                        out_rows[g * 4 + 3] = bh.n_sent_open[m];
                    }
                }
            }
            write_bin(p_l4, out_l4.data(), out_l4.size());
            write_bin(p_h1, out_h1.data(), out_h1.size());
            write_bin(p_sc, out_sc.data(), out_sc.size());
            write_bin(p_ent, out_ent.data(), out_ent.size());
            write_bin(p_rows, out_rows.data(), out_rows.size());
            write_bin(p_scoop, out_scoop.data(), out_scoop.size());
            return 0;
        } else {
            std::string p_dep = argv[7], p_m = argv[8], p_j = argv[9];
            std::vector<uint8_t> depths;
            read_bin(p_dep, depths, N_tok);
            std::vector<double> out_m(N_tok, 0.0), out_j(N_tok, 0.0);
            std::vector<double> b_l4((size_t)BATCH * L_MAX * 4);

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
                BoundaryHost bh;
                compute_boundaries_host(vb, hx, hseg, B_cur, L_MAX, bh);
                eng.upload_batch(hx, hy, hseg, hpos, bh, B_cur, L_MAX);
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
