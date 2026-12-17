// Natural-072: Tesla P40 C++20/CUDA + cuBLAS Feature Extractor & True Variable-Depth KV Carry-Over Evaluator for Model R3
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 extract_r3_p40.cu -lcublas -o extract_r3_p40

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr int D = 256;
static constexpr int V = 4096;
static constexpr int L_MAX = 512;
static constexpr int H = 4;
static constexpr int HD = D / H;
static constexpr int FFN = 4 * D;
static constexpr int N_BOT = 1;
static constexpr int N_UP = 2;
static constexpr int N_LOOP = 4;
static constexpr int N_BLK = N_BOT + N_UP; // 3
static constexpr int TOTAL_PARAMS = 3412480;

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

struct BlockPtrs {
    float *ln_w, *ln_b;
    float *q_w, *k_w, *v_w, *o_w;
    float *ff_ln_w, *ff_ln_b;
    float *ff1_w, *ff2_w;
};

struct ModelPtrs {
    float *step_emb;
    float *emb_w;
    BlockPtrs blk[N_BLK];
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

struct Top2 { float v1; float v2; };

__device__ __forceinline__ Top2 merge_top2(Top2 a, Top2 b) {
    Top2 r;
    if (a.v1 >= b.v1) { r.v1 = a.v1; r.v2 = fmaxf(a.v2, b.v1); }
    else              { r.v1 = b.v1; r.v2 = fmaxf(b.v2, a.v1); }
    return r;
}

__device__ __forceinline__ Top2 warp_reduce_top2(Top2 val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        Top2 other;
        other.v1 = __shfl_down_sync(0xffffffff, val.v1, offset);
        other.v2 = __shfl_down_sync(0xffffffff, val.v2, offset);
        val = merge_top2(val, other);
    }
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

__global__ void add_step_emb_fwd_kernel(
    const float *__restrict__ z, const float *__restrict__ step_emb_k,
    float *__restrict__ out, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    out[idx] = z[idx] + step_emb_k[idx % D];
}

__global__ void layernorm_fwd_kernel(
    const float *__restrict__ x, const float *__restrict__ w,
    const float *__restrict__ b, float *__restrict__ y, int M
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

    y[m * D + d] = (diff * rstd) * w[d] + b[d];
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

// Masked split_heads update for KV carry-over: only overwrite positions with depths[t] > k_loop
__global__ void split_heads_masked_update_kernel(
    const float *__restrict__ in,
    float *__restrict__ kv_cache,
    const uint8_t *__restrict__ depths,
    int k_loop,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int d = idx % HD;
    int rem = idx / HD;
    int h = rem % H;
    int t = rem / H;
    if ((int)depths[t] > k_loop) {
        kv_cache[(h * T + t) * HD + d] = in[idx];
    }
}

// Masked state update for variable-depth: z_out[t] = (depths[t] > k_loop) ? z_new[t] : z_prev[t]
__global__ void state_masked_select_kernel(
    const float *__restrict__ z_new,
    const float *__restrict__ z_prev,
    const uint8_t *__restrict__ depths,
    float *__restrict__ z_out,
    int k_loop,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    z_out[idx] = ((int)depths[t] > k_loop) ? z_new[idx] : z_prev[idx];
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

__global__ void masked_softmax_fwd_kernel(const float *__restrict__ S, const int *__restrict__ seg, float *__restrict__ P, int B, int T) {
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
        if (s <= t && seg[b * T + s] == seg_t) local_max = fmaxf(local_max, S_row[s]);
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
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float inv_sum = 1.0f / smem[0];
    for (int s = tid; s < T; s += blockDim.x) P_row[s] *= inv_sum;
}

__global__ void add_kernel(const float *a, const float *b, float *c, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) c[i] = a[i] + b[i];
}

__global__ void gelu_fwd_kernel(const float *x, float *y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

__global__ void f32_to_f16_kernel(const float *in, uint16_t *out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        __half h = __float2half_rn(in[i]);
        out[i] = *reinterpret_cast<uint16_t*>(&h);
    }
}

__global__ void delta1_kernel(const float *__restrict__ h0, const float *__restrict__ h1, float *__restrict__ out_delta1, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int d = threadIdx.x;
    float a = h1[m * D + d];
    float b = h0[m * D + d];
    float diff = a - b;
    double sq_diff = (double)diff * (double)diff;
    double sq_h1 = (double)a * (double)a;

    __shared__ double sd1[8], sd2[8];
    double w1 = warp_reduce_sum_d(sq_diff);
    double w2 = warp_reduce_sum_d(sq_h1);
    int lane = d & 31;
    int wid = d >> 5;
    if (lane == 0) { sd1[wid] = w1; sd2[wid] = w2; }
    __syncthreads();
    if (wid == 0) {
        double v1 = (lane < 8) ? sd1[lane] : 0.0;
        double v2 = (lane < 8) ? sd2[lane] : 0.0;
        v1 = warp_reduce_sum_d(v1);
        v2 = warp_reduce_sum_d(v2);
        if (lane == 0) out_delta1[m] = (float)(sqrt(v1) / (sqrt(v2) + 1e-6));
    }
}

__global__ void ce_extract_kernel(
    const float *__restrict__ logits, const int *__restrict__ target,
    double *__restrict__ out_loss_bits, double *__restrict__ out_ent_bits,
    float *__restrict__ out_max_p1, float *__restrict__ out_margin_p1, int M
) {
    int row = blockIdx.x;
    int k = row / M;
    int m = row % M;
    const float *row_ptr = logits + (size_t)row * V;
    int y = target[m];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    Top2 t2{-1e30f, -1e30f};
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_ptr[v];
        if (val >= t2.v1)      { t2.v2 = t2.v1; t2.v1 = val; }
        else if (val > t2.v2)  { t2.v2 = val; }
    }
    __shared__ float s_v1[8], s_v2[8];
    Top2 wt = warp_reduce_top2(t2);
    if (lane == 0) { s_v1[wid] = wt.v1; s_v2[wid] = wt.v2; }
    __syncthreads();
    if (wid == 0) {
        Top2 b = (lane < 8) ? Top2{s_v1[lane], s_v2[lane]} : Top2{-1e30f, -1e30f};
        b = warp_reduce_top2(b);
        if (lane == 0) { s_v1[0] = b.v1; s_v2[0] = b.v2; }
    }
    __syncthreads();
    float max1 = s_v1[0];
    float max2 = s_v2[0];

    double lsum = 0.0;
    for (int v = tid; v < V; v += blockDim.x) lsum += exp((double)row_ptr[v] - (double)max1);
    __shared__ double dsmem[8];
    double ws = warp_reduce_sum_d(lsum);
    if (lane == 0) dsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double val = (lane < 8) ? dsmem[lane] : 0.0;
        val = warp_reduce_sum_d(val);
        if (lane == 0) dsmem[0] = val;
    }
    __syncthreads();
    double sum_e = dsmem[0];
    __syncthreads();
    double log_sum_e = log(sum_e);
    const double inv_ln2 = 1.44269504088896340736;

    if (tid == 0) {
        double lp_y = (double)row_ptr[y] - (double)max1 - log_sum_e;
        out_loss_bits[m * 4 + k] = -lp_y * inv_ln2;
        if (k == 0) {
            double p1 = 1.0 / sum_e;
            double p2 = exp((double)max2 - (double)max1) / sum_e;
            out_max_p1[m] = (float)p1;
            out_margin_p1[m] = (float)(p1 - p2);
        }
    }
    if (k == 0) {
        double lent = 0.0;
        for (int v = tid; v < V; v += blockDim.x) {
            double lp = (double)row_ptr[v] - (double)max1 - log_sum_e;
            double p = exp(lp);
            lent -= p * lp;
        }
        double we = warp_reduce_sum_d(lent);
        if (lane == 0) dsmem[wid] = we;
        __syncthreads();
        if (wid == 0) {
            double val = (lane < 8) ? dsmem[lane] : 0.0;
            val = warp_reduce_sum_d(val);
            if (lane == 0) out_ent_bits[m] = val * inv_ln2;
        }
    }
}

// Single-exit CE (bits) for variable-depth carry-over evaluation
__global__ void ce_single_bits_kernel(
    const float *__restrict__ logits,
    const int *__restrict__ target,
    double *__restrict__ out_loss_bits,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float *row_ptr = logits + (size_t)m * V;
    int y = target[m];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) lmax = fmaxf(lmax, row_ptr[v]);
    __shared__ float smem[8];
    float wm = warp_reduce_max(lmax);
    if (lane == 0) smem[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < 8) ? smem[lane] : -1e30f;
        val = warp_reduce_max(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float max_val = smem[0];

    double lsum = 0.0;
    for (int v = tid; v < V; v += blockDim.x) lsum += exp((double)row_ptr[v] - (double)max_val);
    __shared__ double dsmem[8];
    double ws = warp_reduce_sum_d(lsum);
    if (lane == 0) dsmem[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        double val = (lane < 8) ? dsmem[lane] : 0.0;
        val = warp_reduce_sum_d(val);
        if (lane == 0) dsmem[0] = val;
    }
    __syncthreads();
    if (tid == 0) {
        const double inv_ln2 = 1.44269504088896340736;
        double lp_y = (double)row_ptr[y] - (double)max_val - log(dsmem[0]);
        out_loss_bits[m] = -lp_y * inv_ln2;
    }
}

static void linear_fwd(cublasHandle_t handle, const float *X, const float *W, float *Y, int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, X, K, &beta, Y, N));
}

struct Extractor {
    cublasHandle_t cublas;
    float *d_params, *d_pe;
    ModelPtrs W;

    int *d_x, *d_y, *d_seg, *d_pos;
    uint8_t *d_depths;
    float *d_K[N_BLK], *d_V[N_BLK];
    float *d_z_bot, *d_z_prev, *d_h0, *d_h1;
    float *d_tmp_MD1, *d_tmp_MD2, *d_tmp_MD3, *d_tmp_h, *d_tmp_y, *d_tmp_Q, *d_tmp_A;
    float *d_tmp_MFFN1, *d_tmp_MFFN2, *d_tmp_S, *d_tmp_P;
    float *d_logits;

    uint16_t *d_h1_f16;
    double *d_chunk_loss, *d_chunk_ent;
    float *d_chunk_maxp, *d_chunk_margin, *d_chunk_delta1;

    void alloc(int max_T) {
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUDA_CHECK(cudaMalloc(&d_params, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pe, (size_t)L_MAX * D * sizeof(float)));
        W = map_params(d_params);

        size_t sz_MD = (size_t)max_T * D * sizeof(float);
        size_t sz_MFFN = (size_t)max_T * FFN * sizeof(float);
        size_t sz_P = (size_t)H * max_T * max_T * sizeof(float);

        CUDA_CHECK(cudaMalloc(&d_x, max_T * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_y, max_T * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_seg, max_T * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos, max_T * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_depths, max_T * sizeof(uint8_t)));

        for (int i = 0; i < N_BLK; ++i) {
            CUDA_CHECK(cudaMalloc(&d_K[i], sz_MD));
            CUDA_CHECK(cudaMalloc(&d_V[i], sz_MD));
        }
        CUDA_CHECK(cudaMalloc(&d_z_bot, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_z_prev, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_h0, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_h1, sz_MD));

        CUDA_CHECK(cudaMalloc(&d_tmp_MD1, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MD2, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MD3, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_h, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_y, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_Q, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_A, sz_MD));
        CUDA_CHECK(cudaMalloc(&d_tmp_MFFN1, sz_MFFN));
        CUDA_CHECK(cudaMalloc(&d_tmp_MFFN2, sz_MFFN));
        CUDA_CHECK(cudaMalloc(&d_tmp_S, sz_P));
        CUDA_CHECK(cudaMalloc(&d_tmp_P, sz_P));
        CUDA_CHECK(cudaMalloc(&d_logits, (size_t)N_LOOP * max_T * V * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_h1_f16, (size_t)max_T * D * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_chunk_loss, (size_t)max_T * 4 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_chunk_ent, (size_t)max_T * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_chunk_maxp, (size_t)max_T * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_chunk_margin, (size_t)max_T * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_chunk_delta1, (size_t)max_T * sizeof(float)));
    }

    // Standard R3 block forward (always computes fresh Q, K, V)
    void block_fwd(int blk_id, const float *z_in, float *z_out, int T) {
        BlockPtrs &bp = W.blk[blk_id];
        int n_MD = T * D;
        int g_MD = (n_MD + 255) / 256;

        layernorm_fwd_kernel<<<T, 256>>>(z_in, bp.ln_w, bp.ln_b, d_tmp_h, T);
        linear_fwd(cublas, d_tmp_h, bp.q_w, d_tmp_MD1, T, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_Q, 1, T);

        linear_fwd(cublas, d_tmp_h, bp.k_w, d_tmp_MD1, T, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_K[blk_id], 1, T);
        linear_fwd(cublas, d_tmp_h, bp.v_w, d_tmp_MD1, T, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_V[blk_id], 1, T);

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &scale,
            d_K[blk_id], HD, (long long)T * HD,
            d_tmp_Q,     HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, H));

        masked_softmax_fwd_kernel<<<H * T, 256>>>(d_tmp_S, d_seg, d_tmp_P, 1, T);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HD, T, T, &one,
            d_V[blk_id], HD, (long long)T * HD,
            d_tmp_P,     T,  (long long)T * T,
            &zero, d_tmp_A, HD, (long long)T * HD, H));

        merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, d_tmp_MD1, 1, T);
        linear_fwd(cublas, d_tmp_MD1, bp.o_w, d_tmp_h, T, D, D);
        add_kernel<<<g_MD, 256>>>(z_in, d_tmp_h, d_tmp_y, n_MD);

        layernorm_fwd_kernel<<<T, 256>>>(d_tmp_y, bp.ff_ln_w, bp.ff_ln_b, d_tmp_h, T);
        linear_fwd(cublas, d_tmp_h, bp.ff1_w, d_tmp_MFFN1, T, FFN, D);
        int n_MFFN = T * FFN;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(d_tmp_MFFN1, d_tmp_MFFN2, n_MFFN);
        linear_fwd(cublas, d_tmp_MFFN2, bp.ff2_w, d_tmp_MD1, T, D, FFN);
        add_kernel<<<g_MD, 256>>>(d_tmp_y, d_tmp_MD1, z_out, n_MD);
    }

    // Variable-depth R3 block forward with KV carry-over for early-exited tokens (depths[t] <= k_loop)
    void block_fwd_carryover(int blk_id, const float *z_in, float *z_out, int T, int k_loop) {
        BlockPtrs &bp = W.blk[blk_id];
        int n_MD = T * D;
        int g_MD = (n_MD + 255) / 256;

        layernorm_fwd_kernel<<<T, 256>>>(z_in, bp.ln_w, bp.ln_b, d_tmp_h, T);
        linear_fwd(cublas, d_tmp_h, bp.q_w, d_tmp_MD1, T, D, D);
        split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_tmp_Q, 1, T);

        linear_fwd(cublas, d_tmp_h, bp.k_w, d_tmp_MD1, T, D, D);
        if (k_loop == 0) {
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_K[blk_id], 1, T);
        } else {
            split_heads_masked_update_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_K[blk_id], d_depths, k_loop, T);
        }

        linear_fwd(cublas, d_tmp_h, bp.v_w, d_tmp_MD1, T, D, D);
        if (k_loop == 0) {
            split_heads_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_V[blk_id], 1, T);
        } else {
            split_heads_masked_update_kernel<<<g_MD, 256>>>(d_tmp_MD1, d_V[blk_id], d_depths, k_loop, T);
        }

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &scale,
            d_K[blk_id], HD, (long long)T * HD,
            d_tmp_Q,     HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, H));

        masked_softmax_fwd_kernel<<<H * T, 256>>>(d_tmp_S, d_seg, d_tmp_P, 1, T);

        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HD, T, T, &one,
            d_V[blk_id], HD, (long long)T * HD,
            d_tmp_P,     T,  (long long)T * T,
            &zero, d_tmp_A, HD, (long long)T * HD, H));

        merge_heads_kernel<<<g_MD, 256>>>(d_tmp_A, d_tmp_MD1, 1, T);
        linear_fwd(cublas, d_tmp_MD1, bp.o_w, d_tmp_h, T, D, D);
        add_kernel<<<g_MD, 256>>>(z_in, d_tmp_h, d_tmp_y, n_MD);

        layernorm_fwd_kernel<<<T, 256>>>(d_tmp_y, bp.ff_ln_w, bp.ff_ln_b, d_tmp_h, T);
        linear_fwd(cublas, d_tmp_h, bp.ff1_w, d_tmp_MFFN1, T, FFN, D);
        int n_MFFN = T * FFN;
        gelu_fwd_kernel<<<(n_MFFN + 255) / 256, 256>>>(d_tmp_MFFN1, d_tmp_MFFN2, n_MFFN);
        linear_fwd(cublas, d_tmp_MFFN2, bp.ff2_w, d_tmp_MD1, T, D, FFN);
        add_kernel<<<g_MD, 256>>>(d_tmp_y, d_tmp_MD1, z_out, n_MD);
    }

    void forward_and_extract(int T) {
        int n_MD = T * D;
        int g_MD = (n_MD + 255) / 256;

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, T);
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;

        for (int i = 0; i < N_BOT; ++i) {
            block_fwd(i, cur_z, nxt_z, T);
            std::swap(cur_z, nxt_z);
        }
        CUDA_CHECK(cudaMemcpy(d_z_bot, cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
        layernorm_fwd_kernel<<<T, 256>>>(d_z_bot, W.out_w, W.out_b, d_h0, T);

        for (int k = 0; k < N_LOOP; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(cur_z, W.step_emb + k * D, nxt_z, T);
            std::swap(cur_z, nxt_z);
            for (int u = 0; u < N_UP; ++u) {
                block_fwd(N_BOT + u, cur_z, nxt_z, T);
                std::swap(cur_z, nxt_z);
            }
            float *state_dst = (k == 0) ? d_h1 : d_tmp_h;
            layernorm_fwd_kernel<<<T, 256>>>(cur_z, W.out_w, W.out_b, state_dst, T);
            linear_fwd(cublas, state_dst, W.emb_w, d_logits + (size_t)k * T * V, T, V, D);
        }

        f32_to_f16_kernel<<<g_MD, 256>>>(d_h1, d_h1_f16, n_MD);
        delta1_kernel<<<T, 256>>>(d_h0, d_h1, d_chunk_delta1, T);
        ce_extract_kernel<<<4 * T, 256>>>(
            d_logits, d_y, d_chunk_loss, d_chunk_ent, d_chunk_maxp, d_chunk_margin, T);
    }

    void forward_var_depth_eval(int T) {
        int n_MD = T * D;
        int g_MD = (n_MD + 255) / 256;

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, T);
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;

        for (int i = 0; i < N_BOT; ++i) {
            block_fwd(i, cur_z, nxt_z, T);
            std::swap(cur_z, nxt_z);
        }

        for (int k = 0; k < N_LOOP; ++k) {
            CUDA_CHECK(cudaMemcpy(d_z_prev, cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(cur_z, W.step_emb + k * D, nxt_z, T);
            std::swap(cur_z, nxt_z);
            for (int u = 0; u < N_UP; ++u) {
                block_fwd_carryover(N_BOT + u, cur_z, nxt_z, T, k);
                std::swap(cur_z, nxt_z);
            }
            state_masked_select_kernel<<<g_MD, 256>>>(cur_z, d_z_prev, d_depths, nxt_z, k, T);
            std::swap(cur_z, nxt_z);
        }

        layernorm_fwd_kernel<<<T, 256>>>(cur_z, W.out_w, W.out_b, d_tmp_h, T);
        linear_fwd(cublas, d_tmp_h, W.emb_w, d_logits, T, V, D);
        ce_single_bits_kernel<<<T, 256>>>(d_logits, d_y, d_chunk_loss, T);
    }
};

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

static void make_chunk(
    const StreamData &sd, int64_t start, int T,
    std::vector<int> &hx, std::vector<int> &hy, std::vector<int> &hseg, std::vector<int> &hpos
) {
    hx.resize(T); hy.resize(T); hseg.resize(T); hpos.resize(T);
    for (int c = 0; c < T; ++c) {
        int64_t t = start + c;
        auto it = std::upper_bound(sd.offsets.begin(), sd.offsets.end(), (uint32_t)t);
        int seg = (int)(it - sd.offsets.begin()) - 1;
        int64_t begins = (int64_t)sd.offsets[seg];
        hx[c] = (t == begins) ? 0 : (int)sd.tokens[t - 1];
        hy[c] = (int)sd.tokens[t];
        hseg[c] = seg;
        int64_t anchor = std::max(begins, start);
        hpos[c] = (int)(t - anchor);
    }
}

static void load_bin_f32(const std::string &path, std::vector<float> &buf, size_t expected) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = f.tellg();
    if (sz != expected * sizeof(float)) {
        fprintf(stderr, "Size mismatch in %s: %zu != %zu\n", path.c_str(), sz, expected * sizeof(float));
        exit(1);
    }
    f.seekg(0);
    buf.resize(expected);
    f.read((char*)buf.data(), sz);
}

static void load_bin_u8(const std::string &path, std::vector<uint8_t> &buf, size_t expected) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = f.tellg();
    if (sz != expected) {
        fprintf(stderr, "Size mismatch in %s: %zu != %zu\n", path.c_str(), sz, expected);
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

int main(int argc, char **argv) {
    if (argc >= 2 && std::string(argv[1]) == "--eval-var-depth") {
        if (argc != 7) {
            fprintf(stderr, "Usage: %s --eval-var-depth <weights.bin> <pe.bin> <split_prefix> <depths.u8> <out_losses.f64>\n", argv[0]);
            return 1;
        }
        std::string w_p = argv[2], pe_p = argv[3], split_pfx = argv[4], depths_p = argv[5], out_loss_p = argv[6];
        if (split_pfx.find("sealed_test") != std::string::npos) {
            fprintf(stderr, "FORBIDDEN: sealed_test access blocked!\n");
            return 2;
        }

        std::vector<float> h_params, h_pe;
        load_bin_f32(w_p, h_params, TOTAL_PARAMS);
        load_bin_f32(pe_p, h_pe, L_MAX * D);
        StreamData sd = load_stream(split_pfx);
        size_t total_toks = sd.tokens.size();
        std::vector<uint8_t> all_depths;
        load_bin_u8(depths_p, all_depths, total_toks);

        Extractor ex;
        ex.alloc(L_MAX);
        CUDA_CHECK(cudaMemcpy(ex.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ex.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<double> all_losses(total_toks);
        std::vector<int> hx, hy, hseg, hpos;
        size_t cursor = 0;
        int n_docs = (int)sd.offsets.size() - 1;
        auto t0 = std::chrono::steady_clock::now();

        for (int doc = 0; doc < n_docs; ++doc) {
            int64_t start = sd.offsets[doc];
            int64_t end = sd.offsets[doc + 1];
            for (int64_t i = start; i < end; i += L_MAX) {
                int width = (int)std::min<int64_t>(L_MAX, end - i);
                make_chunk(sd, i, width, hx, hy, hseg, hpos);
                CUDA_CHECK(cudaMemcpy(ex.d_x,   hx.data(),   width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ex.d_y,   hy.data(),   width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ex.d_seg, hseg.data(), width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ex.d_pos, hpos.data(), width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ex.d_depths, all_depths.data() + cursor, width * sizeof(uint8_t), cudaMemcpyHostToDevice));

                ex.forward_var_depth_eval(width);
                CUDA_CHECK(cudaMemcpy(all_losses.data() + cursor, ex.d_chunk_loss, (size_t)width * sizeof(double), cudaMemcpyDeviceToHost));
                cursor += width;
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (cursor != total_toks) {
            fprintf(stderr, "Var-depth cursor mismatch: %zu != %zu\n", cursor, total_toks);
            return 1;
        }
        fprintf(stderr, "[VAR-DEPTH-R3] Evaluated %zu positions (%d docs) in %.3fs (%.1f tok/s)\n",
                total_toks, n_docs, sec, total_toks / sec);
        save_bin(out_loss_p, all_losses.data(), all_losses.size() * sizeof(double));
        return 0;
    }

    if (argc != 5) {
        fprintf(stderr, "Usage:\n"
            "  %s <weights.bin> <pe.bin> <split_prefix> <out_prefix>\n"
            "  %s --eval-var-depth <weights.bin> <pe.bin> <split_prefix> <depths.u8> <out_losses.f64>\n",
            argv[0], argv[0]);
        return 1;
    }
    std::string w_p = argv[1], pe_p = argv[2], split_pfx = argv[3], out_pfx = argv[4];
    if (split_pfx.find("sealed_test") != std::string::npos) {
        fprintf(stderr, "FORBIDDEN: sealed_test access blocked!\n");
        return 2;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[EXTRACT-R3] GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    std::vector<float> h_params, h_pe;
    load_bin_f32(w_p, h_params, TOTAL_PARAMS);
    load_bin_f32(pe_p, h_pe, L_MAX * D);
    StreamData sd = load_stream(split_pfx);

    Extractor ex;
    ex.alloc(L_MAX);
    CUDA_CHECK(cudaMemcpy(ex.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ex.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

    size_t total_toks = sd.tokens.size();
    std::vector<uint16_t> all_h1(total_toks * D);
    std::vector<float> all_scalars(total_toks * 5);
    std::vector<double> all_losses(total_toks * 4);
    std::vector<double> all_ent(total_toks);
    std::vector<int32_t> all_lens(total_toks);

    std::vector<double> buf_loss(L_MAX * 4), buf_ent(L_MAX);
    std::vector<float> buf_maxp(L_MAX), buf_margin(L_MAX), buf_delta1(L_MAX);
    std::vector<int> hx, hy, hseg, hpos;

    size_t cursor = 0;
    int n_docs = (int)sd.offsets.size() - 1;
    auto t0 = std::chrono::steady_clock::now();

    for (int doc = 0; doc < n_docs; ++doc) {
        int64_t start = sd.offsets[doc];
        int64_t end = sd.offsets[doc + 1];
        for (int64_t i = start; i < end; i += L_MAX) {
            int width = (int)std::min<int64_t>(L_MAX, end - i);
            make_chunk(sd, i, width, hx, hy, hseg, hpos);
            CUDA_CHECK(cudaMemcpy(ex.d_x,   hx.data(),   width * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ex.d_y,   hy.data(),   width * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ex.d_seg, hseg.data(), width * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ex.d_pos, hpos.data(), width * sizeof(int), cudaMemcpyHostToDevice));

            ex.forward_and_extract(width);

            CUDA_CHECK(cudaMemcpy(all_h1.data() + cursor * D, ex.d_h1_f16, (size_t)width * D * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf_loss.data(), ex.d_chunk_loss, (size_t)width * 4 * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf_ent.data(), ex.d_chunk_ent, (size_t)width * sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf_maxp.data(), ex.d_chunk_maxp, (size_t)width * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf_margin.data(), ex.d_chunk_margin, (size_t)width * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(buf_delta1.data(), ex.d_chunk_delta1, (size_t)width * sizeof(float), cudaMemcpyDeviceToHost));

            memcpy(all_losses.data() + cursor * 4, buf_loss.data(), (size_t)width * 4 * sizeof(double));
            memcpy(all_ent.data() + cursor, buf_ent.data(), (size_t)width * sizeof(double));
            for (int c = 0; c < width; ++c) {
                int len = c + 1;
                all_lens[cursor + c] = len;
                float *sc = all_scalars.data() + (cursor + c) * 5;
                sc[0] = (float)buf_ent[c];
                sc[1] = buf_maxp[c];
                sc[2] = buf_margin[c];
                sc[3] = logf(1.0f + (float)len);
                sc[4] = buf_delta1[c];
            }
            cursor += width;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (cursor != total_toks) {
        fprintf(stderr, "Cursor mismatch: %zu != %zu\n", cursor, total_toks);
        return 1;
    }
    fprintf(stderr, "[EXTRACT-R3] %s: %zu tokens (%d docs) in %.3fs (%.1f tok/s)\n",
            split_pfx.c_str(), total_toks, n_docs, sec, total_toks / sec);

    save_bin(out_pfx + "_h1.f16",      all_h1.data(),      all_h1.size() * sizeof(uint16_t));
    save_bin(out_pfx + "_scalars.f32", all_scalars.data(), all_scalars.size() * sizeof(float));
    save_bin(out_pfx + "_losses.f64",  all_losses.data(),  all_losses.size() * sizeof(double));
    save_bin(out_pfx + "_ent.f64",     all_ent.data(),     all_ent.size() * sizeof(double));
    save_bin(out_pfx + "_lens.i32",    all_lens.data(),    all_lens.size() * sizeof(int32_t));
    return 0;
}
