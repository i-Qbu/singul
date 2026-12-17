// Natural-072: Tesla P40 C++20/CUDA + cuBLAS Trainer & Dev Evaluator for Model R3
// Architecture: 1 bottom block + 2 shared recursive blocks (true self-attention recursion, fresh Q/K/V per loop)
//               x 1..4 loops + learnable step_emb[4, 256]
// Loss: Ramped 4-exit cross-entropy with weights [0.10, 0.15, 0.25, 0.50]
// Build: /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_61 train_r3_p40.cu -lcublas -o train_r3_p40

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
    // PyTorch Module.parameters() yields direct nn.Parameter (step_emb) before child modules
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
    int tok = x[m];
    int p = pos[m];
    out[idx] = emb[tok * D + d] + pe[p * D + d];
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
    int tok = x[m];
    atomicAdd(&d_emb[tok * D + d], dz[idx]);
}

__global__ void add_step_emb_fwd_kernel(
    const float *__restrict__ z,
    const float *__restrict__ step_emb_k,
    float *__restrict__ out,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int d = idx % D;
    out[idx] = z[idx] + step_emb_k[d];
}

__global__ void step_emb_bwd_kernel(
    const float *__restrict__ dz,
    float *__restrict__ d_step_emb_k,
    int M
) {
    int d = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int m = tid; m < M; m += blockDim.x) {
        acc += dz[m * D + d];
    }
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
    float xhat = diff * rstd;
    y[m * D + d] = xhat * w[d] + b[d];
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
    float acc_w = 0.0f;
    float acc_b = 0.0f;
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
        if (lane == 0) {
            dw[d] += a;
            db[d] += b;
        }
    }
}

__global__ void split_heads_kernel(
    const float *__restrict__ in,
    float *__restrict__ out,
    int B, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * D;
    if (idx >= total) return;
    int d = idx % HD;
    int rem = idx / HD;
    int h = rem % H;
    rem /= H;
    int t = rem % T;
    int b = rem / T;
    int out_idx = (((b * H + h) * T + t) * HD) + d;
    out[out_idx] = in[idx];
}

__global__ void merge_heads_kernel(
    const float *__restrict__ in,
    float *__restrict__ out,
    int B, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * D;
    if (idx >= total) return;
    int d = idx % HD;
    int rem = idx / HD;
    int h = rem % H;
    rem /= H;
    int t = rem % T;
    int b = rem / T;
    int in_idx = (((b * H + h) * T + t) * HD) + d;
    out[idx] = in[in_idx];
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
    for (int s = tid; s < T; s += blockDim.x) {
        local_dot += P_row[s] * dP_row[s];
    }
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

// Cross-Entropy + Softmax (Train) with ramped exit weights [0.10, 0.15, 0.25, 0.50]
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
    for (int v = tid; v < V; v += blockDim.x) {
        lmax = fmaxf(lmax, row_ptr[v]);
    }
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

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        lsum += expf(row_ptr[v] - max_val);
    }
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

__global__ void ce_eval_kernel(
    const float *__restrict__ logits,
    const int *__restrict__ target,
    double *__restrict__ out_loss_bits,
    double *__restrict__ out_ent_bits,
    int M
) {
    int row = blockIdx.x;
    int k = row / M;
    int m = row % M;
    const float *row_ptr = logits + (size_t)row * V;
    int y = target[m];
    int tid = threadIdx.x;

    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        lmax = fmaxf(lmax, row_ptr[v]);
    }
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

    double lsum = 0.0;
    for (int v = tid; v < V; v += blockDim.x) {
        lsum += exp((double)row_ptr[v] - (double)max_val);
    }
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
        double lp_y = (double)row_ptr[y] - (double)max_val - log_sum_e;
        out_loss_bits[m * 4 + k] = -lp_y * inv_ln2;
    }
    if (k == 0) {
        double lent = 0.0;
        for (int v = tid; v < V; v += blockDim.x) {
            double lp = (double)row_ptr[v] - (double)max_val - log_sum_e;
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
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float inv_bc1,
    float inv_bc2,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float gi = g[i] * clip_coef;
    float pi = p[i];
    pi *= (1.0f - lr * wd);
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p[i] = pi - lr * m_hat / (sqrtf(v_hat) + eps);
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
    float *K;          // (B, H, T, HD)  -- fresh per execution slot in R3!
    float *V;          // (B, H, T, HD)  -- fresh per execution slot in R3!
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
    float *d_pe; // (L_MAX, D)
    ModelPtrs W, dW;

    int *d_x, *d_y, *d_seg, *d_pos;

    // 9 block execution slots: 0 bottom, 1..8 shared (k=0..3, u=0..1 -> slot N_BOT + k*2 + u)
    BlockActs acts[N_SLOTS];

    // Output LN + states for 4 exits
    float *d_exit_z[N_LOOP];
    float *d_exit_mean[N_LOOP], *d_exit_rstd[N_LOOP];
    float *d_exit_state[N_LOOP];
    float *d_logits; // (4, M, V)

    // Scratch buffers
    float *d_tmp_MD1, *d_tmp_MD2, *d_tmp_MD3;
    float *d_tmp_MFFN;
    float *d_tmp_S;
    float *d_tmp_A;
    float *d_dz, *d_dy_buf;
    float *d_dQ, *d_dK, *d_dV;

    // Reduction buffers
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

        CUDA_CHECK(cudaMalloc(&d_x,   (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_y,   (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_seg, (size_t)max_M * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pos, (size_t)max_M * sizeof(int)));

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

    void block_fwd(int blk_id, int slot, const float *z_in, float *z_out, int B, int T) {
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

        float scale = 1.0f / sqrtf((float)HD);
        float zero = 0.0f, one = 1.0f;
        CUBLAS_CHECK(cublasSgemmStridedBatched(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, HD, &scale,
            ac.K, HD, (long long)T * HD,
            ac.Q, HD, (long long)T * HD,
            &zero, d_tmp_S, T, (long long)T * T, B * H));

        masked_softmax_fwd_kernel<<<B * H * T, 256>>>(d_tmp_S, d_seg, ac.P, B, T);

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

    void forward(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        emb_pe_fwd_kernel<<<g_MD, 256>>>(d_x, d_pos, W.emb_w, d_pe, d_tmp_MD2, M);
        float *cur_z = d_tmp_MD2;
        float *nxt_z = d_tmp_MD3;

        for (int i = 0; i < N_BOT; ++i) {
            block_fwd(i, i, cur_z, nxt_z, B, T);
            std::swap(cur_z, nxt_z);
        }

        for (int k = 0; k < N_LOOP; ++k) {
            add_step_emb_fwd_kernel<<<g_MD, 256>>>(cur_z, W.step_emb + k * D, nxt_z, M);
            std::swap(cur_z, nxt_z);
            for (int u = 0; u < N_UP; ++u) {
                block_fwd(N_BOT + u, N_BOT + k * N_UP + u, cur_z, nxt_z, B, T);
                std::swap(cur_z, nxt_z);
            }
            CUDA_CHECK(cudaMemcpy(d_exit_z[k], cur_z, (size_t)n_MD * sizeof(float), cudaMemcpyDeviceToDevice));
            layernorm_fwd_kernel<<<M, 256>>>(d_exit_z[k], W.out_w, W.out_b, d_exit_state[k], d_exit_mean[k], d_exit_rstd[k], M);
            linear_fwd(cublas, d_exit_state[k], W.emb_w, d_logits + (size_t)k * M * V, M, V, D);
        }
    }

    void block_bwd(int blk_id, int slot, int B, int T) {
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

        masked_softmax_bwd_kernel<<<B * H * T, 256>>>(ac.P, d_tmp_S, d_tmp_S, B, T);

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

    void backward(int B, int T) {
        int M = B * T;
        int n_MD = M * D;
        int g_MD = (n_MD + 255) / 256;

        CUDA_CHECK(cudaMemset(d_grads, 0, (size_t)TOTAL_PARAMS * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_dz, 0, (size_t)n_MD * sizeof(float)));

        for (int k = N_LOOP - 1; k >= 0; --k) {
            float *d_log_k = d_logits + (size_t)k * M * V;
            linear_bwd_dw(cublas, d_log_k, d_exit_state[k], dW.emb_w, M, V, D);
            linear_bwd_dx(cublas, d_log_k, W.emb_w, d_tmp_MD1, M, V, D, 0.0f);

            layernorm_bwd_dwdb_kernel<<<D, 256>>>(d_tmp_MD1, d_exit_z[k], d_exit_mean[k], d_exit_rstd[k], dW.out_w, dW.out_b, M);
            layernorm_bwd_dx_kernel<<<M, 256>>>(d_tmp_MD1, d_exit_z[k], W.out_w, d_exit_mean[k], d_exit_rstd[k], d_dz, M, 1);

            for (int u = N_UP - 1; u >= 0; --u) {
                block_bwd(N_BOT + u, N_BOT + k * N_UP + u, B, T);
            }
            step_emb_bwd_kernel<<<D, 256>>>(d_dz, dW.step_emb + k * D, M);
        }

        for (int i = N_BOT - 1; i >= 0; --i) {
            block_bwd(i, i, B, T);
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
            "  %s --parity <init_params.bin> <pe.bin> <train_prefix> <out_dir>\n"
            "  %s --train <init_params.bin> <pe.bin> <train_prefix> <steps> <out_weights.bin> <out_log.json>\n"
            "  %s --eval-dev <weights.bin> <pe.bin> <dev_prefix> <out_losses.bin> <out_entropy.bin> <out_lengths.bin>\n",
            argv[0], argv[0], argv[0]);
        return 1;
    }

    std::string mode = argv[1];
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[CUDA-R3] Device 0: %s (sm_%d%d, %.1f GB)\n",
            prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    if (mode == "--parity") {
        if (argc != 6) return 1;
        std::string init_p = argv[2], pe_p = argv[3], train_pfx = argv[4], out_dir = argv[5];
        std::vector<float> h_params, h_pe;
        load_bin_f32(init_p, h_params, TOTAL_PARAMS);
        load_bin_f32(pe_p, h_pe, L_MAX * D);
        StreamData sd = load_stream(train_pfx);

        Trainer tr;
        tr.alloc(8, 512);
        CUDA_CHECK(cudaMemcpy(tr.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> hx, hy, hseg, hpos;
        double losses_step1[4];
        double losses_all[3];

        for (int step = 1; step <= 3; ++step) {
            make_batch(sd, (int64_t)(step - 1) * 4096, 8, 512, hx, hy, hseg, hpos);
            CUDA_CHECK(cudaMemcpy(tr.d_x,   hx.data(),   4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_y,   hy.data(),   4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_seg, hseg.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_pos, hpos.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));

            tr.forward(8, 512);
            if (step == 1) {
                std::vector<float> logits_sample(4 * 64 * V);
                for (int k = 0; k < 4; ++k) {
                    CUDA_CHECK(cudaMemcpy(
                        logits_sample.data() + (size_t)k * 64 * V,
                        tr.d_logits + (size_t)k * 4096 * V,
                        (size_t)64 * V * sizeof(float), cudaMemcpyDeviceToHost));
                }
                save_bin(out_dir + "/cuda_logits_s1.bin", logits_sample.data(), logits_sample.size() * sizeof(float));
            }

            double el[4];
            tr.compute_loss(8, 512, el, true);
            if (step == 1) {
                for (int k = 0; k < 4; ++k) losses_step1[k] = el[k];
            }
            losses_all[step - 1] = weighted_loss(el);

            tr.backward(8, 512);
            if (step == 1) {
                std::vector<float> h_grads(TOTAL_PARAMS);
                CUDA_CHECK(cudaMemcpy(h_grads.data(), tr.d_grads, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
                save_bin(out_dir + "/cuda_grads_s1.bin", h_grads.data(), h_grads.size() * sizeof(float));
            }
            double gnorm = tr.adamw_update(step);
            fprintf(stderr, "[PARITY-R3] step %d wloss=%.8f (exits: %.6f %.6f %.6f %.6f) gnorm=%.6f\n",
                    step, losses_all[step - 1], el[0], el[1], el[2], el[3], gnorm);
        }

        std::vector<float> h_params_after(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_params_after.data(), tr.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        save_bin(out_dir + "/cuda_params_s3.bin", h_params_after.data(), h_params_after.size() * sizeof(float));

        FILE *jf = fopen((out_dir + "/cuda_parity.json").c_str(), "w");
        fprintf(jf, "{\"exit_losses_s1\":[%.12f,%.12f,%.12f,%.12f],\"step_losses\":[%.12f,%.12f,%.12f]}\n",
                losses_step1[0], losses_step1[1], losses_step1[2], losses_step1[3],
                losses_all[0], losses_all[1], losses_all[2]);
        fclose(jf);
        return 0;
    }

    if (mode == "--train") {
        if (argc != 8) return 1;
        std::string init_p = argv[2], pe_p = argv[3], train_pfx = argv[4];
        int steps = atoi(argv[5]);
        std::string out_w = argv[6], out_log = argv[7];

        std::vector<float> h_params, h_pe;
        load_bin_f32(init_p, h_params, TOTAL_PARAMS);
        load_bin_f32(pe_p, h_pe, L_MAX * D);
        StreamData sd = load_stream(train_pfx);
        if ((int64_t)sd.tokens.size() < (int64_t)steps * 4096) {
            fprintf(stderr, "Too few tokens: %zu < %lld\n", sd.tokens.size(), (long long)steps * 4096);
            return 1;
        }

        Trainer tr;
        tr.alloc(8, 512);
        CUDA_CHECK(cudaMemcpy(tr.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int> hx, hy, hseg, hpos;
        struct LogRow { int step; double elapsed; double loss; double e[4]; double tok_s; double gnorm; };
        std::vector<LogRow> logs;

        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();

        for (int i = 1; i <= steps; ++i) {
            make_batch(sd, (int64_t)(i - 1) * 4096, 8, 512, hx, hy, hseg, hpos);
            CUDA_CHECK(cudaMemcpy(tr.d_x,   hx.data(),   4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_y,   hy.data(),   4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_seg, hseg.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(tr.d_pos, hpos.data(), 4096 * sizeof(int), cudaMemcpyHostToDevice));

            tr.forward(8, 512);
            double el[4];
            tr.compute_loss(8, 512, el, true);
            double w_loss = weighted_loss(el);
            tr.backward(8, 512);
            double gnorm = tr.adamw_update(i);

            if (i == 1) {
                logs.push_back({0, 0.0, w_loss, {el[0], el[1], el[2], el[3]}, 0.0, gnorm});
                fprintf(stderr, "[TRAIN-R3] step    0 (init) wloss=%.6f [%.4f %.4f %.4f %.4f] gnorm=%.4f\n",
                        w_loss, el[0], el[1], el[2], el[3], gnorm);
            }
            if (i % 256 == 0 || i == steps) {
                CUDA_CHECK(cudaDeviceSynchronize());
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double tok_s = (double)i * 4096.0 / elapsed;
                logs.push_back({i, elapsed, w_loss, {el[0], el[1], el[2], el[3]}, tok_s, gnorm});
                fprintf(stderr, "[TRAIN-R3] step %4d/%d elapsed=%.2fs tok/s=%.1f wloss=%.6f [%.4f %.4f %.4f %.4f] gnorm=%.4f\n",
                        i, steps, elapsed, tok_s, w_loss, el[0], el[1], el[2], el[3], gnorm);
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double total_tok_s = (double)steps * 4096.0 / total_sec;
        fprintf(stderr, "[TRAIN-R3] DONE %d steps in %.2fs (%.1f tok/s)\n", steps, total_sec, total_tok_s);

        std::vector<float> h_final(TOTAL_PARAMS);
        CUDA_CHECK(cudaMemcpy(h_final.data(), tr.d_params, (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        save_bin(out_w, h_final.data(), h_final.size() * sizeof(float));

        FILE *jf = fopen(out_log.c_str(), "w");
        fprintf(jf, "{\n  \"gpu\": \"%s\",\n  \"params\": %d,\n  \"exit_weights\": [0.10, 0.15, 0.25, 0.50],\n  \"steps\": %d,\n  \"tokens\": %lld,\n  \"total_sec\": %.6f,\n  \"tok_s\": %.3f,\n  \"trace\": [\n",
                prop.name, TOTAL_PARAMS, steps, (long long)steps * 4096, total_sec, total_tok_s);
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

    if (mode == "--eval-dev") {
        if (argc != 8) return 1;
        std::string w_p = argv[2], pe_p = argv[3], dev_pfx = argv[4];
        std::string out_losses = argv[5], out_ent = argv[6], out_lens = argv[7];

        std::vector<float> h_params, h_pe;
        load_bin_f32(w_p, h_params, TOTAL_PARAMS);
        load_bin_f32(pe_p, h_pe, L_MAX * D);
        StreamData sd = load_stream(dev_pfx);

        Trainer tr;
        tr.alloc(1, 512);
        CUDA_CHECK(cudaMemcpy(tr.d_params, h_params.data(), (size_t)TOTAL_PARAMS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tr.d_pe, h_pe.data(), (size_t)L_MAX * D * sizeof(float), cudaMemcpyHostToDevice));

        double *d_chunk_loss = nullptr, *d_chunk_ent = nullptr;
        CUDA_CHECK(cudaMalloc(&d_chunk_loss, 512 * 4 * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_chunk_ent,  512 * sizeof(double)));

        size_t total_toks = sd.tokens.size();
        std::vector<double> all_losses(total_toks * 4);
        std::vector<double> all_ent(total_toks);
        std::vector<int32_t> all_lens(total_toks);

        std::vector<int> hx, hy, hseg, hpos;
        size_t cursor = 0;
        int n_docs = (int)sd.offsets.size() - 1;
        auto t0 = std::chrono::steady_clock::now();

        for (int doc = 0; doc < n_docs; ++doc) {
            int64_t start = sd.offsets[doc];
            int64_t end = sd.offsets[doc + 1];
            for (int64_t i = start; i < end; i += 512) {
                int width = (int)std::min<int64_t>(512, end - i);
                make_batch(sd, i, 1, width, hx, hy, hseg, hpos);
                CUDA_CHECK(cudaMemcpy(tr.d_x,   hx.data(),   width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(tr.d_y,   hy.data(),   width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(tr.d_seg, hseg.data(), width * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(tr.d_pos, hpos.data(), width * sizeof(int), cudaMemcpyHostToDevice));

                tr.forward(1, width);
                ce_eval_kernel<<<4 * width, 256>>>(tr.d_logits, tr.d_y, d_chunk_loss, d_chunk_ent, width);
                CUDA_CHECK(cudaMemcpy(all_losses.data() + cursor * 4, d_chunk_loss, width * 4 * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(all_ent.data() + cursor, d_chunk_ent, width * sizeof(double), cudaMemcpyDeviceToHost));
                for (int c = 0; c < width; ++c) all_lens[cursor + c] = c + 1;
                cursor += width;
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (cursor != total_toks) {
            fprintf(stderr, "Eval cursor mismatch: %zu != %zu\n", cursor, total_toks);
            return 1;
        }
        fprintf(stderr, "[EVAL-DEV-R3] Scored %zu positions (%d docs) in %.3fs (%.1f tok/s)\n",
                total_toks, n_docs, sec, total_toks / sec);

        save_bin(out_losses, all_losses.data(), all_losses.size() * sizeof(double));
        save_bin(out_ent,    all_ent.data(),    all_ent.size() * sizeof(double));
        save_bin(out_lens,   all_lens.data(),   all_lens.size() * sizeof(int32_t));
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
