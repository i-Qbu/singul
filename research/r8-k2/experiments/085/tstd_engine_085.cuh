#pragma once
#include "common_085.cuh"

namespace tstd {

constexpr int D = 144;
constexpr int H = 3;
constexpr int HD = 48;
constexpr int L_LAYERS = 16;
constexpr int FFN = 560;
constexpr int V = 4096;
constexpr int L_MAX = 512;
constexpr float SCALE = 0.14433756729740643f; // 1 / sqrt(48)

constexpr size_t BLK_FLOATS = 2 * D + 3 * D * D + D * D + 2 * D + FFN * D + D * FFN;
constexpr size_t TOTAL_FLOATS = (size_t)L_MAX * D + (size_t)V * D + (size_t)L_LAYERS * BLK_FLOATS + 2 * D;

struct LayerWeights {
    const float* ln1_w;
    const float* ln1_b;
    const float* w_qkv; // [3*D, D]
    const float* w_o;   // [D, D]
    const float* ln2_w;
    const float* ln2_b;
    const float* w_ff1; // [FFN, D]
    const float* w_ff2; // [D, FFN]
};

struct Weights {
    const float* pe;       // [L_MAX, D]
    const float* emb;      // [V, D]
    LayerWeights blk[L_LAYERS];
    const float* out_ln_w; // [D]
    const float* out_ln_b; // [D]
};

struct State {
    // KV cache: [L_LAYERS, H, L_MAX, HD]
    float* k_cache;
    float* v_cache;
    // Decode scratch buffers
    float* z;          // [D]
    float* y;          // [D]
    float* qkv;        // [3*D]
    float* attn_out;   // [D]
    float* ff_g;       // [FFN]
    float* h_out;      // [D]
    // Split-K FlashDecoding scratch: [H, 20, HD + 2] (m, l, o[48])
    float* attn_part;
    // Argmax reduction scratch: [GRID_BLOCKS]
    float* argmax_val;
    int* argmax_idx;
    // Outputs
    float* logits;     // [V] (or [L_MAX, V] for full prefill)
    int* out_tok;      // [1]
    int* d_pos;        // [1]
    int* d_tok;        // [1]
    // Prefill scratch buffers (T <= L_MAX)
    float* pf_z;       // [L_MAX, D]
    float* pf_h;       // [L_MAX, D]
    float* pf_qkv;     // [L_MAX, 3*D]
    float* pf_attn;    // [L_MAX, D]
    float* pf_ff;      // [L_MAX, FFN]
    float* pf_y;       // [L_MAX, D]
    int* pf_toks;      // [L_MAX]
};

// Cooperative single-token decode kernel: 1 launch per token!
// Grid = 60 blocks (30 SM x 2), Block = 128 threads (4 warps).
__global__ void decode_step_coop_kernel(
    Weights W,
    State S,
    int tok_in,
    int pos,
    int write_logits
) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_x[FFN]; // max(D=144, FFN=560) = 560 floats = 2.24 KB
    __shared__ float s_red[4];

    // 1. Embedding + PE -> S.z
    if (bid == 0) {
        const float* e = W.emb + (size_t)tok_in * D;
        const float* p = W.pe + (size_t)pos * D;
        for (int i = tid; i < D; i += BLOCK_THREADS) {
            S.z[i] = e[i] + p[i];
        }
    }
    grid.sync();

    int n_ctx = pos + 1;
    constexpr int SPLITS = 20; // 3 heads x 20 splits = 60 blocks

    for (int l = 0; l < L_LAYERS; ++l) {
        const LayerWeights& lw = W.blk[l];

        // LN1(S.z) -> s_x[0..D-1]
        block_layernorm_to_smem<D>(S.z, lw.ln1_w, lw.ln1_b, s_x, s_red);

        // QKV = W_qkv[3*D, D] * s_x (half-warp: 480 hw for 432 rows -> 1 pass!)
        grid_gemv_hw_f4<0, 0>(lw.w_qkv, s_x, nullptr, S.qkv, 3 * D, D);
        grid.sync();

        // Store K, V into cache [l, h, pos, hd]
        if (bid == 0) {
            for (int i = tid; i < D; i += BLOCK_THREADS) {
                int h = i / HD;
                int d = i % HD;
                size_t kv_off = (((size_t)l * H + h) * L_MAX + pos) * HD + d;
                S.k_cache[kv_off] = S.qkv[D + i];
                S.v_cache[kv_off] = S.qkv[2 * D + i];
            }
        }
        grid.sync();

        // Split-K FlashDecoding: 3 heads x 20 splits = 60 blocks
        int h = bid / SPLITS;
        int sp = bid % SPLITS;
        int t_per = (n_ctx + SPLITS - 1) / SPLITS;
        int t0 = sp * t_per;
        int t1 = min(n_ctx, t0 + t_per);

        // Load q[h, 0..47] into s_x[0..47]
        if (tid < HD) s_x[tid] = S.qkv[h * HD + tid];
        __syncthreads();

        // Compute partial (m, l, o[48]) using 128 threads (4 warps: warp w processes t = t0+w, t0+w+4, ...)
        // Actually even cleaner: 1 warp per token or 48 threads for HD=48!
        // With 128 threads, let's use threads 0..47 for each t? No, t1-t0 <= 26, so 48 threads doing dot + accum over t is super clean & fast!
        // Better: 16 threads per token or 4 warps each accumulating partial (m, l, o) and reducing across 4 warps.
        // Wait: t1 - t0 <= 26, HD = 48. Use 1 thread per d (tid < 48) -> no, dot needs reduction over 48.
        // Use 2 warps (threads 0..63)? No, let's use 4 warps: warp w handles tokens t = t0 + w; t < t1; t += 4.
        // Each warp computes dot(q, k[t]) in 32 lanes (lanes 0..15 do 2 elements, lanes 16..31 do 1 element -> 48 elements!)
        // and accumulates weighted v[t] into registers (2 floats per lane!).
        float m_w = -1e30f;
        float l_w = 0.0f;
        float o0 = 0.0f, o1 = 0.0f; // lane < 48: o0 = d=lane (0..31), o1 = d=lane+32 (if lane < 16)
        const float* kc_base = S.k_cache + (((size_t)l * H + h) * L_MAX) * HD;
        const float* vc_base = S.v_cache + (((size_t)l * H + h) * L_MAX) * HD;

        for (int t = t0 + warp; t < t1; t += 4) {
            const float* kt = kc_base + (size_t)t * HD;
            const float* vt = vc_base + (size_t)t * HD;
            float dot = s_x[lane] * kt[lane];
            if (lane < 16) dot = fmaf(s_x[lane + 32], kt[lane + 32], dot);
            dot = warp_reduce_sum(dot);
            float sc = __shfl_sync(0xffffffff, dot, 0) * SCALE;

            float new_m = fmaxf(m_w, sc);
            float alpha = expf(m_w - new_m);
            float beta = expf(sc - new_m);
            l_w = l_w * alpha + beta;
            o0 = o0 * alpha + beta * vt[lane];
            if (lane < 16) o1 = o1 * alpha + beta * vt[lane + 32];
            m_w = new_m;
        }

        // Reduce across the 4 warps in this block using shared memory
        __shared__ float s_wm[4];
        __shared__ float s_wl[4];
        __shared__ float s_wo[4][HD];
        if (lane == 0) { s_wm[warp] = m_w; s_wl[warp] = l_w; }
        s_wo[warp][lane] = o0;
        if (lane < 16) s_wo[warp][lane + 32] = o1;
        __syncthreads();

        if (tid < HD) {
            float m_b = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
            float l_b = 0.0f;
            float o_b = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_wl[w] > 0.0f) {
                    float fac = expf(s_wm[w] - m_b);
                    l_b += s_wl[w] * fac;
                    o_b += s_wo[w][tid] * fac;
                }
            }
            float* part = S.attn_part + ((size_t)h * SPLITS + sp) * (HD + 2);
            part[2 + tid] = o_b;
            if (tid == 0) { part[0] = m_b; part[1] = l_b; }
        }
        grid.sync();

        // Final reduction across SPLITS=20 for each head (blocks 0, 1, 2)
        if (bid < H && tid < HD) {
            int hh = bid;
            float m_all = -1e30f;
            for (int s = 0; s < SPLITS; ++s) {
                const float* part = S.attn_part + ((size_t)hh * SPLITS + s) * (HD + 2);
                if (part[1] > 0.0f) m_all = fmaxf(m_all, part[0]);
            }
            float l_all = 0.0f;
            float o_all = 0.0f;
            for (int s = 0; s < SPLITS; ++s) {
                const float* part = S.attn_part + ((size_t)hh * SPLITS + s) * (HD + 2);
                if (part[1] > 0.0f) {
                    float fac = expf(part[0] - m_all);
                    l_all += part[1] * fac;
                    o_all += part[2 + tid] * fac;
                }
            }
            S.attn_out[hh * HD + tid] = o_all / l_all;
        }
        grid.sync();

        // O_proj(attn_out) + z -> y
        for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.attn_out[i];
        __syncthreads();
        grid_gemv_f4<1, 0>(lw.w_o, s_x, S.z, S.y, D, D);
        grid.sync();

        // LN2(y) -> s_x[0..D-1], then FF1 + GELU -> ff_g[0..FFN-1]
        block_layernorm_to_smem<D>(S.y, lw.ln2_w, lw.ln2_b, s_x, s_red);
        grid_gemv_hw_f4<0, 1>(lw.w_ff1, s_x, nullptr, S.ff_g, FFN, D);
        grid.sync();

        // FF2(ff_g) + y -> z
        for (int i = tid; i < FFN; i += BLOCK_THREADS) s_x[i] = S.ff_g[i];
        __syncthreads();
        grid_gemv_f4<1, 0>(lw.w_ff2, s_x, S.y, S.z, D, FFN);
        grid.sync();
    }

    // Final LN -> s_x[0..D-1]
    block_layernorm_to_smem<D>(S.z, W.out_ln_w, W.out_ln_b, s_x, s_red);

    // Vocab projection [V=4096, D=144] + fused block argmax!
    int global_hw = bid * 8 + (tid >> 4);
    int total_hw = gridDim.x * 8;
    int hw_lane = tid & 15;
    int K4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(s_x);

    float best_v = -1e30f;
    int best_i = 0;
    for (int row = global_hw; row < V; row += total_hw) {
        const float4* w4 = reinterpret_cast<const float4*>(W.emb + (size_t)row * D);
        float acc = 0.0f;
        for (int k = hw_lane; k < K4; k += 16) {
            float4 wv = w4[k];
            float4 xv = x4[k];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
        acc = half_warp_reduce_sum(acc);
        if (hw_lane == 0) {
            if (write_logits) S.logits[row] = acc;
            if (acc > best_v) { best_v = acc; best_i = row; }
        }
    }

    __shared__ float sb_v[8];
    __shared__ int sb_i[8];
    if (hw_lane == 0) {
        sb_v[tid >> 4] = best_v;
        sb_i[tid >> 4] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sb_v[0];
        int bi = sb_i[0];
        for (int j = 1; j < 8; ++j) {
            if (sb_v[j] > bv || (sb_v[j] == bv && sb_i[j] < bi)) {
                bv = sb_v[j]; bi = sb_i[j];
            }
        }
        S.argmax_val[bid] = bv;
        S.argmax_idx[bid] = bi;
    }
    grid.sync();

    if (bid == 0 && tid == 0) {
        float bv = S.argmax_val[0];
        int bi = S.argmax_idx[0];
        for (int b = 1; b < gridDim.x; ++b) {
            float v = S.argmax_val[b];
            int idx = S.argmax_idx[b];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v; bi = idx;
            }
        }
        S.out_tok[0] = bi;
    }
}

// Prefill kernels: scatter QKV into KV cache + Causal Attention [T, H, HD]
__global__ void prefill_scatter_kv_kernel(
    const float* __restrict__ qkv, // [T, 3*D]
    float* __restrict__ k_cache,   // [H, L_MAX, HD] for this layer
    float* __restrict__ v_cache,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int i = idx % D;
    int h = i / HD;
    int d = i % HD;
    size_t kv_off = ((size_t)h * L_MAX + t) * HD + d;
    k_cache[kv_off] = qkv[(size_t)t * (3 * D) + D + i];
    v_cache[kv_off] = qkv[(size_t)t * (3 * D) + 2 * D + i];
}

// One block (128 threads = 4 warps) per (h, t): computes causal attention over j=0..t
__global__ void prefill_causal_attn_kernel(
    const float* __restrict__ qkv,     // [T, 3*D]
    const float* __restrict__ k_cache, // [H, L_MAX, HD]
    const float* __restrict__ v_cache, // [H, L_MAX, HD]
    float* __restrict__ attn_out,      // [T, D]
    int T
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_q[HD];
    if (tid < HD) s_q[tid] = qkv[(size_t)t * (3 * D) + h * HD + tid];
    __syncthreads();

    const float* kc = k_cache + (size_t)h * L_MAX * HD;
    const float* vc = v_cache + (size_t)h * L_MAX * HD;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (int j = warp; j <= t; j += 4) {
        const float* kj = kc + (size_t)j * HD;
        const float* vj = vc + (size_t)j * HD;
        float dot = s_q[lane] * kj[lane];
        if (lane < 16) dot = fmaf(s_q[lane + 32], kj[lane + 32], dot);
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffff, dot, 0) * SCALE;

        float new_m = fmaxf(m_w, sc);
        float alpha = expf(m_w - new_m);
        float beta = expf(sc - new_m);
        l_w = l_w * alpha + beta;
        o0 = o0 * alpha + beta * vj[lane];
        if (lane < 16) o1 = o1 * alpha + beta * vj[lane + 32];
        m_w = new_m;
    }

    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][HD];
    if (lane == 0) { s_wm[warp] = m_w; s_wl[warp] = l_w; }
    s_wo[warp][lane] = o0;
    if (lane < 16) s_wo[warp][lane + 32] = o1;
    __syncthreads();

    if (tid < HD) {
        float m_b = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
        float l_b = 0.0f, o_b = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_wl[w] > 0.0f) {
                float fac = expf(s_wm[w] - m_b);
                l_b += s_wl[w] * fac;
                o_b += s_wo[w][tid] * fac;
            }
        }
        attn_out[(size_t)t * D + h * HD + tid] = o_b / l_b;
    }
}

__global__ void argmax_v_kernel(const float* __restrict__ logits, int* __restrict__ out_tok) {
    int tid = threadIdx.x;
    float bv = -1e30f;
    int bi = 0;
    for (int i = tid; i < V; i += 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[0] = si[0];
}

class Engine {
public:
    float* d_weights = nullptr;
    Weights W{};
    State S{};
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int* h_out_tok_pinned = nullptr;
    int cur_pos = 0;

    void init(const std::string& bin_path) {
        std::vector<float> h_w;
        read_bin_f32(bin_path, h_w, TOTAL_FLOATS);
        CUDA_CHECK(cudaMalloc(&d_weights, TOTAL_FLOATS * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_weights, h_w.data(), TOTAL_FLOATS * sizeof(float), cudaMemcpyHostToDevice));

        const float* p = d_weights;
        W.pe = p; p += (size_t)L_MAX * D;
        W.emb = p; p += (size_t)V * D;
        for (int l = 0; l < L_LAYERS; ++l) {
            W.blk[l].ln1_w = p; p += D;
            W.blk[l].ln1_b = p; p += D;
            W.blk[l].w_qkv = p; p += (size_t)3 * D * D;
            W.blk[l].w_o   = p; p += (size_t)D * D;
            W.blk[l].ln2_w = p; p += D;
            W.blk[l].ln2_b = p; p += D;
            W.blk[l].w_ff1 = p; p += (size_t)FFN * D;
            W.blk[l].w_ff2 = p; p += (size_t)D * FFN;
        }
        W.out_ln_w = p; p += D;
        W.out_ln_b = p; p += D;

        CUDA_CHECK(cudaMalloc(&S.k_cache, (size_t)L_LAYERS * H * L_MAX * HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.v_cache, (size_t)L_LAYERS * H * L_MAX * HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.z, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.y, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.qkv, 3 * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.attn_out, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.ff_g, FFN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.h_out, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.attn_part, (size_t)H * 20 * (HD + 2) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.argmax_val, GRID_BLOCKS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.argmax_idx, GRID_BLOCKS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.logits, (size_t)L_MAX * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.out_tok, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_z, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_h, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_qkv, (size_t)L_MAX * 3 * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_attn, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_ff, (size_t)L_MAX * FFN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_y, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_toks, (size_t)L_MAX * sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&h_out_tok_pinned, sizeof(int), cudaHostAllocDefault));

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        // Verify cooperative launch occupancy
        int maxBlocksPerSM = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &maxBlocksPerSM, decode_step_coop_kernel, BLOCK_THREADS, 0));
        if (maxBlocksPerSM * 30 < GRID_BLOCKS) {
            fprintf(stderr, "T_std coop occupancy too low: %d blocks/SM\n", maxBlocksPerSM);
            exit(1);
        }
    }

    void reset() {
        cur_pos = 0;
    }

    // Prefill T tokens (1 <= T <= 512), returns argmax token for position T-1
    int prefill(const int* h_toks, int T, bool full_logits = false) {
        cur_pos = 0;
        CUDA_CHECK(cudaMemcpyAsync(S.pf_toks, h_toks, (size_t)T * sizeof(int), cudaMemcpyHostToDevice, stream));
        int td = T * D;
        emb_pe_batch_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_toks, W.emb, W.pe, S.pf_z, T, D);

        for (int l = 0; l < L_LAYERS; ++l) {
            const LayerWeights& lw = W.blk[l];
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, lw.ln1_w, lw.ln1_b, S.pf_h, T, D);
            sgemm_nt(cublas, T, 3 * D, D, S.pf_h, D, lw.w_qkv, D, S.pf_qkv, 3 * D);
            float* kc = S.k_cache + (size_t)l * H * L_MAX * HD;
            float* vc = S.v_cache + (size_t)l * H * L_MAX * HD;
            prefill_scatter_kv_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_qkv, kc, vc, T);
            dim3 g_attn(T, H);
            prefill_causal_attn_kernel<<<g_attn, 128, 0, stream>>>(S.pf_qkv, kc, vc, S.pf_attn, T);
            // y = z + attn * W_o^T
            CUDA_CHECK(cudaMemcpyAsync(S.pf_y, S.pf_z, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            sgemm_nt(cublas, T, D, D, S.pf_attn, D, lw.w_o, D, S.pf_y, D, 1.0f, 1.0f);
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_y, lw.ln2_w, lw.ln2_b, S.pf_h, T, D);
            sgemm_nt(cublas, T, FFN, D, S.pf_h, D, lw.w_ff1, D, S.pf_ff, FFN);
            gelu_inplace_kernel<<<(T * FFN + 255) / 256, 256, 0, stream>>>(S.pf_ff, T * FFN);
            // z = y + ff * W_ff2^T
            CUDA_CHECK(cudaMemcpyAsync(S.pf_z, S.pf_y, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            sgemm_nt(cublas, T, D, FFN, S.pf_ff, FFN, lw.w_ff2, FFN, S.pf_z, D, 1.0f, 1.0f);
        }

        if (full_logits) {
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, W.out_ln_w, W.out_ln_b, S.pf_h, T, D);
            sgemm_nt(cublas, T, V, D, S.pf_h, D, W.emb, D, S.logits, V);
            argmax_v_kernel<<<1, 256, 0, stream>>>(S.logits + (size_t)(T - 1) * V, S.out_tok);
        } else {
            layernorm_batch_kernel<<<1, 128, 0, stream>>>(S.pf_z + (size_t)(T - 1) * D, W.out_ln_w, W.out_ln_b, S.h_out, 1, D);
            sgemm_nt(cublas, 1, V, D, S.h_out, D, W.emb, D, S.logits, V);
            argmax_v_kernel<<<1, 256, 0, stream>>>(S.logits, S.out_tok);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pinned, S.out_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cur_pos = T;
        return *h_out_tok_pinned;
    }

    // Single-token decode step (with 512-token window reset if cur_pos >= L_MAX)
    int decode_step(int tok_in, bool write_logits = false) {
        if (cur_pos >= L_MAX) cur_pos = 0;
        int pos = cur_pos;
        int wl = write_logits ? 1 : 0;
        void* args[] = { &W, &S, &tok_in, &pos, &wl };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)decode_step_coop_kernel, dim3(GRID_BLOCKS), dim3(BLOCK_THREADS), args, 0, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_out_tok_pinned, S.out_tok, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cur_pos = pos + 1;
        return *h_out_tok_pinned;
    }

    void copy_logits(float* h_dst, int count_tokens = 1) {
        CUDA_CHECK(cudaMemcpy(h_dst, S.logits, (size_t)count_tokens * V * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void destroy() {
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
        if (h_out_tok_pinned) cudaFreeHost(h_out_tok_pinned);
        cudaFree(d_weights);
        cudaFree(S.k_cache); cudaFree(S.v_cache);
        cudaFree(S.z); cudaFree(S.y); cudaFree(S.qkv); cudaFree(S.attn_out);
        cudaFree(S.ff_g); cudaFree(S.h_out); cudaFree(S.attn_part);
        cudaFree(S.argmax_val); cudaFree(S.argmax_idx);
        cudaFree(S.logits); cudaFree(S.out_tok);
        cudaFree(S.pf_z); cudaFree(S.pf_h); cudaFree(S.pf_qkv);
        cudaFree(S.pf_attn); cudaFree(S.pf_ff); cudaFree(S.pf_y); cudaFree(S.pf_toks);
    }
};

} // namespace tstd
