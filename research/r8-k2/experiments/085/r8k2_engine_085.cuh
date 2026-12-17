#pragma once
#include "common_085.cuh"

namespace r8k2 {

constexpr int D = 256;
constexpr int H = 4;
constexpr int HD = 64;
constexpr int FFN_BOT = 1024;
constexpr int FFN_L1 = 512;
constexpr int FFN_L2 = 2048;
constexpr int V = 4096;
constexpr int L_MAX = 512;
constexpr int BH_DIM = 32;
constexpr int STOP_IN = 258;
constexpr int STOP_HID = 64;
constexpr float SCALE = 0.125f; // 1 / sqrt(64)
constexpr float COS_EPS = 1e-6f;
constexpr float EMA_GAMMA = 0.5f;

constexpr size_t BOT_FLOATS = 2 * D + 3 * D * D + D * D + 2 * D + FFN_BOT * D + D * FFN_BOT;
constexpr size_t SHD_FLOATS = 2 * D + D * D + 2 * D * D + D * D + 2 * D + FFN_L2 * D + D * FFN_L1 + D * FFN_L2;
constexpr size_t BH_FLOATS  = 2 * D + 4 * BH_DIM * D + 2 * D + 2 + 2;
constexpr size_t ST_FLOATS  = STOP_HID * STOP_IN + STOP_HID + 2 * STOP_HID + 2;
constexpr size_t TOTAL_FLOATS = (size_t)L_MAX * D + 2 * D + (size_t)V * D
    + BOT_FLOATS + 2 * SHD_FLOATS + 2 * D + BH_FLOATS + ST_FLOATS;

struct BotWeights {
    const float* ln1_w;
    const float* ln1_b;
    const float* w_qkv; // [3*D, D]
    const float* w_o;   // [D, D]
    const float* ln2_w;
    const float* ln2_b;
    const float* w_ff1; // [FFN_BOT, D]
    const float* w_ff2; // [D, FFN_BOT]
};

struct SharedWeights {
    const float* ln1_w;
    const float* ln1_b;
    const float* w_q;      // [D, D]
    const float* w_kv;     // [2*D, D]
    const float* w_o;      // [D, D]
    const float* ln2_w;
    const float* ln2_b;
    const float* w_ff1;    // [FFN_L2, D] (first FFN_L1 rows used in Loop 1)
    const float* w_ff2_l1; // [D, FFN_L1] contiguous copy for Loop 1
    const float* w_ff2;    // [D, FFN_L2] for Loop 2
};

struct Weights {
    const float* pe;       // [L_MAX, D]
    const float* step_emb; // [2, D]
    const float* emb;      // [V, D]
    BotWeights bot;
    SharedWeights shd[2];
    const float* out_ln_w;
    const float* out_ln_b;
    // Boundary head
    const float* bh_ln_w;
    const float* bh_ln_b;
    const float* bh_wq1;   // [32, D]
    const float* bh_wk1;   // [32, D]
    const float* bh_wq2;   // [32, D]
    const float* bh_wk2;   // [32, D]
    const float* bh_w1;    // [D]
    const float* bh_w2;    // [D]
    const float* bh_alpha; // [2]
    const float* bh_beta;  // [2]
    // Stopper
    const float* st_fc1_w; // [64, 258]
    const float* st_fc1_b; // [64]
    const float* st_fc2_w; // [2, 64]
    const float* st_fc2_b; // [2]
};

struct State {
    // Persistent KV caches: [H, L_MAX, HD]
    float* bot_k;
    float* bot_v;
    float* word_k[2];
    float* word_v[2];

    // Persistent hierarchical state (contiguous 0..P-1 and 0..S-1 per head)
    float* para_k_sum;   // [H, L_MAX, HD] (for u=0)
    float* para_v_sum;   // [H, L_MAX, HD]
    float* para_k_mean;  // [H, L_MAX, HD]
    float* para_v_mean;  // [H, L_MAX, HD]
    float* sent_k_sum;   // [H, L_MAX, HD] (for u=1)
    float* sent_v_sum;   // [H, L_MAX, HD]
    float* sent_k_mean;  // [H, L_MAX, HD]
    float* sent_v_mean;  // [H, L_MAX, HD]
    int*   para_cnt;     // [L_MAX]
    int*   sent_cnt;     // [L_MAX]
    float* log_np;       // [L_MAX]
    float* log_ns;       // [L_MAX]
    int*   sent_parent;  // [L_MAX]
    int*   tok_sent;     // [L_MAX]

    // Persistent scalar/vector streaming states on device
    float* ema[2];       // [D] each
    float* prev_k1;      // [BH_DIM]
    float* prev_k2;      // [BH_DIM]
    float* prev_pf_pc;   // [2]: [0]=prev_p_fine, [1]=prev_p_coarse
    int*   hier_meta;    // [4]: [0]=P, [1]=S, [2]=need_new_para, [3]=need_new_sent

    // Decode scratch
    float* z;            // [D]
    float* z_bot;        // [D]
    float* y;            // [D]
    float* qkv;          // [3*D]
    float* shd_kv[2];    // [2*D]
    float* attn_out;     // [D]
    float* ff_g;         // [FFN_L2]
    float* h_exit;       // [D]
    float* log_alpha;    // [H, L_MAX]
    float* log_beta;     // [H, L_MAX]
    float* ent_h;        // [8]: [0..3]=ent_para_h, [4..7]=ent_sent_h
    float* attn_part;    // [H, 15, HD + 2]
    float* argmax_val;   // [GRID_BLOCKS]
    int*   argmax_idx;   // [GRID_BLOCKS]
    int*   do_loop2;     // [1]
    float* cur_pf_pc;    // [2]
    int*   cur_close;    // [1]

    // Outputs
    float* logits;       // [L_MAX, V] (used for full prefill or single step)
    int*   out_info;     // [4]: [0]=tok, [1]=do_loop2, [2]=P+S, [3]=close

    // Prefill scratch (T <= L_MAX)
    int*   pf_toks;      // [L_MAX]
    float* pf_z;         // [L_MAX, D]
    float* pf_zbot;      // [L_MAX, D]
    float* pf_h;         // [L_MAX, D]
    float* pf_qkv;       // [L_MAX, 3*D]
    float* pf_attn;      // [L_MAX, D]
    float* pf_y;         // [L_MAX, D]
    float* pf_ff;        // [L_MAX, FFN_L2]
    float* pf_b_qk;      // [L_MAX, 4*BH_DIM]
    float* pf_pfine;     // [L_MAX]
    float* pf_pcoarse;   // [L_MAX]
    int*   pf_close;     // [L_MAX]
    int*   pf_P_at;      // [L_MAX]
    int*   pf_S_at;      // [L_MAX]
    int*   pf_cur_pcnt;  // [L_MAX]
    int*   pf_cur_scnt;  // [L_MAX]
    float* pf_cur_pk;    // [L_MAX, D] (head-major inside D = H*HD)
    float* pf_cur_pv;    // [L_MAX, D]
    float* pf_cur_sk;    // [L_MAX, D]
    float* pf_cur_sv;    // [L_MAX, D]
    float* pf_log_alpha; // [L_MAX, H, L_MAX] (only 512*4*512*4 = 4 MB)
    float* pf_log_beta;  // [L_MAX, H, L_MAX] (4 MB)
    float* pf_ent_p;     // [L_MAX]
    float* pf_ent_s;     // [L_MAX]
    int*   pf_do_l2;     // [L_MAX]
};

// Device helper: Split-K FlashDecoding for H=4, HD=64 (15 splits/head = 60 blocks)
// Optional bias_mode: 0 = no bias (bottom layer), 1 = parent weight bias log_beta[h][tok_sent[t]] - log_ns[tok_sent[t]]
template<int BIAS_MODE>
__device__ __forceinline__ void splitk_attn_h4_hd64(
    cg::grid_group& grid,
    const float* __restrict__ q_vec,      // [D=256]
    const float* __restrict__ k_cache,    // [H, L_MAX, HD]
    const float* __restrict__ v_cache,    // [H, L_MAX, HD]
    const float* __restrict__ log_beta,   // [H, L_MAX] (if BIAS_MODE==1)
    const int*   __restrict__ tok_sent,   // [L_MAX]    (if BIAS_MODE==1)
    const float* __restrict__ log_ns,     // [L_MAX]    (if BIAS_MODE==1)
    float* __restrict__ attn_part,        // [H, 15, HD+2]
    float* __restrict__ attn_out,         // [D=256]
    float* __restrict__ s_q,              // shared [64]
    int n_ctx
) {
    constexpr int SPLITS = 15; // 4 heads x 15 splits = 60 blocks
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int h = bid / SPLITS;
    int sp = bid % SPLITS;
    int t_per = (n_ctx + SPLITS - 1) / SPLITS;
    int t0 = sp * t_per;
    int t1 = min(n_ctx, t0 + t_per);

    if (tid < HD) s_q[tid] = q_vec[h * HD + tid];
    __syncthreads();

    const float* kc = k_cache + (size_t)h * L_MAX * HD;
    const float* vc = v_cache + (size_t)h * L_MAX * HD;
    const float* lb = BIAS_MODE ? (log_beta + (size_t)h * L_MAX) : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f; // HD=64 -> lane and lane+32 (exact 2 elements per lane!)

    for (int t = t0 + warp; t < t1; t += 4) {
        const float* kt = kc + (size_t)t * HD;
        const float* vt = vc + (size_t)t * HD;
        float dot = fmaf(s_q[lane], kt[lane], s_q[lane + 32] * kt[lane + 32]);
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffff, dot, 0) * SCALE;
        if constexpr (BIAS_MODE == 1) {
            int sid = tok_sent[t];
            sc += lb[sid] - log_ns[sid];
        }
        float new_m = fmaxf(m_w, sc);
        float alpha = expf(m_w - new_m);
        float beta = expf(sc - new_m);
        l_w = l_w * alpha + beta;
        o0 = o0 * alpha + beta * vt[lane];
        o1 = o1 * alpha + beta * vt[lane + 32];
        m_w = new_m;
    }

    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][HD];
    if (lane == 0) { s_wm[warp] = m_w; s_wl[warp] = l_w; }
    s_wo[warp][lane] = o0;
    s_wo[warp][lane + 32] = o1;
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
        float* part = attn_part + ((size_t)h * SPLITS + sp) * (HD + 2);
        part[2 + tid] = o_b;
        if (tid == 0) { part[0] = m_b; part[1] = l_b; }
    }
    grid.sync();

    if (bid < H && tid < HD) {
        int hh = bid;
        float m_all = -1e30f;
        for (int s = 0; s < SPLITS; ++s) {
            const float* part = attn_part + ((size_t)hh * SPLITS + s) * (HD + 2);
            if (part[1] > 0.0f) m_all = fmaxf(m_all, part[0]);
        }
        float l_all = 0.0f, o_all = 0.0f;
        for (int s = 0; s < SPLITS; ++s) {
            const float* part = attn_part + ((size_t)hh * SPLITS + s) * (HD + 2);
            if (part[1] > 0.0f) {
                float fac = expf(part[0] - m_all);
                l_all += part[1] * fac;
                o_all += part[2 + tid] * fac;
            }
        }
        attn_out[hh * HD + tid] = o_all / l_all;
    }
    grid.sync();
}

// Device helper: Loop 2 + vocab proj + argmax (shared by decode_step and prefill_finish_last)
__device__ __forceinline__ void finish_from_h_exit1_coop(
    cg::grid_group& grid,
    const Weights& W,
    const State& S,
    float* __restrict__ s_x,
    float* __restrict__ s_red,
    int n_ctx,
    int dynamic_mode,
    float lambda_08b,
    int write_logits
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;

    // Stopper decision on GPU (zero CPU sync! Parallel 64-warp coalesced GEMV)
    if (!dynamic_mode) {
        if (bid == 0 && tid == 0) S.do_loop2[0] = 1;
        grid.sync();
    } else {
        int global_warp = bid * 4 + (tid >> 5);
        int lane = tid & 31;
        if (global_warp < STOP_HID) {
            const float* wrow = W.st_fc1_w + (size_t)global_warp * STOP_IN;
            float acc = 0.0f;
            for (int k = lane; k < D; k += 32) {
                acc = fmaf(wrow[k], S.h_exit[k], acc);
            }
            if (lane == 0) {
                float ep = 0.25f * (S.ent_h[0] + S.ent_h[1] + S.ent_h[2] + S.ent_h[3]);
                float es = 0.25f * (S.ent_h[4] + S.ent_h[5] + S.ent_h[6] + S.ent_h[7]);
                acc = fmaf(wrow[256], ep, acc);
                acc = fmaf(wrow[257], es, acc);
                acc += W.st_fc1_b[global_warp];
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) S.ff_g[global_warp] = gelu_f(acc);
        }
        grid.sync();

        if (bid == 0) {
            int warp = tid >> 5;
            if (warp < 2) {
                const float* w2 = W.st_fc2_w + (size_t)warp * STOP_HID;
                float acc = fmaf(w2[lane], S.ff_g[lane], w2[lane + 32] * S.ff_g[lane + 32]);
                acc = warp_reduce_sum(acc);
                if (lane == 0) s_red[warp] = acc + W.st_fc2_b[warp];
            }
            __syncthreads();
            if (tid == 0) {
                float gain = s_red[1] - s_red[0];
                float dc = 4718592.0f + 2048.0f * (float)n_ctx;
                S.do_loop2[0] = (gain > lambda_08b * dc) ? 1 : 0;
            }
        }
        grid.sync();
    }

    int run_l2 = S.do_loop2[0];
    if (run_l2) {
        // Loop 2: z_cur = z_cur + step_emb[1]
        if (bid == 0) {
            for (int i = tid; i < D; i += BLOCK_THREADS) S.z[i] += W.step_emb[D + i];
        }
        grid.sync();

        for (int u = 0; u < 2; ++u) {
            const SharedWeights& sw = W.shd[u];
            block_layernorm_to_smem<D>(S.z, sw.ln1_w, sw.ln1_b, s_x, s_red);
            grid_gemv_hw_f4<0, 0>(sw.w_q, s_x, nullptr, S.qkv, D, D);
            grid.sync();

            splitk_attn_h4_hd64<1>(
                grid, S.qkv, S.word_k[u], S.word_v[u],
                S.log_beta, S.tok_sent, S.log_ns,
                S.attn_part, S.attn_out, s_x, n_ctx
            );

            for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.attn_out[i];
            __syncthreads();
            grid_gemv_hw_f4<1, 0>(sw.w_o, s_x, S.z, S.y, D, D);
            grid.sync();

            block_layernorm_to_smem<D>(S.y, sw.ln2_w, sw.ln2_b, s_x, s_red);
            // Full FFN_L2 = 2048ch!
            grid_gemv_hw_f4<0, 1>(sw.w_ff1, s_x, nullptr, S.ff_g, FFN_L2, D);
            grid.sync();

            for (int i = tid; i < FFN_L2; i += BLOCK_THREADS) s_x[i] = S.ff_g[i];
            __syncthreads();
            grid_gemv_f4<1, 0>(sw.w_ff2, s_x, S.y, S.z, D, FFN_L2);
            grid.sync();
        }

        // Final LN for Loop 2 -> s_x[0..D-1]
        block_layernorm_to_smem<D>(S.z, W.out_ln_w, W.out_ln_b, s_x, s_red);
    } else {
        // Loop 1 early exit: Loop 2 completely skipped! Load h_exit1 into s_x
        for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.h_exit[i];
        __syncthreads();
    }

    // Vocab projection [V=4096, D=256] + fused argmax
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
        S.out_info[0] = bi;
        S.out_info[1] = run_l2;
        S.out_info[2] = S.hier_meta[0] + S.hier_meta[1]; // P + S
        S.out_info[3] = S.cur_close[0];
    }
}

// Main single-token cooperative decode kernel for BOTH R8-K2-Fixed2 and R8-K2-Dyn08B
__global__ void decode_step_coop_kernel(
    Weights W,
    State S,
    int tok_in,
    int pos,
    int dynamic_mode,
    float lambda_08b,
    int write_logits
) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_x[FFN_L2]; // 2048 floats = 8 KB
    __shared__ float s_red[4];
    int n_ctx = pos + 1;

    // 1. Embedding + PE -> S.z (and reset hier_meta if pos==0)
    if (bid == 0) {
        const float* e = W.emb + (size_t)tok_in * D;
        const float* p = W.pe + (size_t)pos * D;
        for (int i = tid; i < D; i += BLOCK_THREADS) S.z[i] = e[i] + p[i];
        if (pos == 0 && tid == 0) {
            S.hier_meta[0] = 0; // P
            S.hier_meta[1] = 0; // S
            S.hier_meta[2] = 1; // need_new_para
            S.hier_meta[3] = 1; // need_new_sent
        }
    }
    grid.sync();

    // 2. Bottom layer (1 layer, FFN=1024)
    block_layernorm_to_smem<D>(S.z, W.bot.ln1_w, W.bot.ln1_b, s_x, s_red);
    grid_gemv_hw_f4<0, 0>(W.bot.w_qkv, s_x, nullptr, S.qkv, 3 * D, D);
    grid.sync();

    if (bid == 0) {
        for (int i = tid; i < D; i += BLOCK_THREADS) {
            int h = i / HD, d = i % HD;
            size_t off = ((size_t)h * L_MAX + pos) * HD + d;
            S.bot_k[off] = S.qkv[D + i];
            S.bot_v[off] = S.qkv[2 * D + i];
        }
    }
    grid.sync();

    splitk_attn_h4_hd64<0>(grid, S.qkv, S.bot_k, S.bot_v, nullptr, nullptr, nullptr, S.attn_part, S.attn_out, s_x, n_ctx);

    for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.attn_out[i];
    __syncthreads();
    grid_gemv_hw_f4<1, 0>(W.bot.w_o, s_x, S.z, S.y, D, D);
    grid.sync();

    block_layernorm_to_smem<D>(S.y, W.bot.ln2_w, W.bot.ln2_b, s_x, s_red);
    grid_gemv_hw_f4<0, 1>(W.bot.w_ff1, s_x, nullptr, S.ff_g, FFN_BOT, D);
    grid.sync();

    for (int i = tid; i < FFN_BOT; i += BLOCK_THREADS) s_x[i] = S.ff_g[i];
    __syncthreads();
    grid_gemv_f4<1, 0>(W.bot.w_ff2, s_x, S.y, S.z_bot, D, FFN_BOT);
    grid.sync();

    // 3. Shared[0].KV, Shared[1].KV, and BoundaryHead from z_bot (once only!)
    // Shared[0].KV
    block_layernorm_to_smem<D>(S.z_bot, W.shd[0].ln1_w, W.shd[0].ln1_b, s_x, s_red);
    grid_gemv_hw_f4<0, 0>(W.shd[0].w_kv, s_x, nullptr, S.shd_kv[0], 2 * D, D);
    grid.sync();

    // Shared[1].KV
    block_layernorm_to_smem<D>(S.z_bot, W.shd[1].ln1_w, W.shd[1].ln1_b, s_x, s_red);
    grid_gemv_hw_f4<0, 0>(W.shd[1].w_kv, s_x, nullptr, S.shd_kv[1], 2 * D, D);
    grid.sync();

    // Boundary Head (block 0) + Store word_k/v & Update contiguous para/sent means (block 1)
    if (bid == 0) {
        block_layernorm_to_smem<D>(S.z_bot, W.bh_ln_w, W.bh_ln_b, s_x, s_red);
        __shared__ float s_qk[4 * BH_DIM]; // q1, k1, q2, k2
        if (tid < 4 * BH_DIM) {
            int grp = tid >> 5;
            int r = tid & 31;
            const float* wmat = (grp == 0) ? W.bh_wq1 : (grp == 1) ? W.bh_wk1 : (grp == 2) ? W.bh_wq2 : W.bh_wk2;
            const float* wrow = wmat + (size_t)r * D;
            float acc = 0.0f;
            for (int k = 0; k < D; ++k) acc = fmaf(wrow[k], s_x[k], acc);
            s_qk[tid] = acc;
        }
        __syncthreads();
        if (tid == 0) {
            float dot1 = 0.0f, nq1 = 0.0f, nk1 = 0.0f;
            float dot2 = 0.0f, nq2 = 0.0f, nk2 = 0.0f;
            for (int i = 0; i < BH_DIM; ++i) {
                float q1 = s_qk[i], k1 = s_qk[32 + i];
                float q2 = s_qk[64 + i], k2 = s_qk[96 + i];
                float kp1 = (pos == 0) ? k1 : S.prev_k1[i];
                float kp2 = (pos == 0) ? k2 : S.prev_k2[i];
                dot1 = fmaf(q1, kp1, dot1); nq1 = fmaf(q1, q1, nq1); nk1 = fmaf(kp1, kp1, nk1);
                dot2 = fmaf(q2, kp2, dot2); nq2 = fmaf(q2, q2, nq2); nk2 = fmaf(kp2, kp2, nk2);
                S.prev_k1[i] = k1;
                S.prev_k2[i] = k2;
            }
            float lin1 = 0.0f, lin2 = 0.0f;
            for (int i = 0; i < D; ++i) {
                lin1 = fmaf(s_x[i], W.bh_w1[i], lin1);
                lin2 = fmaf(s_x[i], W.bh_w2[i], lin2);
            }
            float cos1 = dot1 / (sqrtf(nq1 + COS_EPS) * sqrtf(nk1 + COS_EPS));
            float cos2 = dot2 / (sqrtf(nq2 + COS_EPS) * sqrtf(nk2 + COS_EPS));
            float p1 = 1.0f / (1.0f + expf(-(W.bh_alpha[0] * 0.5f * (1.0f - cos1) + W.bh_beta[0] + lin1)));
            float p2 = 1.0f / (1.0f + expf(-(W.bh_alpha[1] * 0.5f * (1.0f - cos2) + W.bh_beta[1] + lin2)));
            float p_coarse = p2;
            float p_fine = p1 + p2 - p1 * p2;
            S.cur_pf_pc[0] = p_fine;
            S.cur_pf_pc[1] = p_coarse;
            S.cur_close[0] = (p2 > 0.5f) ? 2 : ((p1 > 0.5f) ? 1 : 0);
        }
    } else if (bid == 1) {
        // Update hierarchy counters (using need_new_para/sent from previous token)
        if (tid == 0) {
            int P = S.hier_meta[0];
            int Sn = S.hier_meta[1];
            int nnp = S.hier_meta[2];
            int nns = S.hier_meta[3];
            if (nnp) {
                S.para_cnt[P] = 0;
                P++;
                S.hier_meta[0] = P;
            }
            int cur_p = P - 1;
            if (nns) {
                S.sent_cnt[Sn] = 0;
                S.sent_parent[Sn] = cur_p;
                Sn++;
                S.hier_meta[1] = Sn;
            }
            int cur_s = Sn - 1;
            S.para_cnt[cur_p] += 1;
            S.sent_cnt[cur_s] += 1;
            S.log_np[cur_p] = logf((float)S.para_cnt[cur_p]);
            S.log_ns[cur_s] = logf((float)S.sent_cnt[cur_s]);
            S.tok_sent[pos] = cur_s;
        }
        __syncthreads();

        int cur_p = S.hier_meta[0] - 1;
        int cur_s = S.hier_meta[1] - 1;
        int nnp = S.hier_meta[2];
        int nns = S.hier_meta[3];
        float inv_pc = 1.0f / (float)S.para_cnt[cur_p];
        float inv_sc = 1.0f / (float)S.sent_cnt[cur_s];

        for (int i = tid; i < D; i += BLOCK_THREADS) {
            int h = i / HD, d = i % HD;
            size_t w_off = ((size_t)h * L_MAX + pos) * HD + d;
            float k0 = S.shd_kv[0][i],     v0 = S.shd_kv[0][D + i];
            float k1 = S.shd_kv[1][i],     v1 = S.shd_kv[1][D + i];
            S.word_k[0][w_off] = k0; S.word_v[0][w_off] = v0;
            S.word_k[1][w_off] = k1; S.word_v[1][w_off] = v1;

            size_t p_off = ((size_t)h * L_MAX + cur_p) * HD + d;
            float pks = nnp ? k0 : (S.para_k_sum[p_off] + k0);
            float pvs = nnp ? v0 : (S.para_v_sum[p_off] + v0);
            S.para_k_sum[p_off] = pks; S.para_v_sum[p_off] = pvs;
            S.para_k_mean[p_off] = pks * inv_pc;
            S.para_v_mean[p_off] = pvs * inv_pc;

            size_t s_off = ((size_t)h * L_MAX + cur_s) * HD + d;
            float sks = nns ? k1 : (S.sent_k_sum[s_off] + k1);
            float svs = nns ? v1 : (S.sent_v_sum[s_off] + v1);
            S.sent_k_sum[s_off] = sks; S.sent_v_sum[s_off] = svs;
            S.sent_k_mean[s_off] = sks * inv_sc;
            S.sent_v_mean[s_off] = svs * inv_sc;
        }
        __syncthreads();
        if (tid == 0) {
            S.hier_meta[2] = 0;
            S.hier_meta[3] = 0;
        }
    } else if (bid == 2) {
        // Prepare z_cur = z_bot + step_emb[0] for Loop 1
        for (int i = tid; i < D; i += BLOCK_THREADS) S.z[i] = S.z_bot[i] + W.step_emb[i];
    }
    grid.sync();

    int P = S.hier_meta[0];
    int Sn = S.hier_meta[1];

    // 4. Loop 1, u=0: Coarse Attention (ONLY P contiguous rows!) + Causal EMA + FFN(512ch)
    {
        const SharedWeights& sw = W.shd[0];
        block_layernorm_to_smem<D>(S.z, sw.ln1_w, sw.ln1_b, s_x, s_red);
        grid_gemv_hw_f4<0, 0>(sw.w_q, s_x, nullptr, S.qkv, D, D);
        grid.sync();

        if (bid < H) {
            int h = bid;
            if (tid < HD) s_x[tid] = S.qkv[h * HD + tid];
            __syncthreads();

            __shared__ float s_sc[L_MAX];
            const float* pk = S.para_k_mean + (size_t)h * L_MAX * HD;
            const float* pv = S.para_v_mean + (size_t)h * L_MAX * HD;
            for (int p = warp; p < P; p += 4) {
                const float* kp = pk + (size_t)p * HD;
                float dot = fmaf(s_x[lane], kp[lane], s_x[lane + 32] * kp[lane + 32]);
                dot = warp_reduce_sum(dot);
                if (lane == 0) s_sc[p] = dot * SCALE + S.log_np[p];
            }
            __syncthreads();

            // Softmax + log_alpha + entropy (single thread or small reduction; P <= 30 typically)
            if (tid == 0) {
                float mx = -1e30f;
                for (int p = 0; p < P; ++p) mx = fmaxf(mx, s_sc[p]);
                float sum_e = 0.0f;
                for (int p = 0; p < P; ++p) sum_e += expf(s_sc[p] - mx);
                float log_z = mx + logf(sum_e);
                float ent = 0.0f;
                float* la = S.log_alpha + (size_t)h * L_MAX;
                for (int p = 0; p < P; ++p) {
                    float lp = s_sc[p] - log_z;
                    float pr = expf(lp);
                    la[p] = lp;
                    s_sc[p] = pr;
                    ent -= pr * lp;
                }
                S.ent_h[h] = ent * INV_LN2_F;
            }
            __syncthreads();

            if (tid < HD) {
                float a_m = 0.0f;
                for (int p = 0; p < P; ++p) a_m = fmaf(s_sc[p], pv[(size_t)p * HD + tid], a_m);
                int idx = h * HD + tid;
                float s_cur;
                if (pos == 0) {
                    s_cur = a_m;
                } else {
                    float g_t = S.prev_pf_pc[1]; // prev p_coarse
                    s_cur = fmaf(g_t, a_m, (1.0f - g_t) * S.ema[0][idx]);
                }
                S.ema[0][idx] = s_cur;
                S.attn_out[idx] = (1.0f - EMA_GAMMA) * a_m + EMA_GAMMA * s_cur;
            }
        }
        grid.sync();

        for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.attn_out[i];
        __syncthreads();
        grid_gemv_hw_f4<1, 0>(sw.w_o, s_x, S.z, S.y, D, D);
        grid.sync();

        block_layernorm_to_smem<D>(S.y, sw.ln2_w, sw.ln2_b, s_x, s_red);
        // Loop 1 FFN: ONLY 512ch!
        grid_gemv_hw_f4<0, 1>(sw.w_ff1, s_x, nullptr, S.ff_g, FFN_L1, D);
        grid.sync();

        for (int i = tid; i < FFN_L1; i += BLOCK_THREADS) s_x[i] = S.ff_g[i];
        __syncthreads();
        grid_gemv_f4<1, 0>(sw.w_ff2_l1, s_x, S.y, S.z, D, FFN_L1);
        grid.sync();
    }

    // 5. Loop 1, u=1: Fine Attention (ONLY S contiguous rows!) + Causal EMA + FFN(512ch)
    {
        const SharedWeights& sw = W.shd[1];
        block_layernorm_to_smem<D>(S.z, sw.ln1_w, sw.ln1_b, s_x, s_red);
        grid_gemv_hw_f4<0, 0>(sw.w_q, s_x, nullptr, S.qkv, D, D);
        grid.sync();

        if (bid < H) {
            int h = bid;
            if (tid < HD) s_x[tid] = S.qkv[h * HD + tid];
            __syncthreads();

            __shared__ float s_sc[L_MAX];
            const float* sk = S.sent_k_mean + (size_t)h * L_MAX * HD;
            const float* sv = S.sent_v_mean + (size_t)h * L_MAX * HD;
            const float* la = S.log_alpha + (size_t)h * L_MAX;
            for (int s = warp; s < Sn; s += 4) {
                const float* ks = sk + (size_t)s * HD;
                float dot = fmaf(s_x[lane], ks[lane], s_x[lane + 32] * ks[lane + 32]);
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    int sp = S.sent_parent[s];
                    s_sc[s] = dot * SCALE + la[sp] + S.log_ns[s] - S.log_np[sp];
                }
            }
            __syncthreads();

            if (tid == 0) {
                float mx = -1e30f;
                for (int s = 0; s < Sn; ++s) mx = fmaxf(mx, s_sc[s]);
                float sum_e = 0.0f;
                for (int s = 0; s < Sn; ++s) sum_e += expf(s_sc[s] - mx);
                float log_z = mx + logf(sum_e);
                float ent = 0.0f;
                float* lb = S.log_beta + (size_t)h * L_MAX;
                for (int s = 0; s < Sn; ++s) {
                    float lp = s_sc[s] - log_z;
                    float pr = expf(lp);
                    lb[s] = lp;
                    s_sc[s] = pr;
                    ent -= pr * lp;
                }
                S.ent_h[4 + h] = ent * INV_LN2_F;
            }
            __syncthreads();

            if (tid < HD) {
                float a_m = 0.0f;
                for (int s = 0; s < Sn; ++s) a_m = fmaf(s_sc[s], sv[(size_t)s * HD + tid], a_m);
                int idx = h * HD + tid;
                float s_cur;
                if (pos == 0) {
                    s_cur = a_m;
                } else {
                    float g_t = S.prev_pf_pc[0]; // prev p_fine
                    s_cur = fmaf(g_t, a_m, (1.0f - g_t) * S.ema[1][idx]);
                }
                S.ema[1][idx] = s_cur;
                S.attn_out[idx] = (1.0f - EMA_GAMMA) * a_m + EMA_GAMMA * s_cur;
            }
        }
        grid.sync();

        for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.attn_out[i];
        __syncthreads();
        grid_gemv_hw_f4<1, 0>(sw.w_o, s_x, S.z, S.y, D, D);
        grid.sync();

        block_layernorm_to_smem<D>(S.y, sw.ln2_w, sw.ln2_b, s_x, s_red);
        grid_gemv_hw_f4<0, 1>(sw.w_ff1, s_x, nullptr, S.ff_g, FFN_L1, D);
        grid.sync();

        for (int i = tid; i < FFN_L1; i += BLOCK_THREADS) s_x[i] = S.ff_g[i];
        __syncthreads();
        grid_gemv_f4<1, 0>(sw.w_ff2_l1, s_x, S.y, S.z, D, FFN_L1);
        grid.sync();
    }

    // Save next-token boundary & prev_pf_pc state (independent of Loop 2!)
    // Also compute h_exit1 = out_ln(S.z) -> S.h_exit
    if (bid == 0) {
        block_layernorm_to_smem<D>(S.z, W.out_ln_w, W.out_ln_b, s_x, s_red);
        for (int i = tid; i < D; i += BLOCK_THREADS) S.h_exit[i] = s_x[i];
    } else if (bid == 1 && tid == 0) {
        int cls = S.cur_close[0];
        if (cls == 2) { S.hier_meta[2] = 1; S.hier_meta[3] = 1; }
        else if (cls == 1) { S.hier_meta[3] = 1; }
        S.prev_pf_pc[0] = S.cur_pf_pc[0];
        S.prev_pf_pc[1] = S.cur_pf_pc[1];
    }
    grid.sync();

    // 6. Stopper -> optional Loop 2 -> Vocab proj + argmax
    finish_from_h_exit1_coop(grid, W, S, s_x, s_red, n_ctx, dynamic_mode, lambda_08b, write_logits);
}

// ============================================================
// Prefill kernels (T <= 512)
// ============================================================

__global__ void pf_scatter_kv_h4_kernel(
    const float* __restrict__ qkv, int stride, int k_off, int v_off,
    float* __restrict__ kc, float* __restrict__ vc, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D, i = idx % D;
    int h = i / HD, d = i % HD;
    size_t dst = ((size_t)h * L_MAX + t) * HD + d;
    kc[dst] = qkv[(size_t)t * stride + k_off + i];
    vc[dst] = qkv[(size_t)t * stride + v_off + i];
}

__global__ void pf_causal_attn_h4_kernel(
    const float* __restrict__ q_buf, int q_stride,
    const float* __restrict__ kc, const float* __restrict__ vc,
    const float* __restrict__ pf_log_beta, // nullable (non-null for Loop 2 full prefill)
    const int*   __restrict__ tok_sent,
    const float* __restrict__ log_ns,
    const int*   __restrict__ pf_S_at,
    const int*   __restrict__ pf_cur_scnt,
    float* __restrict__ attn_out,
    int T
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_q[HD];
    if (tid < HD) s_q[tid] = q_buf[(size_t)t * q_stride + h * HD + tid];
    __syncthreads();

    const float* kch = kc + (size_t)h * L_MAX * HD;
    const float* vch = vc + (size_t)h * L_MAX * HD;
    const float* lbh = pf_log_beta ? (pf_log_beta + ((size_t)t * H + h) * L_MAX) : nullptr;
    int last_sid = pf_S_at ? (pf_S_at[t] - 1) : -1;
    float log_cur_s = pf_cur_scnt ? logf((float)pf_cur_scnt[t]) : 0.0f;

    float m_w = -1e30f, l_w = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int j = warp; j <= t; j += 4) {
        const float* kj = kch + (size_t)j * HD;
        const float* vj = vch + (size_t)j * HD;
        float dot = fmaf(s_q[lane], kj[lane], s_q[lane + 32] * kj[lane + 32]);
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffff, dot, 0) * SCALE;
        if (lbh != nullptr) {
            int sid = tok_sent[j];
            float lns = (sid == last_sid) ? log_cur_s : log_ns[sid];
            sc += lbh[sid] - lns;
        }
        float new_m = fmaxf(m_w, sc);
        float alpha = expf(m_w - new_m);
        float beta = expf(sc - new_m);
        l_w = l_w * alpha + beta;
        o0 = o0 * alpha + beta * vj[lane];
        o1 = o1 * alpha + beta * vj[lane + 32];
        m_w = new_m;
    }

    __shared__ float s_wm[4], s_wl[4], s_wo[4][HD];
    if (lane == 0) { s_wm[warp] = m_w; s_wl[warp] = l_w; }
    s_wo[warp][lane] = o0; s_wo[warp][lane + 32] = o1;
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

__global__ void pf_bhead_probs_kernel(
    const float* __restrict__ h_bh,   // [T, D]
    const float* __restrict__ qk,     // [T, 4*32]
    const float* __restrict__ w1, const float* __restrict__ w2,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    float* __restrict__ pf_pfine, float* __restrict__ pf_pcoarse, int* __restrict__ pf_close,
    float* __restrict__ prev_k1, float* __restrict__ prev_k2, float* __restrict__ prev_pf_pc,
    int T
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int tp = (t == 0) ? 0 : (t - 1);
    const float* q1 = qk + (size_t)t * 128;
    const float* k1p = qk + (size_t)tp * 128 + 32;
    const float* q2 = qk + (size_t)t * 128 + 64;
    const float* k2p = qk + (size_t)tp * 128 + 96;
    float dot1 = 0.0f, nq1 = 0.0f, nk1 = 0.0f;
    float dot2 = 0.0f, nq2 = 0.0f, nk2 = 0.0f;
    for (int i = 0; i < BH_DIM; ++i) {
        dot1 = fmaf(q1[i], k1p[i], dot1); nq1 = fmaf(q1[i], q1[i], nq1); nk1 = fmaf(k1p[i], k1p[i], nk1);
        dot2 = fmaf(q2[i], k2p[i], dot2); nq2 = fmaf(q2[i], q2[i], nq2); nk2 = fmaf(k2p[i], k2p[i], nk2);
    }
    const float* ht = h_bh + (size_t)t * D;
    float lin1 = 0.0f, lin2 = 0.0f;
    for (int i = 0; i < D; ++i) { lin1 = fmaf(ht[i], w1[i], lin1); lin2 = fmaf(ht[i], w2[i], lin2); }
    float cos1 = dot1 / (sqrtf(nq1 + COS_EPS) * sqrtf(nk1 + COS_EPS));
    float cos2 = dot2 / (sqrtf(nq2 + COS_EPS) * sqrtf(nk2 + COS_EPS));
    float p1 = 1.0f / (1.0f + expf(-(alpha[0] * 0.5f * (1.0f - cos1) + beta[0] + lin1)));
    float p2 = 1.0f / (1.0f + expf(-(alpha[1] * 0.5f * (1.0f - cos2) + beta[1] + lin2)));
    float pc = p2;
    float pf = p1 + p2 - p1 * p2;
    pf_pfine[t] = pf;
    pf_pcoarse[t] = pc;
    pf_close[t] = (p2 > 0.5f) ? 2 : ((p1 > 0.5f) ? 1 : 0);

    if (t == T - 1) {
        const float* k1_last = qk + (size_t)t * 128 + 32;
        const float* k2_last = qk + (size_t)t * 128 + 96;
        for (int i = 0; i < BH_DIM; ++i) { prev_k1[i] = k1_last[i]; prev_k2[i] = k2_last[i]; }
        prev_pf_pc[0] = pf;
        prev_pf_pc[1] = pc;
    }
}

// Single block (256 threads = 1 thread per d in 0..255): scan t=0..T-1 to build all closed & partial hierarchy arrays
__global__ void pf_build_hierarchy_kernel(State S, int T) {
    int d_all = threadIdx.x; // 0..255
    int h = d_all / HD;
    int d = d_all % HD;

    int P = 0, Sn = 0, nnp = 1, nns = 1;
    int pcnt = 0, scnt = 0;
    float pks = 0.0f, pvs = 0.0f, sks = 0.0f, svs = 0.0f;

    for (int t = 0; t < T; ++t) {
        if (nnp) {
            P++; pcnt = 0; pks = 0.0f; pvs = 0.0f; nnp = 0;
        }
        int cur_p = P - 1;
        if (nns) {
            if (d_all == 0) S.sent_parent[Sn] = cur_p;
            Sn++; scnt = 0; sks = 0.0f; svs = 0.0f; nns = 0;
        }
        int cur_s = Sn - 1;
        pcnt++; scnt++;

        size_t w_off = ((size_t)h * L_MAX + t) * HD + d;
        pks += S.word_k[0][w_off]; pvs += S.word_v[0][w_off];
        sks += S.word_k[1][w_off]; svs += S.word_v[1][w_off];

        float inv_pc = 1.0f / (float)pcnt;
        float inv_sc = 1.0f / (float)scnt;
        float pkm = pks * inv_pc, pvm = pvs * inv_pc;
        float skm = sks * inv_sc, svm = svs * inv_sc;

        S.pf_cur_pk[(size_t)t * D + d_all] = pkm;
        S.pf_cur_pv[(size_t)t * D + d_all] = pvm;
        S.pf_cur_sk[(size_t)t * D + d_all] = skm;
        S.pf_cur_sv[(size_t)t * D + d_all] = svm;

        size_t p_off = ((size_t)h * L_MAX + cur_p) * HD + d;
        size_t s_off = ((size_t)h * L_MAX + cur_s) * HD + d;
        S.para_k_sum[p_off] = pks; S.para_v_sum[p_off] = pvs;
        S.para_k_mean[p_off] = pkm; S.para_v_mean[p_off] = pvm;
        S.sent_k_sum[s_off] = sks; S.sent_v_sum[s_off] = svs;
        S.sent_k_mean[s_off] = skm; S.sent_v_mean[s_off] = svm;

        if (d_all == 0) {
            S.para_cnt[cur_p] = pcnt;
            S.sent_cnt[cur_s] = scnt;
            S.log_np[cur_p] = logf((float)pcnt);
            S.log_ns[cur_s] = logf((float)scnt);
            S.tok_sent[t] = cur_s;
            S.pf_P_at[t] = P;
            S.pf_S_at[t] = Sn;
            S.pf_cur_pcnt[t] = pcnt;
            S.pf_cur_scnt[t] = scnt;
        }

        int cls = S.pf_close[t];
        if (cls == 2) { nnp = 1; nns = 1; }
        else if (cls == 1) { nns = 1; }
    }

    if (d_all == 0) {
        S.hier_meta[0] = P;
        S.hier_meta[1] = Sn;
        S.hier_meta[2] = nnp;
        S.hier_meta[3] = nns;
        S.cur_close[0] = S.pf_close[T - 1];
    }
}

__global__ void add_step_emb_batch_kernel(const float* __restrict__ src, const float* __restrict__ se, float* __restrict__ dst, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) dst[idx] = src[idx] + se[idx % D];
}

// Prefill Coarse Attention: grid(T, H), block(128)
__global__ void pf_coarse_attn_kernel(State S, int T) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int P = S.pf_P_at[t];
    __shared__ float s_q[HD];
    __shared__ float s_sc[L_MAX];
    if (tid < HD) s_q[tid] = S.pf_qkv[(size_t)t * D + h * HD + tid];
    __syncthreads();

    const float* pk = S.para_k_mean + (size_t)h * L_MAX * HD;
    const float* pv = S.para_v_mean + (size_t)h * L_MAX * HD;
    const float* cur_pk = S.pf_cur_pk + (size_t)t * D + h * HD;
    const float* cur_pv = S.pf_cur_pv + (size_t)t * D + h * HD;

    for (int p = warp; p < P; p += 4) {
        const float* kp = (p == P - 1) ? cur_pk : (pk + (size_t)p * HD);
        float lnp = (p == P - 1) ? logf((float)S.pf_cur_pcnt[t]) : S.log_np[p];
        float dot = fmaf(s_q[lane], kp[lane], s_q[lane + 32] * kp[lane + 32]);
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[p] = dot * SCALE + lnp;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e30f;
        for (int p = 0; p < P; ++p) mx = fmaxf(mx, s_sc[p]);
        float sum_e = 0.0f;
        for (int p = 0; p < P; ++p) sum_e += expf(s_sc[p] - mx);
        float log_z = mx + logf(sum_e);
        float ent = 0.0f;
        float* la = S.pf_log_alpha + ((size_t)t * H + h) * L_MAX;
        for (int p = 0; p < P; ++p) {
            float lp = s_sc[p] - log_z;
            float pr = expf(lp);
            la[p] = lp;
            s_sc[p] = pr;
            ent -= pr * lp;
        }
        if (t == T - 1) S.ent_h[h] = ent * INV_LN2_F;
        // atomicAdd to pf_ent_p[t]
        atomicAdd(&S.pf_ent_p[t], 0.25f * ent * INV_LN2_F);
    }
    __syncthreads();

    if (tid < HD) {
        float a_m = 0.0f;
        for (int p = 0; p < P - 1; ++p) a_m = fmaf(s_sc[p], pv[(size_t)p * HD + tid], a_m);
        a_m = fmaf(s_sc[P - 1], cur_pv[tid], a_m);
        S.pf_attn[(size_t)t * D + h * HD + tid] = a_m;
    }
}

// Prefill Fine Attention: grid(T, H), block(128)
__global__ void pf_fine_attn_kernel(State S, int T) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int P = S.pf_P_at[t];
    int Sn = S.pf_S_at[t];
    __shared__ float s_q[HD];
    __shared__ float s_sc[L_MAX];
    if (tid < HD) s_q[tid] = S.pf_qkv[(size_t)t * D + h * HD + tid];
    __syncthreads();

    const float* sk = S.sent_k_mean + (size_t)h * L_MAX * HD;
    const float* sv = S.sent_v_mean + (size_t)h * L_MAX * HD;
    const float* cur_sk = S.pf_cur_sk + (size_t)t * D + h * HD;
    const float* cur_sv = S.pf_cur_sv + (size_t)t * D + h * HD;
    const float* la = S.pf_log_alpha + ((size_t)t * H + h) * L_MAX;
    float log_cur_pcnt = logf((float)S.pf_cur_pcnt[t]);
    float log_cur_scnt = logf((float)S.pf_cur_scnt[t]);

    for (int s = warp; s < Sn; s += 4) {
        const float* ks = (s == Sn - 1) ? cur_sk : (sk + (size_t)s * HD);
        int sp = S.sent_parent[s];
        float lns = (s == Sn - 1) ? log_cur_scnt : S.log_ns[s];
        float lnp = (sp == P - 1) ? log_cur_pcnt : S.log_np[sp];
        float dot = fmaf(s_q[lane], ks[lane], s_q[lane + 32] * ks[lane + 32]);
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[s] = dot * SCALE + la[sp] + lns - lnp;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < Sn; ++s) mx = fmaxf(mx, s_sc[s]);
        float sum_e = 0.0f;
        for (int s = 0; s < Sn; ++s) sum_e += expf(s_sc[s] - mx);
        float log_z = mx + logf(sum_e);
        float ent = 0.0f;
        float* lb = S.pf_log_beta + ((size_t)t * H + h) * L_MAX;
        float* lb_dec = S.log_beta + (size_t)h * L_MAX;
        for (int s = 0; s < Sn; ++s) {
            float lp = s_sc[s] - log_z;
            float pr = expf(lp);
            lb[s] = lp;
            if (t == T - 1) lb_dec[s] = lp;
            s_sc[s] = pr;
            ent -= pr * lp;
        }
        if (t == T - 1) S.ent_h[4 + h] = ent * INV_LN2_F;
        atomicAdd(&S.pf_ent_s[t], 0.25f * ent * INV_LN2_F);
    }
    __syncthreads();

    if (tid < HD) {
        float a_m = 0.0f;
        for (int s = 0; s < Sn - 1; ++s) a_m = fmaf(s_sc[s], sv[(size_t)s * HD + tid], a_m);
        a_m = fmaf(s_sc[Sn - 1], cur_sv[tid], a_m);
        S.pf_attn[(size_t)t * D + h * HD + tid] = a_m;
    }
}

// Single block (256 threads): causal EMA over t=0..T-1 inplace on pf_attn, saving last state to S.ema[u]
__global__ void pf_ema_kernel(float* __restrict__ pf_attn, const float* __restrict__ gate, float* __restrict__ ema_dst, int T) {
    int d = threadIdx.x;
    float s_cur = 0.0f;
    for (int t = 0; t < T; ++t) {
        float a_m = pf_attn[(size_t)t * D + d];
        if (t == 0) {
            s_cur = a_m;
        } else {
            float g_t = gate[t - 1];
            s_cur = fmaf(g_t, a_m, (1.0f - g_t) * s_cur);
        }
        pf_attn[(size_t)t * D + d] = (1.0f - EMA_GAMMA) * a_m + EMA_GAMMA * s_cur;
    }
    ema_dst[d] = s_cur;
}

// Cooperative kernel to finish ONLY the last token t = T-1 of Prefill (u=1 O+FFN512 -> Stopper -> optional Loop2 -> Vocab+argmax)
__global__ void prefill_finish_last_coop_kernel(
    Weights W,
    State S,
    int T,
    int dynamic_mode,
    float lambda_08b,
    int write_logits
) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_x[FFN_L2];
    __shared__ float s_red[4];

    // Load z_u0[T-1] -> S.z and attn_u1[T-1] -> s_x
    int last = T - 1;
    if (bid == 0) {
        for (int i = tid; i < D; i += BLOCK_THREADS) S.z[i] = S.pf_z[(size_t)last * D + i];
    }
    for (int i = tid; i < D; i += BLOCK_THREADS) s_x[i] = S.pf_attn[(size_t)last * D + i];
    grid.sync();

    const SharedWeights& sw = W.shd[1];
    grid_gemv_hw_f4<1, 0>(sw.w_o, s_x, S.z, S.y, D, D);
    grid.sync();

    block_layernorm_to_smem<D>(S.y, sw.ln2_w, sw.ln2_b, s_x, s_red);
    grid_gemv_hw_f4<0, 1>(sw.w_ff1, s_x, nullptr, S.ff_g, FFN_L1, D);
    grid.sync();

    for (int i = tid; i < FFN_L1; i += BLOCK_THREADS) s_x[i] = S.ff_g[i];
    __syncthreads();
    grid_gemv_f4<1, 0>(sw.w_ff2_l1, s_x, S.y, S.z, D, FFN_L1);
    grid.sync();

    if (bid == 0) {
        block_layernorm_to_smem<D>(S.z, W.out_ln_w, W.out_ln_b, s_x, s_red);
        for (int i = tid; i < D; i += BLOCK_THREADS) S.h_exit[i] = s_x[i];
    }
    grid.sync();

    finish_from_h_exit1_coop(grid, W, S, s_x, s_red, T, dynamic_mode, lambda_08b, write_logits);
}

// Batch stopper for full_logits STEP 0 verification
__global__ void pf_batch_stopper_kernel(
    Weights W, State S, int T, int dynamic_mode, float lambda_08b
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    if (!dynamic_mode) {
        if (tid == 0) S.pf_do_l2[t] = 1;
        return;
    }
    __shared__ float s_feat[STOP_IN];
    __shared__ float s_hid[STOP_HID];
    for (int i = tid; i < D; i += blockDim.x) s_feat[i] = S.pf_h[(size_t)t * D + i];
    if (tid == 0) { s_feat[256] = S.pf_ent_p[t]; s_feat[257] = S.pf_ent_s[t]; }
    __syncthreads();
    if (tid < STOP_HID) {
        const float* wrow = W.st_fc1_w + (size_t)tid * STOP_IN;
        float acc = W.st_fc1_b[tid];
        for (int k = 0; k < STOP_IN; ++k) acc = fmaf(wrow[k], s_feat[k], acc);
        s_hid[tid] = gelu_f(acc);
    }
    __syncthreads();
    if (tid == 0) {
        float s0 = W.st_fc2_b[0], s1 = W.st_fc2_b[1];
        for (int j = 0; j < STOP_HID; ++j) {
            s0 = fmaf(W.st_fc2_w[j], s_hid[j], s0);
            s1 = fmaf(W.st_fc2_w[STOP_HID + j], s_hid[j], s1);
        }
        float dc = 4718592.0f + 2048.0f * (float)(t + 1);
        S.pf_do_l2[t] = ((s1 - s0) > lambda_08b * dc) ? 1 : 0;
    }
}

__global__ void pf_select_h_exit_kernel(
    const float* __restrict__ h_l1, const float* __restrict__ h_l2,
    const int* __restrict__ do_l2, float* __restrict__ h_out, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * D) {
        int t = idx / D;
        h_out[idx] = do_l2[t] ? h_l2[idx] : h_l1[idx];
    }
}

__global__ void argmax_v_r8_kernel(const float* __restrict__ logits, int* __restrict__ out_info) {
    int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < V; i += 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_info[0] = si[0];
}

struct StepResult {
    int tok;
    int do_loop2;
    int ps_rows;
    int close;
};

class Engine {
public:
    float* d_weights = nullptr;
    Weights W{};
    State S{};
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    int* h_out_info_pinned = nullptr;
    int cur_pos = 0;
    bool dynamic_mode = false;
    float lambda_08b = 0.0f;

    void init(const std::string& bin_path, bool dyn, float lam) {
        dynamic_mode = dyn;
        lambda_08b = lam;
        std::vector<float> h_w;
        read_bin_f32(bin_path, h_w, TOTAL_FLOATS);
        CUDA_CHECK(cudaMalloc(&d_weights, TOTAL_FLOATS * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_weights, h_w.data(), TOTAL_FLOATS * sizeof(float), cudaMemcpyHostToDevice));

        const float* p = d_weights;
        W.pe = p;       p += (size_t)L_MAX * D;
        W.step_emb = p; p += 2 * D;
        W.emb = p;      p += (size_t)V * D;

        W.bot.ln1_w = p; p += D;
        W.bot.ln1_b = p; p += D;
        W.bot.w_qkv = p; p += (size_t)3 * D * D;
        W.bot.w_o   = p; p += (size_t)D * D;
        W.bot.ln2_w = p; p += D;
        W.bot.ln2_b = p; p += D;
        W.bot.w_ff1 = p; p += (size_t)FFN_BOT * D;
        W.bot.w_ff2 = p; p += (size_t)D * FFN_BOT;

        for (int u = 0; u < 2; ++u) {
            W.shd[u].ln1_w    = p; p += D;
            W.shd[u].ln1_b    = p; p += D;
            W.shd[u].w_q      = p; p += (size_t)D * D;
            W.shd[u].w_kv     = p; p += (size_t)2 * D * D;
            W.shd[u].w_o      = p; p += (size_t)D * D;
            W.shd[u].ln2_w    = p; p += D;
            W.shd[u].ln2_b    = p; p += D;
            W.shd[u].w_ff1    = p; p += (size_t)FFN_L2 * D;
            W.shd[u].w_ff2_l1 = p; p += (size_t)D * FFN_L1;
            W.shd[u].w_ff2    = p; p += (size_t)D * FFN_L2;
        }
        W.out_ln_w = p; p += D;
        W.out_ln_b = p; p += D;

        W.bh_ln_w  = p; p += D;
        W.bh_ln_b  = p; p += D;
        W.bh_wq1   = p; p += (size_t)BH_DIM * D;
        W.bh_wk1   = p; p += (size_t)BH_DIM * D;
        W.bh_wq2   = p; p += (size_t)BH_DIM * D;
        W.bh_wk2   = p; p += (size_t)BH_DIM * D;
        W.bh_w1    = p; p += D;
        W.bh_w2    = p; p += D;
        W.bh_alpha = p; p += 2;
        W.bh_beta  = p; p += 2;

        W.st_fc1_w = p; p += (size_t)STOP_HID * STOP_IN;
        W.st_fc1_b = p; p += STOP_HID;
        W.st_fc2_w = p; p += (size_t)2 * STOP_HID;
        W.st_fc2_b = p; p += 2;

        size_t kv_sz = (size_t)H * L_MAX * HD * sizeof(float);
        CUDA_CHECK(cudaMalloc(&S.bot_k, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.bot_v, kv_sz));
        for (int u = 0; u < 2; ++u) {
            CUDA_CHECK(cudaMalloc(&S.word_k[u], kv_sz));
            CUDA_CHECK(cudaMalloc(&S.word_v[u], kv_sz));
            CUDA_CHECK(cudaMalloc(&S.ema[u], D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&S.shd_kv[u], 2 * D * sizeof(float)));
        }
        CUDA_CHECK(cudaMalloc(&S.para_k_sum, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.para_v_sum, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.para_k_mean, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.para_v_mean, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.sent_k_sum, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.sent_v_sum, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.sent_k_mean, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.sent_v_mean, kv_sz));
        CUDA_CHECK(cudaMalloc(&S.para_cnt, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.sent_cnt, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.log_np, L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.log_ns, L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.sent_parent, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.tok_sent, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.prev_k1, BH_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.prev_k2, BH_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.prev_pf_pc, 2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.hier_meta, 4 * sizeof(int)));

        CUDA_CHECK(cudaMalloc(&S.z, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.z_bot, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.y, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.qkv, 3 * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.attn_out, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.ff_g, FFN_L2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.h_exit, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.log_alpha, (size_t)H * L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.log_beta, (size_t)H * L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.ent_h, 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.attn_part, (size_t)H * 15 * (HD + 2) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.argmax_val, GRID_BLOCKS * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.argmax_idx, GRID_BLOCKS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.do_loop2, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.cur_pf_pc, 2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.cur_close, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.logits, (size_t)L_MAX * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.out_info, 4 * sizeof(int)));

        // Prefill scratch
        CUDA_CHECK(cudaMalloc(&S.pf_toks, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_z, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_zbot, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_h, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_qkv, (size_t)L_MAX * 3 * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_attn, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_y, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_ff, (size_t)L_MAX * FFN_L2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_b_qk, (size_t)L_MAX * 4 * BH_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_pfine, L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_pcoarse, L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_close, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_P_at, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_S_at, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_cur_pcnt, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_cur_scnt, L_MAX * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&S.pf_cur_pk, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_cur_pv, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_cur_sk, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_cur_sv, (size_t)L_MAX * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_log_alpha, (size_t)L_MAX * H * L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_log_beta, (size_t)L_MAX * H * L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_ent_p, L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_ent_s, L_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&S.pf_do_l2, L_MAX * sizeof(int)));

        CUDA_CHECK(cudaHostAlloc(&h_out_info_pinned, 4 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        int maxBlocks = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocks, decode_step_coop_kernel, BLOCK_THREADS, 0));
        if (maxBlocks * 30 < GRID_BLOCKS) {
            fprintf(stderr, "R8-K2 decode coop occupancy too low: %d blocks/SM\n", maxBlocks);
            exit(1);
        }
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocks, prefill_finish_last_coop_kernel, BLOCK_THREADS, 0));
        if (maxBlocks * 30 < GRID_BLOCKS) {
            fprintf(stderr, "R8-K2 prefill_finish coop occupancy too low: %d blocks/SM\n", maxBlocks);
            exit(1);
        }
    }

    void reset() {
        cur_pos = 0;
    }

    StepResult prefill(const int* h_toks, int T, bool full_logits = false) {
        cur_pos = 0;
        CUDA_CHECK(cudaMemcpyAsync(S.pf_toks, h_toks, (size_t)T * sizeof(int), cudaMemcpyHostToDevice, stream));
        int td = T * D;
        emb_pe_batch_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_toks, W.emb, W.pe, S.pf_z, T, D);

        // 1. Bottom layer (T batch)
        layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, W.bot.ln1_w, W.bot.ln1_b, S.pf_h, T, D);
        sgemm_nt(cublas, T, 3 * D, D, S.pf_h, D, W.bot.w_qkv, D, S.pf_qkv, 3 * D);
        pf_scatter_kv_h4_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_qkv, 3 * D, D, 2 * D, S.bot_k, S.bot_v, T);
        pf_causal_attn_h4_kernel<<<dim3(T, H), 128, 0, stream>>>(S.pf_qkv, 3 * D, S.bot_k, S.bot_v, nullptr, nullptr, nullptr, nullptr, nullptr, S.pf_attn, T);
        CUDA_CHECK(cudaMemcpyAsync(S.pf_y, S.pf_z, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        sgemm_nt(cublas, T, D, D, S.pf_attn, D, W.bot.w_o, D, S.pf_y, D, 1.0f, 1.0f);
        layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_y, W.bot.ln2_w, W.bot.ln2_b, S.pf_h, T, D);
        sgemm_nt(cublas, T, FFN_BOT, D, S.pf_h, D, W.bot.w_ff1, D, S.pf_ff, FFN_BOT);
        gelu_inplace_kernel<<<(T * FFN_BOT + 255) / 256, 256, 0, stream>>>(S.pf_ff, T * FFN_BOT);
        CUDA_CHECK(cudaMemcpyAsync(S.pf_zbot, S.pf_y, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        sgemm_nt(cublas, T, D, FFN_BOT, S.pf_ff, FFN_BOT, W.bot.w_ff2, FFN_BOT, S.pf_zbot, D, 1.0f, 1.0f);

        // 2. Boundary head (T batch)
        layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_zbot, W.bh_ln_w, W.bh_ln_b, S.pf_h, T, D);
        // bh_wq1, wk1, wq2, wk2 are contiguous in memory: [4*32, D] = [128, 256]!
        sgemm_nt(cublas, T, 4 * BH_DIM, D, S.pf_h, D, W.bh_wq1, D, S.pf_b_qk, 4 * BH_DIM);
        pf_bhead_probs_kernel<<<(T + 127) / 128, 128, 0, stream>>>(
            S.pf_h, S.pf_b_qk, W.bh_w1, W.bh_w2, W.bh_alpha, W.bh_beta,
            S.pf_pfine, S.pf_pcoarse, S.pf_close, S.prev_k1, S.prev_k2, S.prev_pf_pc, T
        );

        // 3. Shared[0, 1] KV (T batch)
        for (int u = 0; u < 2; ++u) {
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_zbot, W.shd[u].ln1_w, W.shd[u].ln1_b, S.pf_h, T, D);
            sgemm_nt(cublas, T, 2 * D, D, S.pf_h, D, W.shd[u].w_kv, D, S.pf_qkv, 2 * D);
            pf_scatter_kv_h4_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_qkv, 2 * D, 0, D, S.word_k[u], S.word_v[u], T);
        }

        // 4. Build hierarchy (1 block, 256 threads)
        pf_build_hierarchy_kernel<<<1, 256, 0, stream>>>(S, T);

        // 5. Loop 1, u=0 (T batch, FFN=512ch)
        CUDA_CHECK(cudaMemsetAsync(S.pf_ent_p, 0, (size_t)T * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(S.pf_ent_s, 0, (size_t)T * sizeof(float), stream));
        add_step_emb_batch_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_zbot, W.step_emb, S.pf_z, T);
        layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, W.shd[0].ln1_w, W.shd[0].ln1_b, S.pf_h, T, D);
        sgemm_nt(cublas, T, D, D, S.pf_h, D, W.shd[0].w_q, D, S.pf_qkv, D);
        pf_coarse_attn_kernel<<<dim3(T, H), 128, 0, stream>>>(S, T);
        pf_ema_kernel<<<1, 256, 0, stream>>>(S.pf_attn, S.pf_pcoarse, S.ema[0], T);
        CUDA_CHECK(cudaMemcpyAsync(S.pf_y, S.pf_z, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        sgemm_nt(cublas, T, D, D, S.pf_attn, D, W.shd[0].w_o, D, S.pf_y, D, 1.0f, 1.0f);
        layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_y, W.shd[0].ln2_w, W.shd[0].ln2_b, S.pf_h, T, D);
        sgemm_nt(cublas, T, FFN_L1, D, S.pf_h, D, W.shd[0].w_ff1, D, S.pf_ff, FFN_L1);
        gelu_inplace_kernel<<<(T * FFN_L1 + 255) / 256, 256, 0, stream>>>(S.pf_ff, T * FFN_L1);
        CUDA_CHECK(cudaMemcpyAsync(S.pf_z, S.pf_y, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        sgemm_nt(cublas, T, D, FFN_L1, S.pf_ff, FFN_L1, W.shd[0].w_ff2_l1, FFN_L1, S.pf_z, D, 1.0f, 1.0f);

        // 6. Loop 1, u=1 Attention + EMA (T batch to propagate ema[1])
        layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, W.shd[1].ln1_w, W.shd[1].ln1_b, S.pf_h, T, D);
        sgemm_nt(cublas, T, D, D, S.pf_h, D, W.shd[1].w_q, D, S.pf_qkv, D);
        pf_fine_attn_kernel<<<dim3(T, H), 128, 0, stream>>>(S, T);
        pf_ema_kernel<<<1, 256, 0, stream>>>(S.pf_attn, S.pf_pfine, S.ema[1], T);

        if (!full_logits) {
            // Exact Memory Separation optimization: only t = T-1 needs u=1 O/FFN, stopper, optional Loop 2, and vocab proj!
            int dyn = dynamic_mode ? 1 : 0;
            int wl = 0;
            void* args[] = { &W, &S, &T, &dyn, &lambda_08b, &wl };
            CUDA_CHECK(cudaLaunchCooperativeKernel(
                (void*)prefill_finish_last_coop_kernel, dim3(GRID_BLOCKS), dim3(BLOCK_THREADS), args, 0, stream));
        } else {
            // Full T-token logits (for STEP 0 verification)
            CUDA_CHECK(cudaMemcpyAsync(S.pf_y, S.pf_z, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            sgemm_nt(cublas, T, D, D, S.pf_attn, D, W.shd[1].w_o, D, S.pf_y, D, 1.0f, 1.0f);
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_y, W.shd[1].ln2_w, W.shd[1].ln2_b, S.pf_h, T, D);
            sgemm_nt(cublas, T, FFN_L1, D, S.pf_h, D, W.shd[1].w_ff1, D, S.pf_ff, FFN_L1);
            gelu_inplace_kernel<<<(T * FFN_L1 + 255) / 256, 256, 0, stream>>>(S.pf_ff, T * FFN_L1);
            CUDA_CHECK(cudaMemcpyAsync(S.pf_z, S.pf_y, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            sgemm_nt(cublas, T, D, FFN_L1, S.pf_ff, FFN_L1, W.shd[1].w_ff2_l1, FFN_L1, S.pf_z, D, 1.0f, 1.0f);

            // h_exit1 -> pf_h
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, W.out_ln_w, W.out_ln_b, S.pf_h, T, D);
            pf_batch_stopper_kernel<<<T, 128, 0, stream>>>(W, S, T, dynamic_mode ? 1 : 0, lambda_08b);
            // Save h_exit1 into pf_zbot (reusing buffer since zbot is no longer needed)
            CUDA_CHECK(cudaMemcpyAsync(S.pf_zbot, S.pf_h, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));

            // Loop 2 over all T tokens
            add_step_emb_batch_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_z, W.step_emb + D, S.pf_z, T);
            for (int u = 0; u < 2; ++u) {
                const SharedWeights& sw = W.shd[u];
                layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, sw.ln1_w, sw.ln1_b, S.pf_h, T, D);
                sgemm_nt(cublas, T, D, D, S.pf_h, D, sw.w_q, D, S.pf_qkv, D);
                pf_causal_attn_h4_kernel<<<dim3(T, H), 128, 0, stream>>>(
                    S.pf_qkv, D, S.word_k[u], S.word_v[u], S.pf_log_beta, S.tok_sent, S.log_ns, S.pf_S_at, S.pf_cur_scnt, S.pf_attn, T);
                CUDA_CHECK(cudaMemcpyAsync(S.pf_y, S.pf_z, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                sgemm_nt(cublas, T, D, D, S.pf_attn, D, sw.w_o, D, S.pf_y, D, 1.0f, 1.0f);
                layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_y, sw.ln2_w, sw.ln2_b, S.pf_h, T, D);
                sgemm_nt(cublas, T, FFN_L2, D, S.pf_h, D, sw.w_ff1, D, S.pf_ff, FFN_L2);
                gelu_inplace_kernel<<<(T * FFN_L2 + 255) / 256, 256, 0, stream>>>(S.pf_ff, T * FFN_L2);
                CUDA_CHECK(cudaMemcpyAsync(S.pf_z, S.pf_y, (size_t)td * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                sgemm_nt(cublas, T, D, FFN_L2, S.pf_ff, FFN_L2, sw.w_ff2, FFN_L2, S.pf_z, D, 1.0f, 1.0f);
            }
            layernorm_batch_kernel<<<T, 128, 0, stream>>>(S.pf_z, W.out_ln_w, W.out_ln_b, S.pf_h, T, D);
            // Select per-token h_exit1 vs h_exit2 into pf_y
            pf_select_h_exit_kernel<<<(td + 255) / 256, 256, 0, stream>>>(S.pf_zbot, S.pf_h, S.pf_do_l2, S.pf_y, T);
            sgemm_nt(cublas, T, V, D, S.pf_y, D, W.emb, D, S.logits, V);
            argmax_v_r8_kernel<<<1, 256, 0, stream>>>(S.logits + (size_t)(T - 1) * V, S.out_info);
        }

        CUDA_CHECK(cudaMemcpyAsync(h_out_info_pinned, S.out_info, 4 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cur_pos = T;
        return { h_out_info_pinned[0], h_out_info_pinned[1], h_out_info_pinned[2], h_out_info_pinned[3] };
    }

    StepResult decode_step(int tok_in, bool write_logits = false) {
        if (cur_pos >= L_MAX) cur_pos = 0;
        int pos = cur_pos;
        int dyn = dynamic_mode ? 1 : 0;
        int wl = write_logits ? 1 : 0;
        void* args[] = { &W, &S, &tok_in, &pos, &dyn, &lambda_08b, &wl };
        CUDA_CHECK(cudaLaunchCooperativeKernel(
            (void*)decode_step_coop_kernel, dim3(GRID_BLOCKS), dim3(BLOCK_THREADS), args, 0, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_out_info_pinned, S.out_info, 4 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cur_pos = pos + 1;
        return { h_out_info_pinned[0], h_out_info_pinned[1], h_out_info_pinned[2], h_out_info_pinned[3] };
    }

    void copy_logits(float* h_dst, int count_tokens = 1) {
        CUDA_CHECK(cudaMemcpy(h_dst, S.logits, (size_t)count_tokens * V * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void copy_pf_meta(int* h_close, int* h_do_l2, int T) {
        CUDA_CHECK(cudaMemcpy(h_close, S.pf_close, (size_t)T * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_do_l2, S.pf_do_l2, (size_t)T * sizeof(int), cudaMemcpyDeviceToHost));
    }

    void destroy() {
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
        if (h_out_info_pinned) cudaFreeHost(h_out_info_pinned);
        cudaFree(d_weights);
        cudaFree(S.bot_k); cudaFree(S.bot_v);
        for (int u = 0; u < 2; ++u) {
            cudaFree(S.word_k[u]); cudaFree(S.word_v[u]);
            cudaFree(S.ema[u]); cudaFree(S.shd_kv[u]);
        }
        cudaFree(S.para_k_sum); cudaFree(S.para_v_sum);
        cudaFree(S.para_k_mean); cudaFree(S.para_v_mean);
        cudaFree(S.sent_k_sum); cudaFree(S.sent_v_sum);
        cudaFree(S.sent_k_mean); cudaFree(S.sent_v_mean);
        cudaFree(S.para_cnt); cudaFree(S.sent_cnt);
        cudaFree(S.log_np); cudaFree(S.log_ns);
        cudaFree(S.sent_parent); cudaFree(S.tok_sent);
        cudaFree(S.prev_k1); cudaFree(S.prev_k2);
        cudaFree(S.prev_pf_pc); cudaFree(S.hier_meta);
        cudaFree(S.z); cudaFree(S.z_bot); cudaFree(S.y);
        cudaFree(S.qkv); cudaFree(S.attn_out); cudaFree(S.ff_g);
        cudaFree(S.h_exit); cudaFree(S.log_alpha); cudaFree(S.log_beta);
        cudaFree(S.ent_h); cudaFree(S.attn_part);
        cudaFree(S.argmax_val); cudaFree(S.argmax_idx);
        cudaFree(S.do_loop2); cudaFree(S.cur_pf_pc); cudaFree(S.cur_close);
        cudaFree(S.logits); cudaFree(S.out_info);
        cudaFree(S.pf_toks); cudaFree(S.pf_z); cudaFree(S.pf_zbot);
        cudaFree(S.pf_h); cudaFree(S.pf_qkv); cudaFree(S.pf_attn);
        cudaFree(S.pf_y); cudaFree(S.pf_ff); cudaFree(S.pf_b_qk);
        cudaFree(S.pf_pfine); cudaFree(S.pf_pcoarse); cudaFree(S.pf_close);
        cudaFree(S.pf_P_at); cudaFree(S.pf_S_at);
        cudaFree(S.pf_cur_pcnt); cudaFree(S.pf_cur_scnt);
        cudaFree(S.pf_cur_pk); cudaFree(S.pf_cur_pv);
        cudaFree(S.pf_cur_sk); cudaFree(S.pf_cur_sv);
        cudaFree(S.pf_log_alpha); cudaFree(S.pf_log_beta);
        cudaFree(S.pf_ent_p); cudaFree(S.pf_ent_s); cudaFree(S.pf_do_l2);
    }
};

} // namespace r8k2
