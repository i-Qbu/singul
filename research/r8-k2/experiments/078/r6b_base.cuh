#pragma once
// Shared verified base kernels & host utilities extracted from v3_p40_r5_ctrl_076/train_r5_076.cu
// ---------------- Vocab Bytes & Causal Boundary Scanner ----------------
struct VocabBytes {
    std::vector<int32_t> offsets; // V+1
    std::vector<uint8_t> raw;
};

static VocabBytes load_vocab_bytes(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open vocab_bytes: %s\n", path.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    VocabBytes vb;
    vb.offsets.resize(V + 1);
    f.read((char*)vb.offsets.data(), (size_t)(V + 1) * sizeof(int32_t));
    size_t raw_sz = sz - (size_t)(V + 1) * sizeof(int32_t);
    if ((int32_t)raw_sz != vb.offsets[V]) {
        fprintf(stderr, "Invalid vocab_bytes size: %zu vs %d\n", raw_sz, vb.offsets[V]);
        exit(1);
    }
    vb.raw.resize(raw_sz);
    f.read((char*)vb.raw.data(), raw_sz);
    return vb;
}

static inline int scan_utf8_close(std::vector<uint8_t> &buf, const uint8_t *bytes, int len) {
    if (len <= 0) return 0;
    buf.insert(buf.end(), bytes, bytes + len);
    int close = 0;
    size_t pos = 0;
    size_t n_b = buf.size();
    while (pos < n_b) {
        uint8_t b0 = buf[pos];
        int clen = 1;
        if (b0 < 0x80) {
            if (b0 == 0x0A) close = 2; // '\n'
            else if ((b0 == 0x21 || b0 == 0x3F) && close < 2) close = 1; // '!' '?'
            pos += 1;
            continue;
        } else if ((b0 & 0xE0) == 0xC0) clen = 2;
        else if ((b0 & 0xF0) == 0xE0) clen = 3;
        else if ((b0 & 0xF8) == 0xF0) clen = 4;
        else { pos += 1; continue; }

        if (pos + (size_t)clen > n_b) break;
        bool valid = true;
        for (int k = 1; k < clen; ++k) {
            if ((buf[pos + k] & 0xC0) != 0x80) { valid = false; break; }
        }
        if (!valid) { pos += 1; continue; }
        if (clen == 3) {
            uint8_t b1 = buf[pos + 1], b2 = buf[pos + 2];
            // '。' = E3 80 82, '！' = EF BC 81, '？' = EF BC 9F
            if ((b0 == 0xE3 && b1 == 0x80 && b2 == 0x82) ||
                (b0 == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F))) {
                if (close < 2) close = 1;
            }
        }
        pos += (size_t)clen;
    }
    if (pos > 0) buf.erase(buf.begin(), buf.begin() + pos);
    return close;
}

struct BoundaryHost {
    std::vector<int> para_id, sent_id;
    std::vector<int> para_first, sent_first;
    std::vector<int> sent_parent_para;
    std::vector<int> n_para_closed, n_sent_closed;
    std::vector<int> n_para_open, n_sent_open;
};

static void compute_boundaries_host(
    const VocabBytes &vb,
    const std::vector<int> &hx,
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

    std::vector<uint8_t> utf8_buf;
    utf8_buf.reserve(16);

    for (int b = 0; b < B; ++b) {
        utf8_buf.clear();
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
                utf8_buf.clear();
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

            int tok_id = hx[idx];
            int close = 0;
            if (tok_id > 0 && tok_id < V) {
                int o0 = vb.offsets[tok_id];
                int o1 = vb.offsets[tok_id + 1];
                close = scan_utf8_close(utf8_buf, vb.raw.data() + o0, o1 - o0);
            }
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

// ---------------- Trainer / Engine Struct ----------------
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
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        sd.tokens.resize(sz / 2);
        f.read((char*)sd.tokens.data(), sz);
    }
    {
        std::ifstream f(prefix + ".idx", std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open %s.idx\n", prefix.c_str()); exit(1); }
        size_t sz = (size_t)f.tellg();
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
            int64_t pos_base = std::max(begins, row_start);
            hx[r * T + c] = (t == begins) ? 0 : (int)sd.tokens[t - 1];
            hy[r * T + c] = (int)sd.tokens[t];
            hseg[r * T + c] = seg;
            hpos[r * T + c] = (int)(t - pos_base);
        }
    }
}

template <typename T>
static void read_bin(const std::string &path, std::vector<T> &buf, size_t expected = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    size_t n = sz / sizeof(T);
    if (expected > 0 && n != expected) {
        fprintf(stderr, "Size mismatch %s: got %zu expected %zu\n", path.c_str(), n, expected);
        exit(1);
    }
    buf.resize(n);
    f.read((char*)buf.data(), sz);
}

template <typename T>
static void write_bin(const std::string &path, const T *data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); exit(1); }
    f.write((const char*)data, n * sizeof(T));
}

