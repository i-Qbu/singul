"""Consultation 076 (R5 Control + p1-free Zero-Tax Selector):
Extends model_r5 with:
1. R5-HierRand (causal random boundaries drawn purely from train_main empirical chunk-boundary distribution).
2. Exact CPU sequential autograd reference for R5-HierRand (with optional close_override for causality test
   and optional return_ent for verifying CUDA hier_attn_entropy_kernel).
3. Exact FLOPs calculator cost_r5_076 including selector MLP and optional O(P+S) hierarchical entropy cost.
"""
import math
import struct
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

DIR_075 = Path(__file__).resolve().parent.parent / "075"
sys.path.insert(0, str(DIR_075))
import model_r5  # noqa: E402

D = model_r5.D
V = model_r5.V
L = model_r5.L
H = model_r5.H
HD = model_r5.HD
N_BOT = model_r5.N_BOT
N_SHARED = model_r5.N_SHARED
N_LOOP = model_r5.N_LOOP
TOTAL_PARAMS = model_r5.TOTAL_PARAMS
EXIT_WEIGHTS = model_r5.EXIT_WEIGHTS

read = model_r5.read
batch = model_r5.batch
loss = model_r5.loss
R3 = model_r5.R3
load_vocab_bytes = model_r5.load_vocab_bytes
export_vocab_bytes_bin = model_r5.export_vocab_bytes_bin


def splitmix64_u64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def load_rand_templates(bin_path: Path) -> dict:
    with open(bin_path, "rb") as f:
        n_tpl, max_len, seed = struct.unpack("<III", f.read(12))
        data = np.fromfile(f, dtype=np.uint8, count=n_tpl * max_len).reshape(n_tpl, max_len)
    return {"n_tpl": int(n_tpl), "max_len": int(max_len), "seed": int(seed), "data": data}


def cost_r5_076(
    mode: str,
    lengths: np.ndarray,
    para_rows: np.ndarray,
    sent_rows: np.ndarray,
    in_dim: int = 0,
    hidden: int = 0,
    needs_p1: bool = False,
    needs_hier_ent: bool = False,
) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) for R5-HierParent / R5-HierRand with optional selector overhead:
    - Base + loop 1..4 identical to model_r5.cost_r5
    - Selector MLP: (in_dim + 4) * hidden MACs -> 2 * (in_dim + 4) * hidden FLOPs
    - If needs_p1: extra D * V MACs on k > 1 (1st-loop vocab projection tax)
    - If needs_hier_ent: extra H * (P + S) MACs (= 2 * H * (P + S) FLOPs) for loop-1 para+sent attn entropy
      (zero vocab projection; log_alpha/log_beta and probs already computed in loop-1 attention).
    """
    out = model_r5.cost_r5(
        mode="hierparent" if mode == "hierrand" else mode,
        lengths=lengths,
        para_rows=para_rows,
        sent_rows=sent_rows,
        in_dim=in_dim,
        hidden=hidden,
        needs_p1=needs_p1,
    )
    if needs_hier_ent:
        p = np.asarray(para_rows, dtype=np.float64)
        s = np.asarray(sent_rows, dtype=np.float64)
        # H * (P + S) MACs -> 2 * H * (P + S) FLOPs, paid once at loop 1 for all exits k=1..4
        extra_flops = 2.0 * float(H) * (p + s)
        out = out + extra_flops[:, None]
    return out


def forward_r5_rand_sequential(
    net: R3,
    x: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    rand_templates: dict,
    seg_keys: np.ndarray | None = None,
    close_override: np.ndarray | None = None,
    return_ent: bool = False,
):
    """Exact token-by-token CPU sequential reference (autograd-enabled!) for R5-HierRand.
    Uses identical top-down parent-weight propagation as R5-HierParent, but boundaries come
    purely from rand_templates keyed by seg_keys (or seg if seg_keys is None), or close_override (B, T).
    """
    B, T = x.shape
    scale = 1.0 / math.sqrt(HD)
    inv_ln2 = 1.0 / math.log(2.0)

    n_tpl = rand_templates["n_tpl"]
    max_len = rand_templates["max_len"]
    seed = rand_templates["seed"]
    tpl_data = rand_templates["data"]

    all_b_logits = []
    ent_para_all = np.zeros((B, T), dtype=np.float32) if return_ent else None
    ent_sent_all = np.zeros((B, T), dtype=np.float32) if return_ent else None

    for b_idx in range(B):
        bot_kv = [None] * N_BOT
        word_k = [None] * N_SHARED
        word_v = [None] * N_SHARED

        cur_seg = None
        para_k_sum = [[], []]
        para_v_sum = [[], []]
        para_cnt = []
        sent_k_sum = [[], []]
        sent_v_sum = [[], []]
        sent_cnt = []
        sent_parent = []
        tok_sent = []
        need_new_para = True
        need_new_sent = True

        tpl_id = 0
        local_t = 0
        t_logits_per_k = [[] for _ in range(N_LOOP)]

        for t in range(T):
            s_id = int(seg[b_idx, t].item())
            if cur_seg is None or s_id != cur_seg:
                bot_kv = [None] * N_BOT
                word_k = [None] * N_SHARED
                word_v = [None] * N_SHARED
                para_k_sum = [[], []]
                para_v_sum = [[], []]
                para_cnt = []
                sent_k_sum = [[], []]
                sent_v_sum = [[], []]
                sent_cnt = []
                sent_parent = []
                tok_sent = []
                need_new_para = True
                need_new_sent = True
                cur_seg = s_id
                key_val = int(seg_keys[b_idx, t]) if seg_keys is not None else (s_id & 0xFFFFFFFF)
                tpl_id = splitmix64_u64(seed ^ ((key_val * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) % n_tpl
                local_t = 0

            # 1) Bottom layer (causal)
            z = net.emb(x[b_idx:b_idx + 1, t:t + 1]) + net.pe[pos[b_idx:b_idx + 1, t:t + 1]]
            for i, blk in enumerate(net.bottom):
                h = blk.ln(z)
                k_t, v_t = blk.memory(h)
                if bot_kv[i] is None:
                    bot_kv[i] = (k_t, v_t)
                else:
                    bot_kv[i] = (torch.cat([bot_kv[i][0], k_t], dim=2), torch.cat([bot_kv[i][1], v_t], dim=2))
                q_t = blk.split(blk.q(h))
                k_all, v_all = bot_kv[i]
                scores = torch.matmul(q_t, k_all.transpose(-2, -1)) * scale
                probs = F.softmax(scores, dim=-1)
                a = torch.matmul(probs, v_all)
                y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                z = y + blk.ff(y)
            z_bot = z

            # 2) Public memory write ONCE from z_bot
            if need_new_para:
                para_cnt.append(0)
                for u in range(N_SHARED):
                    para_k_sum[u].append(None)
                    para_v_sum[u].append(None)
                need_new_para = False
            cur_p_idx = len(para_cnt) - 1
            if need_new_sent:
                sent_cnt.append(0)
                sent_parent.append(cur_p_idx)
                for u in range(N_SHARED):
                    sent_k_sum[u].append(None)
                    sent_v_sum[u].append(None)
                need_new_sent = False
            cur_s_idx = len(sent_cnt) - 1

            para_cnt[cur_p_idx] += 1
            sent_cnt[cur_s_idx] += 1
            tok_sent.append(cur_s_idx)

            for u, blk in enumerate(net.shared):
                h_mem = blk.ln(z_bot)
                k_w, v_w = blk.memory(h_mem)
                if word_k[u] is None:
                    word_k[u], word_v[u] = k_w, v_w
                else:
                    word_k[u] = torch.cat([word_k[u], k_w], dim=2)
                    word_v[u] = torch.cat([word_v[u], v_w], dim=2)
                if para_k_sum[u][cur_p_idx] is None:
                    para_k_sum[u][cur_p_idx] = k_w
                    para_v_sum[u][cur_p_idx] = v_w
                else:
                    para_k_sum[u][cur_p_idx] = para_k_sum[u][cur_p_idx] + k_w
                    para_v_sum[u][cur_p_idx] = para_v_sum[u][cur_p_idx] + v_w
                if sent_k_sum[u][cur_s_idx] is None:
                    sent_k_sum[u][cur_s_idx] = k_w
                    sent_v_sum[u][cur_s_idx] = v_w
                else:
                    sent_k_sum[u][cur_s_idx] = sent_k_sum[u][cur_s_idx] + k_w
                    sent_v_sum[u][cur_s_idx] = sent_v_sum[u][cur_s_idx] + v_w

            # 3) Shared recursive loops k=0..3 (identical parent-weight propagation)
            log_alpha = None
            log_beta = None
            n_p_t = torch.tensor(para_cnt, dtype=z.dtype, device=z.device).view(1, 1, 1, -1)
            n_s_t = torch.tensor(sent_cnt, dtype=z.dtype, device=z.device).view(1, 1, 1, -1)
            log_n_p = torch.log(n_p_t)
            log_n_s = torch.log(n_s_t)
            sp_idx = torch.tensor(sent_parent, dtype=torch.long, device=z.device)
            ts_idx = torch.tensor(tok_sent, dtype=torch.long, device=z.device)

            for k in range(N_LOOP):
                z = z + net.step_emb[k]
                for u, blk in enumerate(net.shared):
                    h = blk.ln(z)
                    q_t = blk.split(blk.q(h))

                    if k >= 1:
                        k_use = word_k[u]
                        v_use = word_v[u]
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        if k == 1:
                            bias = log_beta[:, :, :, ts_idx] - log_n_s[:, :, :, ts_idx]
                            scores = scores + bias
                        probs = F.softmax(scores, dim=-1)
                    elif u == 0:
                        k_use = torch.cat([para_k_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        v_use = torch.cat([para_v_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                        probs = torch.exp(log_alpha)
                        if return_ent:
                            ent_p = float((-(probs.double() * log_alpha.double())).sum().item()) / (H * math.log(2.0))
                            ent_para_all[b_idx, t] = ent_p
                    else:
                        k_use = torch.cat([sent_k_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        v_use = torch.cat([sent_v_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        bias = log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx]
                        log_beta = F.log_softmax(scores + bias, dim=-1)
                        probs = torch.exp(log_beta)
                        if return_ent:
                            ent_s = float((-(probs.double() * log_beta.double())).sum().item()) / (H * math.log(2.0))
                            ent_sent_all[b_idx, t] = ent_s

                    a = torch.matmul(probs, v_use)
                    y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                    z = y + blk.ff(y)
                t_logits_per_k[k].append(net.project(net.out(z))[0, 0])

            # 4) Close boundaries AFTER position t completes
            if close_override is not None:
                close = int(close_override[b_idx, t])
            else:
                pos_in_tpl = local_t if local_t < max_len else (max_len - 1)
                close = int(tpl_data[tpl_id, pos_in_tpl])
            local_t += 1
            if close == 2:
                need_new_para = True
                need_new_sent = True
            elif close == 1:
                need_new_sent = True

        seq_logits = torch.stack([torch.stack(t_logits_per_k[k], dim=0) for k in range(N_LOOP)], dim=1)
        all_b_logits.append(seq_logits)

    out_logits = torch.stack(all_b_logits, dim=0)
    if return_ent:
        return out_logits, ent_para_all, ent_sent_all
    return out_logits
