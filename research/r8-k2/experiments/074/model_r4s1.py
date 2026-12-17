"""Consultation 074: Model R4-stage1 (Stochastic mixed-depth past KV adaptation during training).
Architecture is IDENTICAL to R3 (d=256, 1 bottom + 2 shared recursive layers, K=4, step_emb,
ramped exit weights [0.10, 0.15, 0.25, 0.50], 3,412,480 params).
Only training-time past KV visibility changes:
- Each position j draws publication depth m_j in {1, 2, 3, 4} independently of target y
  with probabilities [0.30, 0.45, 0.20, 0.05] (mean 2.0).
- At shared layer u, loop k in {0, 1, 2, 3}:
  - Past j < t uses KV[j, min(k, m_j - 1)].
  - Self diagonal j = t ALWAYS uses loop k's own KV[t, k].
  - Future j > t (and different segments) are strictly masked.
  - All 4 loops are computed for all positions to preserve 4-exit supervision,
    while provisional KV for k > m_j - 1 is never published to subsequent positions.
  - Backprop accumulates dK/dV from past j < t back to the actually referenced loop min(k, m_j - 1).
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIR_072 = Path(__file__).resolve().parent.parent / "072"
sys.path.insert(0, str(DIR_072))
import model_r3  # noqa: E402

D = model_r3.D
V = model_r3.V
L = model_r3.L
N_BOT = model_r3.N_BOT
N_SHARED = model_r3.N_SHARED
N_LOOP = model_r3.N_LOOP
TOTAL_PARAMS = model_r3.TOTAL_PARAMS_R3
EXIT_WEIGHTS = model_r3.EXIT_WEIGHTS
PUB_PROBS = (0.30, 0.45, 0.20, 0.05)

read = model_r3.read
batch = model_r3.batch
cost_r3 = model_r3.cost_r3
loss = model_r3.loss
R3 = model_r3.R3
StreamR3 = model_r3.StreamR3


def sample_pub_depths_np(seed: int, step: int, n: int) -> np.ndarray:
    """Deterministic splitmix64-based sampler matching C++ train_r4s1_p40.cu bit-for-bit.
    Returns int32 array of shape (n,) with values in {1, 2, 3, 4} and probs [0.30, 0.45, 0.20, 0.05].
    Thresholds on 53-bit uniform double u in [0, 1): 0.30, 0.75, 0.95.
    """
    with np.errstate(over="ignore"):
        idx = np.arange(n, dtype=np.uint64)
        key = (
            np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
            + np.uint64(step) * np.uint64(0xBF58476D1CE4E5B9)
            + idx * np.uint64(0x94D049BB133111EB)
        )
        z = key + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))
    m = np.ones(n, dtype=np.int32)
    m[u >= 0.30] = 2
    m[u >= 0.75] = 3
    m[u >= 0.95] = 4
    return m


def forward_mixed_kv_sequential(net: R3, x: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, pub_depths: torch.Tensor) -> torch.Tensor:
    """Exact token-by-token sequential reference (autograd-enabled!) for R4-stage1 mixed-depth past KV.
    x, seg, pos, pub_depths: LongTensor (B, T), pub_depths in {1, 2, 3, 4}.
    Returns logits (B, T, 4, V).
    """
    B, T = x.shape
    scale = 1.0 / math.sqrt(D // 4)
    all_b_logits = []

    for b_idx in range(B):
        bot_kv = [None] * N_BOT
        sh_pub_kv = [[None] * N_LOOP for _ in range(N_SHARED)]
        cur_seg = None
        t_logits_per_k = [[] for _ in range(N_LOOP)]

        for t in range(T):
            s_id = int(seg[b_idx, t].item())
            if cur_seg is None or s_id != cur_seg:
                bot_kv = [None] * N_BOT
                sh_pub_kv = [[None] * N_LOOP for _ in range(N_SHARED)]
                cur_seg = s_id

            z = net.emb(x[b_idx:b_idx + 1, t:t + 1]) + net.pe[pos[b_idx:b_idx + 1, t:t + 1]]
            for i, blk in enumerate(net.bottom):
                h = blk.ln(z)
                k_t, v_t = blk.memory(h)  # (1, H, 1, HD)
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

            m_t = int(pub_depths[b_idx, t].item())
            last_pub = [None] * N_SHARED
            for k in range(N_LOOP):
                z = z + net.step_emb[k]
                for u, blk in enumerate(net.shared):
                    h = blk.ln(z)
                    k_own, v_own = blk.memory(h)  # (1, H, 1, HD)
                    if sh_pub_kv[u][k] is None:
                        k_use, v_use = k_own, v_own
                    else:
                        k_use = torch.cat([sh_pub_kv[u][k][0], k_own], dim=2)
                        v_use = torch.cat([sh_pub_kv[u][k][1], v_own], dim=2)
                    q_t = blk.split(blk.q(h))
                    scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                    probs = F.softmax(scores, dim=-1)
                    a = torch.matmul(probs, v_use)
                    y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                    z = y + blk.ff(y)

                    # Publish KV to subsequent positions j' > t ONLY if k < m_t
                    if k < m_t:
                        last_pub[u] = (k_own, v_own)
                    k_pub_add, v_pub_add = last_pub[u]
                    if sh_pub_kv[u][k] is None:
                        sh_pub_kv[u][k] = (k_pub_add, v_pub_add)
                    else:
                        sh_pub_kv[u][k] = (
                            torch.cat([sh_pub_kv[u][k][0], k_pub_add], dim=2),
                            torch.cat([sh_pub_kv[u][k][1], v_pub_add], dim=2),
                        )
                t_logits_per_k[k].append(net.project(net.out(z))[0, 0])  # (V,)

        # Stack to (T, 4, V)
        seq_logits = torch.stack([torch.stack(t_logits_per_k[k], dim=0) for k in range(N_LOOP)], dim=1)
        all_b_logits.append(seq_logits)

    return torch.stack(all_b_logits, dim=0)  # (B, T, 4, V)


def forward_mixed_kv_batched(net: R3, x: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, pub_depths: torch.Tensor) -> torch.Tensor:
    """Fast batched PyTorch implementation (autograd-enabled) using dense matmul + diagonal correction.
    Matches forward_mixed_kv_sequential identically on forward and backward.
    """
    B, T = x.shape
    scale = 1.0 / math.sqrt(D // 4)
    causal_mask = (seg[:, :, None] == seg[:, None, :]).tril().unsqueeze(1)  # (B, 1, T, T)
    diag_idx = torch.arange(T, device=x.device)

    z = net.emb(x) + net.pe[pos]
    for blk in net.bottom:
        h = blk.ln(z)
        kv = blk.memory(h)
        z = blk.update(z, h, kv, causal_mask)

    kv_pub = [None] * N_SHARED
    states = []
    for k in range(N_LOOP):
        z = z + net.step_emb[k]
        pub_mask = (pub_depths > k)[:, None, :, None]  # (B, 1, T, 1)
        for u, blk in enumerate(net.shared):
            h = blk.ln(z)
            q_k = blk.split(blk.q(h))
            k_own, v_own = blk.memory(h)
            if k == 0:
                k_pub, v_pub = k_own, v_own
            else:
                k_prev, v_prev = kv_pub[u]
                k_pub = torch.where(pub_mask, k_own, k_prev)
                v_pub = torch.where(pub_mask, v_own, v_prev)
            kv_pub[u] = (k_pub, v_pub)

            # Dense scores using k_pub, then replace diagonal with own k_own
            S = torch.matmul(q_k, k_pub.transpose(-2, -1)) * scale
            if k > 0:
                diag_own = (q_k * k_own).sum(dim=-1) * scale  # (B, H, T)
                diag_pub = S[:, :, diag_idx, diag_idx]
                eye = torch.eye(T, device=x.device, dtype=S.dtype).view(1, 1, T, T)
                S = S + (diag_own - diag_pub).unsqueeze(-1) * eye

            S = S.masked_fill(~causal_mask, float("-inf"))
            P = F.softmax(S, dim=-1)

            # Dense output using v_pub, then correct diagonal contribution with own v_own
            A = torch.matmul(P, v_pub)
            if k > 0:
                p_diag = P[:, :, diag_idx, diag_idx].unsqueeze(-1)  # (B, H, T, 1)
                A = A + p_diag * (v_own - v_pub)

            y = z + blk.o(A.transpose(1, 2).reshape_as(z))
            z = y + blk.ff(y)
        states.append(net.out(z))

    return net.project(torch.stack(states, dim=2))  # (B, T, 4, V)
