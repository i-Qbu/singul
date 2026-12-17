"""Consultation 077 (Astra 072 Step 1: R6a - Universal Causal Learned Discrete Boundaries):
- Zero language/character rules in training and inference.
- Discrete 3-class boundary head from bottom causal state b_i only:
    a_i = W2 GELU(W1 LN(b_i)) + c   (hidden=32, 3 classes: 0=cont, 1=close fine, 2=close fine+coarse)
    p_i = (1 - eps) * softmax(a_i / tau) + eps * rho,   rho = (45, 1, 2) / 48
    g1_i = p_i(1) + p_i(2),   g2_i = p_i(2)
- Closing decision takes effect from the NEXT token write (coarse always implies fine).
- Training gradient: exact unbiased counterfactual 1-position intervention estimator
    grad_cf = (1/N) sum_{selected i} sum_c stopgrad[L_i(c) - Lbar_i] * grad(p_i(c)) / q_i
  with unified loss unit (bits/position) across all paths, plus rate KL and long-span regularizers.
- Exact CPU sequential reference (with rollback/replay state, uniform-score check, and FP64 3^4 enumeration).
"""
import copy
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_076 = Path(__file__).resolve().parent.parent / "076"
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(DIR_076))
import model_r5  # noqa: E402
import model_r5_076 as m76  # noqa: E402

D = model_r5.D
V = model_r5.V
L = model_r5.L
H = model_r5.H
HD = model_r5.HD
N_BOT = model_r5.N_BOT
N_SHARED = model_r5.N_SHARED
N_LOOP = model_r5.N_LOOP
EXIT_WEIGHTS = model_r5.EXIT_WEIGHTS
INV_LN2 = 1.0 / math.log(2.0)

BH_HID = 32
BH_CLASSES = 3
RHO = (45.0 / 48.0, 1.0 / 48.0, 2.0 / 48.0)
RHO_FINE = 3.0 / 48.0    # 1/16 = 0.0625
RHO_COARSE = 2.0 / 48.0  # 1/24 = 0.0416667

TOTAL_PARAMS_BASE = model_r5.TOTAL_PARAMS  # 3,412,480
TOTAL_PARAMS_BHEAD = D + D + BH_HID * D + BH_CLASSES * BH_HID + BH_CLASSES  # 8,803
TOTAL_PARAMS_R6A = TOTAL_PARAMS_BASE + TOTAL_PARAMS_BHEAD  # 3,421,283

read = model_r5.read
batch = model_r5.batch


def schedule_tau_eps(step_0idx: int, total_steps: int, eps_floor: float = 0.01) -> tuple[float, float]:
    """First 75% linear anneal: tau 1.0 -> 0.5, eps 0.10 -> eps_floor; last 25% fixed."""
    anneal = max(1, int(round(0.75 * total_steps)))
    r = min(1.0, float(step_0idx) / float(anneal))
    tau = 1.0 - 0.5 * r
    eps = 0.10 - (0.10 - eps_floor) * r
    return tau, eps


def splitmix64_u64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def pos_rand_u01(seed: int, step: int, b: int, t: int) -> float:
    """Position-deterministic uniform [0, 1) matching CUDA trainer."""
    key = (
        ((seed & 0xFFFFFFFF) * 0x9E3779B97F4A7C15)
        ^ ((step & 0xFFFFFFFF) * 0xBF58476D1CE4E5B9)
        ^ (((b * 1024 + t) & 0xFFFFFFFF) * 0x94D049BB133111EB)
    ) & 0xFFFFFFFFFFFFFFFF
    u = splitmix64_u64(key) >> 11  # 53 bits
    return float(u) * (1.0 / 9007199254740992.0)


class BoundaryHead(nn.Module):
    def __init__(self, seed_head: int | None = None):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.w1 = nn.Linear(D, BH_HID, bias=False)
        self.w2 = nn.Linear(BH_HID, BH_CLASSES, bias=False)
        self.c = nn.Parameter(torch.tensor([math.log(r) for r in RHO], dtype=torch.float32))
        if seed_head is not None:
            g = torch.Generator().manual_seed(seed_head)
            nn.init.normal_(self.w1.weight, mean=0.0, std=0.02, generator=g)
            nn.init.normal_(self.w2.weight, mean=0.0, std=0.02, generator=g)
        else:
            nn.init.normal_(self.w1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.w2.weight, mean=0.0, std=0.02)

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        h = self.ln(b)
        u = self.w1(h)
        g = F.gelu(u)
        return self.w2(g) + self.c


class R6a(nn.Module):
    """R5 base (identical param order & init with seed) + causal BoundaryHead (separate RNG)."""

    def __init__(self, seed: int = 67):
        super().__init__()
        torch.manual_seed(seed)
        self.base = model_r5.R3()
        self.bhead = BoundaryHead(seed_head=seed + 10000)

    def flat_params_np(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in self.parameters()])

    def flat_grads_np(self) -> np.ndarray:
        return np.concatenate([p.grad.detach().cpu().numpy().astype(np.float32).ravel() for p in self.parameters()])

    def load_flat_params_np(self, flat: np.ndarray):
        assert len(flat) == TOTAL_PARAMS_R6A, f"Expected {TOTAL_PARAMS_R6A}, got {len(flat)}"
        off = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)).to(p.dtype))
                off += n
        assert off == TOTAL_PARAMS_R6A


def cost_r6a(
    lengths: np.ndarray,
    para_rows: np.ndarray,
    sent_rows: np.ndarray,
    in_dim: int = 0,
    hidden: int = 0,
    needs_p1: bool = False,
    needs_hier_ent: bool = False,
) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) for R6a including boundary head (D*32 + 32*3 = 8,288 MACs/pos)
    and optional selector overhead.
    """
    out = m76.cost_r5_076(
        mode="hierparent",
        lengths=lengths,
        para_rows=para_rows,
        sent_rows=sent_rows,
        in_dim=in_dim,
        hidden=hidden,
        needs_p1=needs_p1,
        needs_hier_ent=needs_hier_ent,
    )
    bhead_flops = 2.0 * float(D * BH_HID + BH_HID * BH_CLASSES)  # 16,576 FLOPs / pos
    return out + bhead_flops


def compute_probs_from_logits(a: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    rho = torch.tensor(RHO, dtype=a.dtype, device=a.device)
    s = F.softmax(a / tau, dim=-1)
    return (1.0 - eps) * s + eps * rho


def compute_reg_loss(
    p: torch.Tensor,
    seg: torch.Tensor,
    w_rate: float = 0.01,
    w_len: float = 0.01,
) -> tuple[torch.Tensor, dict]:
    """Rate KL + long-span penalty (64 fine, 128 coarse) over valid same-article windows using log1p."""
    dtype = p.dtype
    device = p.device
    B, T, _ = p.shape
    g1 = (p[:, :, 1] + p[:, :, 2]).clamp(1e-7, 1.0 - 1e-7)
    g2 = p[:, :, 2].clamp(1e-7, 1.0 - 1e-7)

    m1 = g1.mean()
    m2 = g2.mean()
    r1 = torch.tensor(RHO_FINE, dtype=dtype, device=device)
    r2 = torch.tensor(RHO_COARSE, dtype=dtype, device=device)
    kl1 = r1 * torch.log(r1 / m1) + (1.0 - r1) * torch.log((1.0 - r1) / (1.0 - m1))
    kl2 = r2 * torch.log(r2 / m2) + (1.0 - r2) * torch.log((1.0 - r2) / (1.0 - m2))
    loss_rate = w_rate * (kl1 + kl2)

    def span_pen(g: torch.Tensor, win: int) -> torch.Tensor:
        if T < win:
            return torch.zeros((), dtype=dtype, device=device)
        log1m = torch.log1p(-g)  # (B, T)
        csum = torch.cat([torch.zeros((B, 1), dtype=dtype, device=device), log1m.cumsum(dim=1)], dim=1)
        win_sum = csum[:, win:] - csum[:, :-win]  # (B, T - win + 1)
        # Valid window iff all tokens in [t-win+1 .. t] have same seg
        seg_np = seg.detach().cpu().numpy()
        valid = np.zeros((B, T - win + 1), dtype=bool)
        for b_i in range(B):
            run = 1
            for t in range(T):
                if t > 0 and seg_np[b_i, t] == seg_np[b_i, t - 1]:
                    run += 1
                else:
                    run = 1
                if t >= win - 1 and run >= win:
                    valid[b_i, t - win + 1] = True
        v_t = torch.from_numpy(valid).to(device=device)
        n_val = int(v_t.sum().item())
        if n_val == 0:
            return torch.zeros((), dtype=dtype, device=device)
        probs_no_close = torch.exp(win_sum[v_t])
        return probs_no_close.mean()

    pen1 = span_pen(g1, 64)
    pen2 = span_pen(g2, 128)
    loss_len = w_len * (pen1 + pen2)
    return loss_rate + loss_len, {
        "loss_rate": float(loss_rate.item()),
        "loss_len": float(loss_len.item()),
        "mean_g1": float(m1.item()),
        "mean_g2": float(m2.item()),
    }


def forward_r6a_bottom_and_head(net: R6a, x: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor):
    """Causal bottom layer + boundary head logits a_i + shared word KV (written ONCE from b_i)."""
    B, T = x.shape
    scale = 1.0 / math.sqrt(HD)
    base = net.base
    dtype = base.emb.weight.dtype

    z = base.emb(x) + base.pe[pos].to(dtype)
    mask = (seg[:, :, None] == seg[:, None, :]).tril().unsqueeze(1)  # (B, 1, T, T)
    for blk in base.bottom:
        h = blk.ln(z)
        q = blk.split(blk.q(h))
        k, v = blk.memory(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        a = torch.matmul(probs, v)
        y = z + blk.o(a.transpose(1, 2).reshape_as(z))
        z = y + blk.ff(y)
    z_bot = z
    a_logits = net.bhead(z_bot)  # (B, T, 3)

    word_k, word_v = [], []
    for blk in base.shared:
        h_mem = blk.ln(z_bot)
        kw, vw = blk.memory(h_mem)
        word_k.append(kw)
        word_v.append(vw)
    return z_bot, a_logits, word_k, word_v


def forward_r6a_upper_sequential(
    net: R6a,
    z_bot: torch.Tensor,
    word_k: list[torch.Tensor],
    word_v: list[torch.Tensor],
    seg: torch.Tensor,
    close_arr: np.ndarray,
    zero_score_test: bool = False,
):
    """Exact sequential upper pass given z_bot, word_k/v, and discrete close_arr (B, T) in {0, 1, 2}.
    Autograd-enabled! Supports both FP32 and FP64.
    """
    B, T, _ = z_bot.shape
    scale = 1.0 / math.sqrt(HD)
    base = net.base
    dtype = z_bot.dtype
    device = z_bot.device

    all_b_logits = []
    max_uniform_err = 0.0

    for b_idx in range(B):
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
        seg_start = 0

        t_logits_per_k = [[] for _ in range(N_LOOP)]

        for t in range(T):
            s_id = int(seg[b_idx, t].item())
            if cur_seg is None or s_id != cur_seg:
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
                seg_start = t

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

            for u in range(N_SHARED):
                kw = word_k[u][b_idx:b_idx + 1, :, t:t + 1, :]
                vw = word_v[u][b_idx:b_idx + 1, :, t:t + 1, :]
                if para_k_sum[u][cur_p_idx] is None:
                    para_k_sum[u][cur_p_idx] = kw
                    para_v_sum[u][cur_p_idx] = vw
                else:
                    para_k_sum[u][cur_p_idx] = para_k_sum[u][cur_p_idx] + kw
                    para_v_sum[u][cur_p_idx] = para_v_sum[u][cur_p_idx] + vw
                if sent_k_sum[u][cur_s_idx] is None:
                    sent_k_sum[u][cur_s_idx] = kw
                    sent_v_sum[u][cur_s_idx] = vw
                else:
                    sent_k_sum[u][cur_s_idx] = sent_k_sum[u][cur_s_idx] + kw
                    sent_v_sum[u][cur_s_idx] = sent_v_sum[u][cur_s_idx] + vw

            n_p_t = torch.tensor(para_cnt, dtype=dtype, device=device).view(1, 1, 1, -1)
            n_s_t = torch.tensor(sent_cnt, dtype=dtype, device=device).view(1, 1, 1, -1)
            log_n_p = torch.log(n_p_t)
            log_n_s = torch.log(n_s_t)
            sp_idx = torch.tensor(sent_parent, dtype=torch.long, device=device)
            ts_idx = torch.tensor(tok_sent, dtype=torch.long, device=device)

            z = z_bot[b_idx:b_idx + 1, t:t + 1, :]
            log_alpha = None
            log_beta = None

            for k in range(N_LOOP):
                z = z + base.step_emb[k]
                for u, blk in enumerate(base.shared):
                    h = blk.ln(z)
                    q_t = blk.split(blk.q(h))

                    if k >= 1:
                        k_use = word_k[u][b_idx:b_idx + 1, :, seg_start:t + 1, :]
                        v_use = word_v[u][b_idx:b_idx + 1, :, seg_start:t + 1, :]
                        scores = torch.zeros((1, H, 1, t - seg_start + 1), dtype=dtype, device=device) if zero_score_test else (torch.matmul(q_t, k_use.transpose(-2, -1)) * scale)
                        if k == 1:
                            bias = log_beta[:, :, :, ts_idx] - log_n_s[:, :, :, ts_idx]
                            scores = scores + bias
                        probs = F.softmax(scores, dim=-1)
                        if zero_score_test and k == 1 and u == 0:
                            n_w = t - seg_start + 1
                            err = float((probs - (1.0 / n_w)).abs().max().item())
                            if err > max_uniform_err:
                                max_uniform_err = err
                    elif u == 0:
                        k_use = torch.cat([para_k_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        v_use = torch.cat([para_v_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        scores = torch.zeros((1, H, 1, len(para_cnt)), dtype=dtype, device=device) if zero_score_test else (torch.matmul(q_t, k_use.transpose(-2, -1)) * scale)
                        log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                        probs = torch.exp(log_alpha)
                    else:
                        k_use = torch.cat([sent_k_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        v_use = torch.cat([sent_v_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        scores = torch.zeros((1, H, 1, len(sent_cnt)), dtype=dtype, device=device) if zero_score_test else (torch.matmul(q_t, k_use.transpose(-2, -1)) * scale)
                        bias = log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx]
                        log_beta = F.log_softmax(scores + bias, dim=-1)
                        probs = torch.exp(log_beta)

                    a = torch.matmul(probs, v_use)
                    y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                    z = y + blk.ff(y)
                t_logits_per_k[k].append(base.project(base.out(z))[0, 0])

            close = int(close_arr[b_idx, t])
            if close == 2:
                need_new_para = True
                need_new_sent = True
            elif close == 1:
                need_new_sent = True

        seq_logits = torch.stack([torch.stack(t_logits_per_k[k], dim=0) for k in range(N_LOOP)], dim=1)
        all_b_logits.append(seq_logits)

    out_logits = torch.stack(all_b_logits, dim=0)
    if zero_score_test:
        return out_logits, max_uniform_err
    return out_logits


def per_pos_weighted_ce_bits(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute per-position 4-exit weighted CE in bits: returns (B, T)."""
    B, T, K, _ = logits.shape
    out = torch.zeros((B, T), dtype=logits.dtype, device=logits.device)
    for k in range(K):
        ce_nat = F.cross_entropy(logits[:, :, k, :].reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
        out = out + EXIT_WEIGHTS[k] * ce_nat * INV_LN2
    return out


class R6aCausalState:
    """Exact token-by-token stateful causal runner supporting snapshot / rollback / replay."""

    def __init__(self, net: R6a):
        self.net = net
        self.reset()

    def reset(self):
        self.t = 0
        self.bot_kv = [None] * N_BOT
        self.word_k = [None] * N_SHARED
        self.word_v = [None] * N_SHARED
        self.para_k_sum = [[], []]
        self.para_v_sum = [[], []]
        self.para_cnt = []
        self.sent_k_sum = [[], []]
        self.sent_v_sum = [[], []]
        self.sent_cnt = []
        self.sent_parent = []
        self.tok_sent = []
        self.need_new_para = True
        self.need_new_sent = True

    def snapshot(self) -> dict:
        return {
            "t": self.t,
            "bot_kv": [(k.clone(), v.clone()) if kv is not None else None for kv in self.bot_kv for (k, v) in ([kv] if kv is not None else [(None, None)])] if self.bot_kv[0] is not None else [None] * N_BOT,
            "word_k": [k.clone() if k is not None else None for k in self.word_k],
            "word_v": [v.clone() if v is not None else None for v in self.word_v],
            "para_k_sum": [[x.clone() for x in row] for row in self.para_k_sum],
            "para_v_sum": [[x.clone() for x in row] for row in self.para_v_sum],
            "para_cnt": list(self.para_cnt),
            "sent_k_sum": [[x.clone() for x in row] for row in self.sent_k_sum],
            "sent_v_sum": [[x.clone() for x in row] for row in self.sent_v_sum],
            "sent_cnt": list(self.sent_cnt),
            "sent_parent": list(self.sent_parent),
            "tok_sent": list(self.tok_sent),
            "need_new_para": self.need_new_para,
            "need_new_sent": self.need_new_sent,
        }

    def restore(self, snap: dict):
        self.t = snap["t"]
        self.bot_kv = [(k.clone(), v.clone()) if kv is not None else None for kv in snap["bot_kv"] for (k, v) in ([kv] if kv is not None else [(None, None)])] if snap["bot_kv"][0] is not None else [None] * N_BOT
        self.word_k = [k.clone() if k is not None else None for k in snap["word_k"]]
        self.word_v = [v.clone() if v is not None else None for v in snap["word_v"]]
        self.para_k_sum = [[x.clone() for x in row] for row in snap["para_k_sum"]]
        self.para_v_sum = [[x.clone() for x in row] for row in snap["para_v_sum"]]
        self.para_cnt = list(snap["para_cnt"])
        self.sent_k_sum = [[x.clone() for x in row] for row in snap["sent_k_sum"]]
        self.sent_v_sum = [[x.clone() for x in row] for row in snap["sent_v_sum"]]
        self.sent_cnt = list(snap["sent_cnt"])
        self.sent_parent = list(snap["sent_parent"])
        self.tok_sent = list(snap["tok_sent"])
        self.need_new_para = snap["need_new_para"]
        self.need_new_sent = snap["need_new_sent"]

    @torch.no_grad()
    def step(self, tok_id: int, pos_id: int, close_override: int | None = None) -> dict:
        scale = 1.0 / math.sqrt(HD)
        base = self.net.base
        x_t = torch.tensor([[tok_id]], dtype=torch.long)
        z = base.emb(x_t) + base.pe[pos_id:pos_id + 1].unsqueeze(0)
        for i, blk in enumerate(base.bottom):
            h = blk.ln(z)
            k_t, v_t = blk.memory(h)
            if self.bot_kv[i] is None:
                self.bot_kv[i] = (k_t, v_t)
            else:
                self.bot_kv[i] = (torch.cat([self.bot_kv[i][0], k_t], dim=2), torch.cat([self.bot_kv[i][1], v_t], dim=2))
            q_t = blk.split(blk.q(h))
            k_all, v_all = self.bot_kv[i]
            scores = torch.matmul(q_t, k_all.transpose(-2, -1)) * scale
            probs = F.softmax(scores, dim=-1)
            a = torch.matmul(probs, v_all)
            y = z + blk.o(a.transpose(1, 2).reshape_as(z))
            z = y + blk.ff(y)
        z_bot = z
        a_i = self.net.bhead(z_bot)[0, 0]  # (3,)
        # Argmax with smallest index on tie
        a_np = a_i.cpu().numpy()
        best_c = 0
        if a_np[1] > a_np[best_c]:
            best_c = 1
        if a_np[2] > a_np[best_c]:
            best_c = 2
        close = int(close_override) if close_override is not None else best_c

        if self.need_new_para:
            self.para_cnt.append(0)
            for u in range(N_SHARED):
                self.para_k_sum[u].append(None)
                self.para_v_sum[u].append(None)
            self.need_new_para = False
        cur_p = len(self.para_cnt) - 1
        if self.need_new_sent:
            self.sent_cnt.append(0)
            self.sent_parent.append(cur_p)
            for u in range(N_SHARED):
                self.sent_k_sum[u].append(None)
                self.sent_v_sum[u].append(None)
            self.need_new_sent = False
        cur_s = len(self.sent_cnt) - 1
        self.para_cnt[cur_p] += 1
        self.sent_cnt[cur_s] += 1
        self.tok_sent.append(cur_s)

        for u, blk in enumerate(base.shared):
            h_mem = blk.ln(z_bot)
            kw, vw = blk.memory(h_mem)
            if self.word_k[u] is None:
                self.word_k[u], self.word_v[u] = kw, vw
            else:
                self.word_k[u] = torch.cat([self.word_k[u], kw], dim=2)
                self.word_v[u] = torch.cat([self.word_v[u], vw], dim=2)
            self.para_k_sum[u][cur_p] = kw if self.para_k_sum[u][cur_p] is None else (self.para_k_sum[u][cur_p] + kw)
            self.para_v_sum[u][cur_p] = vw if self.para_v_sum[u][cur_p] is None else (self.para_v_sum[u][cur_p] + vw)
            self.sent_k_sum[u][cur_s] = kw if self.sent_k_sum[u][cur_s] is None else (self.sent_k_sum[u][cur_s] + kw)
            self.sent_v_sum[u][cur_s] = vw if self.sent_v_sum[u][cur_s] is None else (self.sent_v_sum[u][cur_s] + vw)

        n_p_t = torch.tensor(self.para_cnt, dtype=z.dtype).view(1, 1, 1, -1)
        n_s_t = torch.tensor(self.sent_cnt, dtype=z.dtype).view(1, 1, 1, -1)
        log_n_p = torch.log(n_p_t)
        log_n_s = torch.log(n_s_t)
        sp_idx = torch.tensor(self.sent_parent, dtype=torch.long)
        ts_idx = torch.tensor(self.tok_sent, dtype=torch.long)

        logits_k = []
        log_alpha = None
        log_beta = None
        for k in range(N_LOOP):
            z = z + base.step_emb[k]
            for u, blk in enumerate(base.shared):
                h = blk.ln(z)
                q_t = blk.split(blk.q(h))
                if k >= 1:
                    k_use, v_use = self.word_k[u], self.word_v[u]
                    scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                    if k == 1:
                        scores = scores + (log_beta[:, :, :, ts_idx] - log_n_s[:, :, :, ts_idx])
                    probs = F.softmax(scores, dim=-1)
                elif u == 0:
                    k_use = torch.cat([self.para_k_sum[0][p] / float(self.para_cnt[p]) for p in range(len(self.para_cnt))], dim=2)
                    v_use = torch.cat([self.para_v_sum[0][p] / float(self.para_cnt[p]) for p in range(len(self.para_cnt))], dim=2)
                    scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                    log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                    probs = torch.exp(log_alpha)
                else:
                    k_use = torch.cat([self.sent_k_sum[1][s] / float(self.sent_cnt[s]) for s in range(len(self.sent_cnt))], dim=2)
                    v_use = torch.cat([self.sent_v_sum[1][s] / float(self.sent_cnt[s]) for s in range(len(self.sent_cnt))], dim=2)
                    scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                    log_beta = F.log_softmax(scores + log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx], dim=-1)
                    probs = torch.exp(log_beta)
                a = torch.matmul(probs, v_use)
                y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                z = y + blk.ff(y)
            logits_k.append(base.project(base.out(z))[0, 0].clone())

        if close == 2:
            self.need_new_para = True
            self.need_new_sent = True
        elif close == 1:
            self.need_new_sent = True
        self.t += 1
        return {
            "b": z_bot[0, 0].clone(),
            "a": a_i.clone(),
            "close": close,
            "para_rows": len(self.para_cnt),
            "sent_rows": len(self.sent_cnt),
            "sent_parent": list(self.sent_parent),
            "logits": torch.stack(logits_k, dim=0),  # (4, V)
        }


def cpu_r6a_step_gradients(
    net: R6a,
    x: torch.Tensor,
    y: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    close_z: np.ndarray,
    chosen_i: np.ndarray,
    chosen_q: np.ndarray,
    tau: float,
    eps: float,
    w_rate: float = 0.01,
    w_len: float = 0.01,
) -> dict:
    """Exact CPU autograd reference for 1 R6a training step:
    - Main forward+backward on sampled boundary sequence close_z (loss in bits/pos)
    - Counterfactual 1-position intervention (2 alternate choices per row with shared z_bot & word KV)
    - Rate KL + long-span regularizers
    """
    B, T = x.shape
    N = float(B * T)

    z_bot, a_logits, word_k, word_v = forward_r6a_bottom_and_head(net, x, seg, pos)
    p = compute_probs_from_logits(a_logits, tau, eps)  # (B, T, 3)

    # 1) Main path forward (autograd)
    logits_main = forward_r6a_upper_sequential(net, z_bot, word_k, word_v, seg, close_z)
    l_pos_main = per_pos_weighted_ce_bits(logits_main, y)  # (B, T)
    ce_bits = l_pos_main.mean()

    # 2) Counterfactual 2 alternate choices (no_grad, sharing z_bot and word_k/v)
    cf_surrogate = torch.zeros((), dtype=a_logits.dtype, device=a_logits.device)
    with torch.no_grad():
        l_pos_0 = per_pos_weighted_ce_bits(logits_main.detach().double(), y)
        z_alt1 = close_z.copy()
        z_alt2 = close_z.copy()
        for b_idx in range(B):
            ci = int(chosen_i[b_idx])
            if ci >= 0:
                c0 = int(close_z[b_idx, ci])
                z_alt1[b_idx, ci] = (c0 + 1) % 3
                z_alt2[b_idx, ci] = (c0 + 2) % 3
        logits_alt1 = forward_r6a_upper_sequential(net, z_bot.detach(), [k.detach() for k in word_k], [v.detach() for v in word_v], seg, z_alt1)
        logits_alt2 = forward_r6a_upper_sequential(net, z_bot.detach(), [k.detach() for k in word_k], [v.detach() for v in word_v], seg, z_alt2)
        l_pos_1 = per_pos_weighted_ce_bits(logits_alt1.double(), y)
        l_pos_2 = per_pos_weighted_ce_bits(logits_alt2.double(), y)

    seg_np = seg.detach().cpu().numpy()
    for b_idx in range(B):
        ci = int(chosen_i[b_idx])
        if ci < 0:
            continue
        q_i = float(chosen_q[b_idx])
        c0 = int(close_z[b_idx, ci])
        c1 = (c0 + 1) % 3
        c2 = (c0 + 2) % 3
        # Affected range: t > ci with same seg as ci
        t_end = ci + 1
        while t_end < T and seg_np[b_idx, t_end] == seg_np[b_idx, ci]:
            t_end += 1
        if t_end <= ci + 1:
            continue
        L_vals = [0.0, 0.0, 0.0]
        L_vals[c0] = float(l_pos_0[b_idx, ci + 1:t_end].sum().item())
        L_vals[c1] = float(l_pos_1[b_idx, ci + 1:t_end].sum().item())
        L_vals[c2] = float(l_pos_2[b_idx, ci + 1:t_end].sum().item())
        p_i_det = p[b_idx, ci].detach()
        L_bar = float(p_i_det[0].item() * L_vals[0] + p_i_det[1].item() * L_vals[1] + p_i_det[2].item() * L_vals[2])
        for c in range(3):
            coeff = (L_vals[c] - L_bar) / (N * q_i)
            cf_surrogate = cf_surrogate + coeff * p[b_idx, ci, c]

    # 3) Regularization
    reg_loss, reg_info = compute_reg_loss(p, seg, w_rate=w_rate, w_len=w_len)

    total_obj = ce_bits + cf_surrogate + reg_loss
    total_obj.backward()

    exit_ce_bits = [
        float((F.cross_entropy(logits_main[:, :, k, :].reshape(-1, V), y.reshape(-1)) * INV_LN2).item())
        for k in range(N_LOOP)
    ]
    return {
        "logits_main": logits_main.detach(),
        "ce_bits": float(ce_bits.item()),
        "exit_ce_bits": exit_ce_bits,
        "reg_info": reg_info,
    }
