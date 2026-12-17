"""079 (R7-HNet): Universal Causal Learned Boundaries via H-Net Adjacent Similarity + EMA Smoothing.
- Zero language/character rules, zero punctuation supervision, zero language IDs.
- Independent 2-channel H-Net routing from bottom causal state b_i and b_{i-1} only:
    h_i = LN(b_i)
    q^{(c)}_i = W^{(c)}_q h_i,  k^{(c)}_i = W^{(c)}_k h_i   (dim=32, c in {1: fine, 2: coarse})
    k_prev = k^{(c)}_i at segment start else k^{(c)}_{i-1}
    d^{(c)}_i = 0.5 * (1 - <q^{(c)}_i, k_prev> / (sqrt(||q||^2 + eps) * sqrt(||k_prev||^2 + eps)))
    p^{(c)}_i = sigmoid(alpha_c * d^{(c)}_i + beta_c + w^{(c)T} h_i)
  Nested probability & hard discrete decision (coarse close => fine close):
    p_coarse_i = p^{(2)}_i
    p_fine_i   = p^{(1)}_i + p^{(2)}_i - p^{(1)}_i * p^{(2)}_i
    b_coarse_i = 1[p^{(2)}_i > 0.5],  b_fine_i = 1[p^{(1)}_i > 0.5 or p^{(2)}_i > 0.5]
- Low-variance direct gradient via causal H-Net EMA Smoothing on loop-1 (k=0) coarse & fine attention outputs:
    g_t = 1.0 at segment start else p_eff[t-1]   (u=0: p_coarse, u=1: p_fine)
    s_t = g_t * a_t + (1 - g_t) * s_{t-1}
    a_tilde_t = (1 - gamma) * a_t + gamma * s_t  (gamma = 0.5)
- H-Net Ratio Loss (target N_1 = 16 fine, N_2 = 24 coarse) preventing both collapse and over-closing.
- Strict memory separation: p^{(c)}_i and unit KV summaries depend ONLY on b_i (never on stopping depth).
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

D = model_r5.D          # 256
V = model_r5.V          # 4096
L = model_r5.L          # 512
H = model_r5.H          # 4
HD = model_r5.HD        # 64
N_BOT = model_r5.N_BOT  # 1
N_SHARED = model_r5.N_SHARED  # 2
N_LOOP = model_r5.N_LOOP      # 4
EXIT_WEIGHTS = model_r5.EXIT_WEIGHTS  # (0.10, 0.15, 0.25, 0.50)
INV_LN2 = 1.0 / math.log(2.0)

BH_DIM = 32
COS_EPS = 1e-6
EMA_GAMMA = 0.5
N_FINE = 16.0
N_COARSE = 24.0

TOTAL_PARAMS_BASE = model_r5.TOTAL_PARAMS  # 3,412,480
TOTAL_PARAMS_BHEAD = (
    D + D                   # ln.weight, ln.bias
    + 4 * BH_DIM * D        # wq1, wk1, wq2, wk2
    + 2 * D                 # w1, w2
    + 2 + 2                 # alpha, beta
)  # 33,796
TOTAL_PARAMS_R7 = TOTAL_PARAMS_BASE + TOTAL_PARAMS_BHEAD  # 3,446,276

read = model_r5.read
batch = model_r5.batch


class HNetBoundaryHead(nn.Module):
    def __init__(self, seed_head: int | None = None):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.wq1 = nn.Linear(D, BH_DIM, bias=False)
        self.wk1 = nn.Linear(D, BH_DIM, bias=False)
        self.wq2 = nn.Linear(D, BH_DIM, bias=False)
        self.wk2 = nn.Linear(D, BH_DIM, bias=False)
        self.w1 = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.alpha = nn.Parameter(torch.tensor([8.0, 8.0], dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor([-1.8, -2.1], dtype=torch.float32))
        if seed_head is not None:
            g = torch.Generator().manual_seed(seed_head)
            nn.init.normal_(self.wq1.weight, mean=0.0, std=0.02, generator=g)
            nn.init.normal_(self.wq2.weight, mean=0.0, std=0.02, generator=g)
        else:
            nn.init.normal_(self.wq1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.wq2.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.wk1.weight.copy_(self.wq1.weight)
            self.wk2.weight.copy_(self.wq2.weight)

    def forward(self, b: torch.Tensor, seg: torch.Tensor):
        """Returns p1, p2, p_fine, p_coarse of shape (B, T)."""
        B, T, _ = b.shape
        h = self.ln(b)  # (B, T, D)

        q1 = self.wq1(h)
        k1 = self.wk1(h)
        q2 = self.wq2(h)
        k2 = self.wk2(h)

        # Segment-safe previous key: at segment start, k_prev = k_i
        is_start = torch.ones((B, T), dtype=torch.bool, device=b.device)
        if T > 1:
            is_start[:, 1:] = (seg[:, 1:] != seg[:, :-1])

        def channel_prob(q: torch.Tensor, k: torch.Tensor, w_lin: torch.Tensor, alpha_c: torch.Tensor, beta_c: torch.Tensor):
            k_shift = torch.cat([k[:, :1, :], k[:, :-1, :]], dim=1)
            k_prev = torch.where(is_start.unsqueeze(-1), k, k_shift)
            dot = (q * k_prev).sum(dim=-1)
            nq = torch.sqrt((q * q).sum(dim=-1) + COS_EPS)
            nk = torch.sqrt((k_prev * k_prev).sum(dim=-1) + COS_EPS)
            cos = dot / (nq * nk)
            dissim = 0.5 * (1.0 - cos)
            lin = torch.matmul(h, w_lin)
            logit = alpha_c * dissim + beta_c + lin
            return torch.sigmoid(logit)

        p1 = channel_prob(q1, k1, self.w1, self.alpha[0], self.beta[0])
        p2 = channel_prob(q2, k2, self.w2, self.alpha[1], self.beta[1])
        p_coarse = p2
        p_fine = p1 + p2 - p1 * p2
        return p1, p2, p_fine, p_coarse


class R7HNet(nn.Module):
    """R5 base (identical param order & init with seed) + HNetBoundaryHead (separate RNG)."""

    def __init__(self, seed: int = 67):
        super().__init__()
        torch.manual_seed(seed)
        self.base = model_r5.R3()
        self.bhead = HNetBoundaryHead(seed_head=seed + 10000)

    def flat_params_np(self) -> np.ndarray:
        return np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in self.parameters()])

    def flat_grads_np(self) -> np.ndarray:
        return np.concatenate([p.grad.detach().cpu().numpy().astype(np.float32).ravel() for p in self.parameters()])

    def load_flat_params_np(self, flat: np.ndarray):
        assert len(flat) == TOTAL_PARAMS_R7, f"Expected {TOTAL_PARAMS_R7}, got {len(flat)}"
        off = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)).to(p.dtype))
                off += n
        assert off == TOTAL_PARAMS_R7


def cost_r7_hnet(
    lengths: np.ndarray,
    para_rows: np.ndarray,
    sent_rows: np.ndarray,
    in_dim: int = 0,
    hidden: int = 0,
    needs_p1: bool = False,
    needs_hier_ent: bool = False,
) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) for R7-HNet including H-Net boundary head
    (4*D*32 + 2*D + 2*32 = 33,344 MACs -> 66,688 FLOPs/pos)
    and 2x loop-1 EMA smoothing (2 * 4 * D = 2,048 FLOPs/pos).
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
    bhead_flops = 2.0 * float(4 * D * BH_DIM + 2 * D + 2 * BH_DIM)  # 66,688 FLOPs / pos
    ema_flops = 2.0 * float(4 * D)                                   #  2,048 FLOPs / pos
    return out + bhead_flops + ema_flops


def hard_close_from_probs(p1: torch.Tensor, p2: torch.Tensor) -> np.ndarray:
    """Hard nested discrete decision: 2 if p2 > 0.5 else (1 if p1 > 0.5 else 0)."""
    p1_np = p1.detach().cpu().numpy()
    p2_np = p2.detach().cpu().numpy()
    cls = np.zeros(p1_np.shape, dtype=np.uint8)
    cls[p1_np > 0.5] = 1
    cls[p2_np > 0.5] = 2
    return cls


def compute_ratio_loss(
    p_fine: torch.Tensor,
    p_coarse: torch.Tensor,
    close_arr: np.ndarray,
    lambda_ratio: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """H-Net Ratio Loss for both fine (N=16) and coarse (N=24) channels."""
    f1 = float((close_arr >= 1).mean())
    f2 = float((close_arr == 2).mean())
    g1 = p_fine.mean()
    g2 = p_coarse.mean()

    r1 = (N_FINE / (N_FINE - 1.0)) * ((N_FINE - 1.0) * f1 * g1 + (1.0 - f1) * (1.0 - g1))
    r2 = (N_COARSE / (N_COARSE - 1.0)) * ((N_COARSE - 1.0) * f2 * g2 + (1.0 - f2) * (1.0 - g2))
    loss = lambda_ratio * (r1 + r2)
    return loss, {
        "loss_ratio": float(loss.item()),
        "F_fine": f1,
        "F_coarse": f2,
        "G_fine": float(g1.item()),
        "G_coarse": float(g2.item()),
    }


def forward_r7_bottom_and_head(net: R7HNet, x: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor):
    """Causal bottom layer + H-Net boundary head + shared word KV (written ONCE from b_i)."""
    scale = 1.0 / math.sqrt(HD)
    base = net.base
    dtype = base.emb.weight.dtype

    z = base.emb(x) + base.pe[pos].to(dtype)
    mask = (seg[:, :, None] == seg[:, None, :]).tril().unsqueeze(1)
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
    p1, p2, p_fine, p_coarse = net.bhead(z_bot, seg)

    word_k, word_v = [], []
    for blk in base.shared:
        h_mem = blk.ln(z_bot)
        kw, vw = blk.memory(h_mem)
        word_k.append(kw)
        word_v.append(vw)
    return z_bot, p1, p2, p_fine, p_coarse, word_k, word_v


def forward_r7_upper_sequential(
    net: R7HNet,
    z_bot: torch.Tensor,
    word_k: list[torch.Tensor],
    word_v: list[torch.Tensor],
    seg: torch.Tensor,
    p_fine: torch.Tensor,
    p_coarse: torch.Tensor,
    close_arr: np.ndarray,
    zero_score_test: bool = False,
):
    """Exact sequential upper pass with loop-1 causal EMA Smoothing on coarse (u=0) and fine (u=1) attention outputs.
    Autograd-enabled! Matches CUDA kernel bit-for-bit up to FP32 rounding.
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
        ema_state = [None, None]  # u=0 (coarse), u=1 (fine)

        t_logits_per_k = [[] for _ in range(N_LOOP)]

        for t in range(T):
            s_id = int(seg[b_idx, t].item())
            is_seg_start = (cur_seg is None or s_id != cur_seg)
            if is_seg_start:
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
                ema_state = [None, None]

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
                        scores = (
                            torch.zeros((1, H, 1, t - seg_start + 1), dtype=dtype, device=device)
                            if zero_score_test
                            else (torch.matmul(q_t, k_use.transpose(-2, -1)) * scale)
                        )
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
                        scores = (
                            torch.zeros((1, H, 1, len(para_cnt)), dtype=dtype, device=device)
                            if zero_score_test
                            else (torch.matmul(q_t, k_use.transpose(-2, -1)) * scale)
                        )
                        log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                        probs = torch.exp(log_alpha)
                    else:
                        k_use = torch.cat([sent_k_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        v_use = torch.cat([sent_v_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        scores = (
                            torch.zeros((1, H, 1, len(sent_cnt)), dtype=dtype, device=device)
                            if zero_score_test
                            else (torch.matmul(q_t, k_use.transpose(-2, -1)) * scale)
                        )
                        bias = log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx]
                        log_beta = F.log_softmax(scores + bias, dim=-1)
                        probs = torch.exp(log_beta)

                    a_merged = torch.matmul(probs, v_use).transpose(1, 2).reshape_as(z)
                    if k == 0:
                        if is_seg_start:
                            s_cur = a_merged
                        else:
                            g_t = p_coarse[b_idx, t - 1] if u == 0 else p_fine[b_idx, t - 1]
                            s_cur = g_t * a_merged + (1.0 - g_t) * ema_state[u]
                        ema_state[u] = s_cur
                        a_eff = (1.0 - EMA_GAMMA) * a_merged + EMA_GAMMA * s_cur
                    else:
                        a_eff = a_merged

                    y = z + blk.o(a_eff)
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
    B, T, K, _ = logits.shape
    out = torch.zeros((B, T), dtype=logits.dtype, device=logits.device)
    for k in range(K):
        ce_nat = F.cross_entropy(logits[:, :, k, :].reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
        out = out + EXIT_WEIGHTS[k] * ce_nat * INV_LN2
    return out
