"""082 (R8 Unified): Complete Unified Architecture on Tesla P40 (0.00 CCU, sealed_test untouched).
Combines all proven breakthroughs:
  1. Universal language-agnostic causal learned boundaries (079 R7-HNet: 2-channel adjacent
     cosine dissimilarity + causal EMA Smoothing gamma=0.5 + Ratio Loss lambda=0.05, N1=16, N2=24).
     Zero character rules, zero punctuation supervision, zero language IDs.
  2. Memory-separated top-down hierarchical parent-weight recursion (Coarse -> Fine -> Word).
     Shared word KV & boundaries depend ONLY on bottom causal state b_i -> strict |J-F|=|M-I|=|w_t|=0.
  3. Golden-ratio Asymmetric FFN 512 / 2048 on shared 2 layers (bottom 1 layer stays 1024ch):
     - Loop 1 (k=0): computes ONLY first 512ch (actual GEMM dim shrunk to 512) -> ~0.53x eq_r3_f2.
     - Loops 2..4 (k=1..3): computes full 2048ch -> 4x FFN capacity jump!
  4. Zero-tax (p1-free) budget-aware 1-stage cooperative stopping (h_1 + ent_coarse + ent_fine -> 64 -> 4)
     trained jointly at target budget eq_r3_f2 (u: 0->0.8, tau: 0.25->0.03, eta: 0.02->0).
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_076 = Path(__file__).resolve().parent.parent / "076"
DIR_078 = Path(__file__).resolve().parent.parent / "078"
for _d in (DIR_072, DIR_075, DIR_076, DIR_078):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import model_r3  # noqa: E402
import model_r5  # noqa: E402
import model_r5_076 as m76  # noqa: E402
import model_r6b  # noqa: E402

D = 256
V = 4096
L = 512
H = 4
HD = D // H             # 64
FFN_BOT = 4 * D         # 1024 (bottom 1 layer)
FFN_SHARED = 8 * D      # 2048 (shared 2 layers total width)
FFN_LOOP1 = 2 * D       # 512  (shared 2 layers loop 1 active width)
N_BOT = 1
N_SHARED = 2
N_LOOP = 4
EXIT_WEIGHTS = (0.10, 0.15, 0.25, 0.50)
INV_LN2 = 1.0 / math.log(2.0)

# H-Net boundary head constants (identical to 079)
BH_DIM = 32
COS_EPS = 1e-6
EMA_GAMMA = 0.5
N_FINE = 16.0
N_COARSE = 24.0
LAMBDA_RATIO = 0.05

# 1-stage zero-tax stopper constants (identical to 080 Plan C)
STOP1_IN = D + 2        # 258 (h1 + ent_coarse + ent_fine)
STOP_HID = 64

# Exact parameter counts
PARAMS_BLK_BOT = 2 * D + 4 * D * D + 2 * D + FFN_BOT * D + D * FFN_BOT          # 787,456
PARAMS_BLK_SHARED = 2 * D + 4 * D * D + 2 * D + FFN_SHARED * D + D * FFN_SHARED  # 1,311,744
TOTAL_PARAMS_BASE = (
    N_LOOP * D + V * D + N_BOT * PARAMS_BLK_BOT + N_SHARED * PARAMS_BLK_SHARED + 2 * D
)  # 4,461,056
TOTAL_PARAMS_BHEAD = (
    2 * D + 2 + 2 + 2 * D + 4 * BH_DIM * D
)  # 33,796
TOTAL_PARAMS_STOP = STOP_HID * STOP1_IN + STOP_HID + 4 * STOP_HID + 4  # 16,836
TOTAL_PARAMS_R8 = TOTAL_PARAMS_BASE + TOTAL_PARAMS_BHEAD + TOTAL_PARAMS_STOP  # 4,511,688

read = model_r5.read
batch = model_r5.batch
cost_r3 = model_r3.cost_r3
compute_train_r3_f2_mean_flops = model_r6b.compute_train_r3_f2_mean_flops
coop_schedule = model_r6b.coop_schedule

ARM_SPECS = {
    "r8_warmup": {"use_coop": False, "label": "R8-Warmup"},
    "r8_base":   {"use_coop": False, "label": "R8-Base"},
    "r8_full":   {"use_coop": True,  "label": "R8-Full"},
}


class BlockR8(nn.Module):
    def __init__(self, ffn_dim: int):
        super().__init__()
        self.ffn_dim = ffn_dim
        self.ln = nn.LayerNorm(D)
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, ffn_dim, bias=False),
            nn.GELU(),
            nn.Linear(ffn_dim, D, bias=False),
        )

    @staticmethod
    def split(x: torch.Tensor) -> torch.Tensor:
        return x.view(*x.shape[:2], H, HD).transpose(1, 2)

    def memory(self, h: torch.Tensor):
        return self.split(self.k(h)), self.split(self.v(h))

    def apply_ff(self, y: torch.Tensor, active_ffn: int | None = None) -> torch.Tensor:
        ff_h = self.ff[0](y)
        if active_ffn is not None and active_ffn < self.ffn_dim:
            u = F.linear(ff_h, self.ff[1].weight[:active_ffn, :])
            g = F.gelu(u)
            return F.linear(g, self.ff[3].weight[:, :active_ffn])
        return self.ff[3](self.ff[2](self.ff[1](ff_h)))


class R8Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.bottom = nn.ModuleList([BlockR8(FFN_BOT) for _ in range(N_BOT)])
        self.shared = nn.ModuleList([BlockR8(FFN_SHARED) for _ in range(N_SHARED)])
        self.step_emb = nn.Parameter(torch.empty(N_LOOP, D))
        nn.init.normal_(self.step_emb, std=0.02)
        self.out = nn.LayerNorm(D)
        u = torch.arange(L)[:, None] * torch.exp(-math.log(10000.0) * torch.arange(0, D, 2) / D)
        self.register_buffer("pe", 0.02 * torch.stack([u.sin(), u.cos()], dim=-1).flatten(1))

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.emb.weight)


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
        B, T, _ = b.shape
        h = self.ln(b)
        q1 = self.wq1(h)
        k1 = self.wk1(h)
        q2 = self.wq2(h)
        k2 = self.wk2(h)

        is_start = torch.ones((B, T), dtype=torch.bool, device=b.device)
        if T > 1:
            is_start[:, 1:] = (seg[:, 1:] != seg[:, :-1])

        def channel_prob(q, k, w_lin, alpha_c, beta_c):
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


class R8UnifiedNet(nn.Module):
    """R8Backbone (4,461,056) + HNetBoundaryHead (33,796) + 1-stage stopper (16,836) = 4,511,688."""

    def __init__(self, seed: int = 67):
        super().__init__()
        torch.manual_seed(seed)
        self.base = R8Backbone()
        self.bhead = HNetBoundaryHead(seed_head=seed + 10000)
        self.stop_fc1 = nn.Linear(STOP1_IN, STOP_HID)
        self.stop_fc2 = nn.Linear(STOP_HID, 4)
        self.reinit_stopper(seed=seed)

    def reinit_stopper(self, seed: int = 67):
        g = torch.Generator().manual_seed(seed + 8200)
        with torch.no_grad():
            for fc, fan_in in [(self.stop_fc1, STOP1_IN), (self.stop_fc2, STOP_HID)]:
                b = 1.0 / math.sqrt(fan_in)
                fc.weight.uniform_(-b, b, generator=g)
                fc.bias.uniform_(-b, b, generator=g)

    def ordered_parameters(self):
        return (
            list(self.base.parameters())
            + list(self.bhead.parameters())
            + list(self.stop_fc1.parameters())
            + list(self.stop_fc2.parameters())
        )

    def flatten_params(self) -> np.ndarray:
        flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in self.ordered_parameters()])
        assert len(flat) == TOTAL_PARAMS_R8, f"Expected {TOTAL_PARAMS_R8}, got {len(flat)}"
        return flat

    def flatten_grads(self) -> np.ndarray:
        parts = []
        for p in self.ordered_parameters():
            if p.grad is None:
                parts.append(np.zeros(p.numel(), dtype=np.float32))
            else:
                parts.append(p.grad.detach().cpu().numpy().astype(np.float32).ravel())
        flat = np.concatenate(parts)
        assert len(flat) == TOTAL_PARAMS_R8
        return flat

    def load_flat_params(self, flat: np.ndarray):
        assert len(flat) == TOTAL_PARAMS_R8, f"Expected {TOTAL_PARAMS_R8}, got {len(flat)}"
        off = 0
        with torch.no_grad():
            for p in self.ordered_parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)).to(p.dtype))
                off += n
        assert off == TOTAL_PARAMS_R8


def cost_r8(
    lengths: np.ndarray,
    para_rows: np.ndarray,
    sent_rows: np.ndarray,
    stopper_mode: str = "none",
    h0_in_dim: int = 260,
    h0_hidden: int = 64,
) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) per position for R8 (Asym FFN 512/2048 + R7-HNet + EMA + stopper).
    Relative to R5-HierParent (FFN=1024 on shared 2 layers):
      - Loop 1 (k=0): FFN 512 instead of 1024 -> saves 2 * N_SHARED * 2 * D * 512 = 1,048,576 FLOPs.
      - Loops 2..4 (k=1..3): FFN 2048 instead of 1024 -> adds 2 * N_SHARED * 2 * D * 1024 = 2,097,152 FLOPs per loop.
      - Boundary head: 2 * (4*D*32 + 2*D + 2*32) = 66,688 FLOPs/pos (once).
      - Loop-1 EMA smoothing (2 layers): 2 * (4*D) = 2,048 FLOPs/pos (once).
      - Stopper (once at loop 1):
        * 'none':  0
        * 'coop1': 2 * ((258 + 4) * 64) + 2 * H * (P + S) = 33,536 + 8*(P+S) FLOPs
        * 'h0':    2 * ((h0_in_dim + 4) * h0_hidden) + 2 * H * (P + S)
    """
    out = m76.cost_r5_076(
        mode="hierparent",
        lengths=lengths,
        para_rows=para_rows,
        sent_rows=sent_rows,
        in_dim=0,
        hidden=0,
        needs_p1=False,
        needs_hier_ent=False,
    ).astype(np.float64)

    p = np.asarray(para_rows, dtype=np.float64)
    s = np.asarray(sent_rows, dtype=np.float64)

    # Exact Asymmetric FFN 512 / 2048 delta relative to 1024
    delta_l1 = 2.0 * float(N_SHARED * 2 * D * (FFN_LOOP1 - 4 * D))      # -1,048,576 FLOPs
    delta_l2p = 2.0 * float(N_SHARED * 2 * D * (FFN_SHARED - 4 * D))    # +2,097,152 FLOPs / loop
    ffn_delta = np.array(
        [delta_l1, delta_l1 + delta_l2p, delta_l1 + 2.0 * delta_l2p, delta_l1 + 3.0 * delta_l2p],
        dtype=np.float64,
    )
    out = out + ffn_delta[None, :]

    # Boundary head + EMA smoothing
    bhead_flops = 2.0 * float(4 * D * BH_DIM + 2 * D + 2 * BH_DIM)  # 66,688
    ema_flops = 2.0 * float(4 * D)                                   #  2,048
    out = out + (bhead_flops + ema_flops)

    if stopper_mode == "none":
        pass
    elif stopper_mode == "coop1":
        s1_flops = 2.0 * float((STOP1_IN + 4) * STOP_HID) + 2.0 * float(H) * (p + s)
        out = out + s1_flops[:, None]
    elif stopper_mode == "h0":
        h0_flops = 2.0 * float((h0_in_dim + 4) * h0_hidden) + 2.0 * float(H) * (p + s)
        out = out + h0_flops[:, None]
    else:
        raise ValueError(f"Unknown stopper_mode: {stopper_mode}")

    return out


def hard_close_from_probs(p1: torch.Tensor, p2: torch.Tensor) -> np.ndarray:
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
    lambda_ratio: float = LAMBDA_RATIO,
) -> tuple[torch.Tensor, dict]:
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


def forward_r8_sequential(
    net: R8UnifiedNet,
    x: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    use_coop: bool,
    zero_score_test: bool = False,
):
    """Exact token-by-token CPU sequential reference (autograd-enabled!) for R8.
    Returns:
      logits:    (B, T, 4, V)
      s_pred:    (B, T, 4)  ([0, s1, s2, s3] if use_coop else zeros)
      p_fine:    (B, T)
      p_coarse:  (B, T)
      close_arr: (B, T) uint8
      aux:       dict with ent_para, ent_sent, w_rows, p_rows, s_rows, max_uniform_err
    """
    B, T = x.shape
    scale = 1.0 / math.sqrt(HD)
    base = net.base
    dtype = base.emb.weight.dtype
    device = x.device

    # 1) Causal bottom layer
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
        z = y + blk.apply_ff(y, active_ffn=None)
    z_bot = z

    # 2) H-Net boundary head (strictly from z_bot)
    p1, p2, p_fine, p_coarse = net.bhead(z_bot, seg)
    close_arr = hard_close_from_probs(p1, p2)

    # 3) Shared word KV written ONCE from z_bot
    word_k, word_v = [], []
    for blk in base.shared:
        h_mem = blk.ln(z_bot)
        kw, vw = blk.memory(h_mem)
        word_k.append(kw)
        word_v.append(vw)

    # 4) Exact sequential upper pass with loop-1 EMA smoothing + Asymmetric FFN 512/2048 + 1-stage stopper
    all_b_logits = []
    all_b_s = []
    ent_para_np = np.zeros((B, T), dtype=np.float32)
    ent_sent_np = np.zeros((B, T), dtype=np.float32)
    w_rows_np = np.zeros((B, T), dtype=np.int32)
    p_rows_np = np.zeros((B, T), dtype=np.int32)
    s_rows_np = np.zeros((B, T), dtype=np.int32)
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
        ema_state = [None, None]

        t_logits_per_k = [[] for _ in range(N_LOOP)]
        t_s_list = []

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

            w_rows_np[b_idx, t] = len(tok_sent)
            p_rows_np[b_idx, t] = len(para_cnt)
            s_rows_np[b_idx, t] = len(sent_cnt)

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

            z_cur = z_bot[b_idx:b_idx + 1, t:t + 1, :]
            log_alpha = None
            log_beta = None
            s1c_vec = None

            for k in range(N_LOOP):
                z_cur = z_cur + base.step_emb[k]
                active_ffn = FFN_LOOP1 if k == 0 else FFN_SHARED
                for u, blk in enumerate(base.shared):
                    h = blk.ln(z_cur)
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
                        ent_p = -(probs * log_alpha).sum(dim=-1).mean() * INV_LN2
                        ent_para_np[b_idx, t] = float(ent_p.detach().item())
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
                        ent_s = -(probs * log_beta).sum(dim=-1).mean() * INV_LN2
                        ent_sent_np[b_idx, t] = float(ent_s.detach().item())

                    a_merged = torch.matmul(probs, v_use).transpose(1, 2).reshape_as(z_cur)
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

                    y_res = z_cur + blk.o(a_eff)
                    z_cur = y_res + blk.apply_ff(y_res, active_ffn=active_ffn)

                h_exit = base.out(z_cur)
                if k == 0 and use_coop:
                    ep_t = torch.tensor(ent_para_np[b_idx, t], dtype=dtype, device=device).view(1)
                    es_t = torch.tensor(ent_sent_np[b_idx, t], dtype=dtype, device=device).view(1)
                    feat1 = torch.cat([h_exit[0, 0], ep_t, es_t], dim=0)
                    s_raw = net.stop_fc2(F.gelu(net.stop_fc1(feat1)))
                    s1c_vec = s_raw - s_raw[0:1]

                t_logits_per_k[k].append(base.project(h_exit)[0, 0])

            if use_coop:
                t_s_list.append(s1c_vec)
            else:
                t_s_list.append(torch.zeros(4, dtype=dtype, device=device))

            close = int(close_arr[b_idx, t])
            if close == 2:
                need_new_para = True
                need_new_sent = True
            elif close == 1:
                need_new_sent = True

        seq_logits = torch.stack([torch.stack(t_logits_per_k[k], dim=0) for k in range(N_LOOP)], dim=1)
        all_b_logits.append(seq_logits)
        all_b_s.append(torch.stack(t_s_list, dim=0))

    return (
        torch.stack(all_b_logits, dim=0),
        torch.stack(all_b_s, dim=0),
        p_fine,
        p_coarse,
        close_arr,
        {
            "ent_para": ent_para_np,
            "ent_sent": ent_sent_np,
            "w_rows": w_rows_np,
            "p_rows": p_rows_np,
            "s_rows": s_rows_np,
            "max_uniform_err": max_uniform_err,
        },
    )


def compute_r8_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    s_pred: torch.Tensor,
    c_norm: torch.Tensor,
    p_fine: torch.Tensor,
    p_coarse: torch.Tensor,
    close_arr: np.ndarray,
    use_coop: bool,
    u_weight: float,
    tau: float,
    eta: float,
    lam: float,
    lambda_ratio: float = LAMBDA_RATIO,
):
    """Exact total training objective in bits: (L_base or L_coop) + L_ratio."""
    B, T, K, _ = logits.shape
    M = B * T
    y_flat = targets.reshape(M)
    ells = []
    for k in range(K):
        ce_nats = F.cross_entropy(logits[:, :, k, :].reshape(M, V), y_flat, reduction="none")
        ells.append(ce_nats * INV_LN2)
    ell = torch.stack(ells, dim=-1)  # (M, 4) in bits

    a_w = torch.tensor(EXIT_WEIGHTS, dtype=ell.dtype, device=ell.device)
    l_base = (ell * a_w).sum(dim=-1)

    rl_loss, rl_info = compute_ratio_loss(p_fine, p_coarse, close_arr, lambda_ratio=lambda_ratio)

    if not use_coop:
        ce_obj = l_base.mean()
        total = ce_obj + rl_loss
        return total, {
            "obj_no_ratio": float(ce_obj.item()),
            "ratio_loss": rl_info["loss_ratio"],
            "total": float(total.item()),
            "exit_bits": [float(ell[:, k].mean().item()) for k in range(4)],
            "soft_cost": 0.0,
            "hard_cost": 0.0,
            "excess": 0.0,
            **rl_info,
        }

    s_flat = s_pred.reshape(M, 4)
    c_flat = c_norm.reshape(M, 4)
    score = (s_flat - lam * c_flat) / tau
    log_pi = F.log_softmax(score, dim=-1)
    pi = torch.exp(log_pi)
    h_pi_bits = -(pi * log_pi).sum(dim=-1) * INV_LN2
    l_route = (pi * (ell + lam * (c_flat - 1.0))).sum(dim=-1) - eta * h_pi_bits
    true_gain = (ell[:, 0:1] - ell[:, 1:4]).detach()
    l_gain = F.huber_loss(s_flat[:, 1:4], true_gain, reduction="none", delta=1.0).mean(dim=-1)
    coop_obj = ((1.0 - u_weight) * l_base + u_weight * l_route + 0.2 * l_gain).mean()
    total = coop_obj + rl_loss

    soft_cost = float((pi * c_flat).sum(dim=-1).mean().item())
    with torch.no_grad():
        hard_k = torch.argmax(s_flat - lam * c_flat, dim=-1)
        hard_cost = float(c_flat[torch.arange(M), hard_k].mean().item())
        soft_ell = float((pi * ell).sum(dim=-1).mean().item())
        hard_ell = float(ell[torch.arange(M), hard_k].mean().item())
    return total, {
        "obj_no_ratio": float(coop_obj.item()),
        "ratio_loss": rl_info["loss_ratio"],
        "total": float(total.item()),
        "exit_bits": [float(ell[:, k].mean().item()) for k in range(4)],
        "soft_cost": soft_cost,
        "hard_cost": hard_cost,
        "excess": soft_cost - 1.0,
        "soft_ell": soft_ell,
        "hard_ell": hard_ell,
        **rl_info,
    }
