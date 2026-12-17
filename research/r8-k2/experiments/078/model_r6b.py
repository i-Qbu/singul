"""Consultation 078 (Astra 072 Q2/Q3 Step 2 — R6b 2x2):
Full-exit budget-aware cooperative training (Coop) x Loop-2 word->parent re-query (Requery)
starting from the shared 4,096-update R5-HierParent checkpoint (total 8,192 updates, seed 67).

4 Arms (2x2):
  1. r6b_base    (use_coop=False, use_requery=False): L_base extension control (4096 -> 8192)
  2. r6b_requery (use_coop=False, use_requery=True):  L_base + Loop-2->3,4 word->parent re-query
  3. r6b_coop    (use_coop=True,  use_requery=False): Budget-aware cooperative training
  4. r6b_full    (use_coop=True,  use_requery=True):  Budget-aware cooperative training + re-query

Strict compliance with Astra 072 §3.1 - §3.3:
- Stopper input (Coop): [h1 (256-dim), ent_para (1 bit), ent_sent (1 bit)] = 258 dims (p1-free, zero vocab tax).
  Width-64 MLP -> s_raw (4), s_k = s_raw_k - s_raw_0 (bits, s_0 = 0).
- Re-query (k=2, 3):
  m_s^k = sum_{j in s} gamma_j^{(k-1, u=1)}
  r_s^{k+1} = log(beta_s / n_s) + rho_k * [log(m_s^k + eps) - log(beta_s + eps)]  (eps = 1e-8)
  rho_k = sigmoid(w_{rho,k-2}^T h_{k,u=0} + b_{rho,k-2}), init w=0, b=-4.0 (rho ~= 0.018 ~= 0).
  Head h=3 (1 of 4 heads) reads all words WITHOUT parent prior on re-query loops k=2,3 to prevent
  mis-reinforcement. m_s^k and r_s^{k+1} are strictly ephemeral (never written back to public KV,
  boundaries, or next-position stopper inputs).
- All losses in bits (nats / ln 2) so tau (0.25 -> 0.03 bit), eta (0.02 -> 0), H(pi) (bits),
  s_k (bits), and ell_k (bits) share one exact unit.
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
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_075))
import model_r3  # noqa: E402
import model_r5  # noqa: E402

D = model_r5.D          # 256
V = model_r5.V          # 4096
L = model_r5.L          # 512
H = model_r5.H          # 4
HD = model_r5.HD        # 64
N_BOT = model_r5.N_BOT  # 1
N_SHARED = model_r5.N_SHARED  # 2
N_LOOP = model_r5.N_LOOP      # 4
EXIT_WEIGHTS = model_r5.EXIT_WEIGHTS  # (0.10, 0.15, 0.25, 0.50)

BASE_PARAMS = model_r5.TOTAL_PARAMS   # 3,412,480
STOP_IN = D + 2                       # 258 (h1 + ent_para + ent_sent)
STOP_HID = 64
RHO_PARAMS = 2 * D + 2                # 514
STOP_PARAMS = STOP_HID * STOP_IN + STOP_HID + 4 * STOP_HID + 4  # 16,836
TOTAL_PARAMS_R6B = BASE_PARAMS + RHO_PARAMS + STOP_PARAMS       # 3,429,830

REQUERY_EPS = 1e-8
INV_LN2 = 1.0 / math.log(2.0)

read = model_r5.read
batch = model_r5.batch
R3 = model_r5.R3
cost_r3 = model_r3.cost_r3
load_vocab_bytes = model_r5.load_vocab_bytes
export_vocab_bytes_bin = model_r5.export_vocab_bytes_bin

ARM_SPECS = {
    "r6b_base":    {"use_coop": False, "use_requery": False, "label": "R6b-Base"},
    "r6b_requery": {"use_coop": False, "use_requery": True,  "label": "R6b-Requery"},
    "r6b_coop":    {"use_coop": True,  "use_requery": False, "label": "R6b-Coop"},
    "r6b_full":    {"use_coop": True,  "use_requery": True,  "label": "R6b-Full"},
}


class R6bNet(nn.Module):
    """Unified R6b model: R3 backbone (3,412,480) + Requery gate (514) + Coop stopper (16,836)."""

    def __init__(self):
        super().__init__()
        self.base = R3()
        self.rho_w = nn.Parameter(torch.zeros(2, D))
        self.rho_b = nn.Parameter(torch.full((2,), -4.0))
        self.stop_fc1 = nn.Linear(STOP_IN, STOP_HID)
        self.stop_fc2 = nn.Linear(STOP_HID, 4)

    def load_from_r5_checkpoint(self, pt_path: Path, seed: int = 67):
        """Load shared 4,096-update R5-HierParent weights and deterministically initialize new heads."""
        sd = torch.load(pt_path, weights_only=True, map_location="cpu")
        self.base.load_state_dict(sd, strict=True)
        with torch.no_grad():
            self.rho_w.zero_()
            self.rho_b.fill_(-4.0)
        g = torch.Generator().manual_seed(seed + 7800)
        with torch.no_grad():
            bound1 = 1.0 / math.sqrt(STOP_IN)
            self.stop_fc1.weight.uniform_(-bound1, bound1, generator=g)
            self.stop_fc1.bias.uniform_(-bound1, bound1, generator=g)
            bound2 = 1.0 / math.sqrt(STOP_HID)
            self.stop_fc2.weight.uniform_(-bound2, bound2, generator=g)
            self.stop_fc2.bias.uniform_(-bound2, bound2, generator=g)

    def ordered_parameters(self):
        return (
            list(self.base.parameters())
            + [self.rho_w, self.rho_b]
            + list(self.stop_fc1.parameters())
            + list(self.stop_fc2.parameters())
        )

    def flatten_params(self) -> np.ndarray:
        flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in self.ordered_parameters()])
        assert len(flat) == TOTAL_PARAMS_R6B, f"Expected {TOTAL_PARAMS_R6B}, got {len(flat)}"
        return flat

    def flatten_grads(self) -> np.ndarray:
        parts = []
        for p in self.ordered_parameters():
            if p.grad is None:
                parts.append(np.zeros(p.numel(), dtype=np.float32))
            else:
                parts.append(p.grad.detach().cpu().numpy().astype(np.float32).ravel())
        flat = np.concatenate(parts)
        assert len(flat) == TOTAL_PARAMS_R6B
        return flat

    def load_flat_params(self, flat: np.ndarray):
        assert len(flat) == TOTAL_PARAMS_R6B, f"Expected {TOTAL_PARAMS_R6B}, got {len(flat)}"
        off = 0
        with torch.no_grad():
            for p in self.ordered_parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)))
                off += n
        assert off == TOTAL_PARAMS_R6B


def cost_r6b(
    lengths: np.ndarray,
    para_rows: np.ndarray,
    sent_rows: np.ndarray,
    use_requery: bool = False,
    in_dim: int = 0,
    hidden: int = 0,
    needs_p1: bool = False,
    needs_hier_ent: bool = False,
) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) for R6b arms on HierParent backbone:
    - Base R5-HierParent FLOPs (bottom + 1x shared KV write + vocab proj + loop1 P+S + loops2..4 words)
    - Optional Re-query overhead on loops k=2, 3 (0-idx):
      Per re-query loop: rho linear (D MACs) + word->parent mass sum (H*n) + parent bias (H*S) + word bias add (H*n)
      = D + H * (2*n + S) MACs -> 2 * (D + H * (2*n + S)) FLOPs added cumulatively at k=2 and k=3.
    - Optional Stopper MLP: 2 * (in_dim + 4) * hidden FLOPs paid once at loop 1.
    - Optional hier entropy: 2 * H * (P + S) FLOPs paid once at loop 1.
    - Optional p1 tax: 2 * D * V FLOPs on k > 1 if needs_p1.
    """
    out = model_r5.cost_r5(
        mode="hierparent",
        lengths=lengths,
        para_rows=para_rows,
        sent_rows=sent_rows,
        in_dim=in_dim,
        hidden=hidden,
        needs_p1=needs_p1,
    )
    n = np.asarray(lengths, dtype=np.float64)
    p = np.asarray(para_rows, dtype=np.float64)
    s = np.asarray(sent_rows, dtype=np.float64)

    if needs_hier_ent:
        out = out + (2.0 * float(H) * (p + s))[:, None]

    if use_requery:
        # Added at loop 3 (k=2) and loop 4 (k=3)
        rq_step_flops = 2.0 * (float(D) + float(H) * (2.0 * n + s))
        out[:, 2] += rq_step_flops
        out[:, 3] += 2.0 * rq_step_flops
    return out


def compute_train_r3_f2_mean_flops(train_offsets: np.ndarray, steps: int = 4096, B: int = 8, T: int = 512) -> float:
    """Exact mean per-position FLOPs of original R3 fixed-2-loop on train_main (4,096 steps = 16,777,216 pos).
    Uses ONLY train_main offsets (zero dev leakage).
    """
    M = B * T
    total_n = steps * M
    # Vectorized exact length calculation matching make_batch
    idx = np.arange(total_n, dtype=np.int64)
    row_start = (idx // T) * T
    seg = np.searchsorted(train_offsets, idx, side="right") - 1
    begins = train_offsets[seg].astype(np.int64)
    pos_base = np.maximum(begins, row_start)
    lengths = (idx - pos_base + 1).astype(np.float64)
    mean_n = float(lengths.mean())
    # Linear in n: cost_r3[:, 1] = 2 * (12 D^2 + 2 n D + D V + 2 * 2 * (12 D^2 + 2 n D))
    base = float(N_BOT) * (12.0 * D ** 2 + 2.0 * mean_n * D) + float(D * V)
    again = float(N_SHARED) * (12.0 * D ** 2 + 2.0 * mean_n * D)
    return float(2.0 * (base + 2.0 * again))


def coop_schedule(step: int, total_steps: int = 4096) -> tuple[float, float, float]:
    """Astra 072 §3.1 schedule over 4,096 additional updates:
    - Steps    1..512:  u: 0 -> 0.8 linear, tau=0.25, eta=0.02
    - Steps  513..3072: u=0.8, tau: 0.25 -> 0.03 linear, eta: 0.02 -> 0.0 linear
    - Steps 3073..4096: u=0.8, tau=0.03, eta=0.0 fixed
    """
    if step <= 512:
        u = 0.8 * float(step) / 512.0
        tau = 0.25
        eta = 0.02
    elif step <= 3072:
        prog = float(step - 512) / 2560.0
        u = 0.8
        tau = 0.25 + (0.03 - 0.25) * prog
        eta = 0.02 * (1.0 - prog)
    else:
        u = 0.8
        tau = 0.03
        eta = 0.0
    return u, tau, eta


def forward_r6b_sequential(
    net: R6bNet,
    x: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    use_requery: bool,
    use_coop: bool,
    vocab_bytes: list[bytes] | None = None,
    disable_unbiased_head: bool = False,
    rho_override: float | None = None,
):
    """Exact token-by-token CPU sequential reference (autograd-enabled!) for R6b.
    Returns:
      logits: (B, T, 4, V)
      s_out:  (B, T, 4) stopper gain predictions in bits (s_0 = 0; zeros if not use_coop)
      aux:    dict with ent_para (B,T), ent_sent (B,T), w_rows (B,T), p_rows (B,T), s_rows (B,T), rho_vals (B,T,2)
    """
    vb = vocab_bytes or load_vocab_bytes()
    B, T = x.shape
    scale = 1.0 / math.sqrt(HD)
    base = net.base

    all_b_logits = []
    all_b_s = []
    ent_para_np = np.zeros((B, T), dtype=np.float32)
    ent_sent_np = np.zeros((B, T), dtype=np.float32)
    w_rows_np = np.zeros((B, T), dtype=np.int32)
    p_rows_np = np.zeros((B, T), dtype=np.int32)
    s_rows_np = np.zeros((B, T), dtype=np.int32)
    rho_np = np.zeros((B, T, 2), dtype=np.float32)

    for b_idx in range(B):
        bot_kv = [None] * N_BOT
        word_k = [None] * N_SHARED
        word_v = [None] * N_SHARED

        utf8_buf = bytearray()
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

        t_logits_per_k = [[] for _ in range(N_LOOP)]
        t_s_list = []

        for t in range(T):
            s_id = int(seg[b_idx, t].item())
            if cur_seg is None or s_id != cur_seg:
                bot_kv = [None] * N_BOT
                word_k = [None] * N_SHARED
                word_v = [None] * N_SHARED
                utf8_buf.clear()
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

            # 1) Bottom layer (causal)
            z = base.emb(x[b_idx:b_idx + 1, t:t + 1]) + base.pe[pos[b_idx:b_idx + 1, t:t + 1]]
            for i, blk in enumerate(base.bottom):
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

            w_rows_np[b_idx, t] = len(tok_sent)
            p_rows_np[b_idx, t] = len(para_cnt)
            s_rows_np[b_idx, t] = len(sent_cnt)

            for u, blk in enumerate(base.shared):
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

            # 3) Shared recursive loops k=0..3
            log_alpha = None
            log_beta = None
            prev_gamma_u1 = None  # (1, H, 1, W) ephemeral for re-query only
            n_p_t = torch.tensor(para_cnt, dtype=z.dtype, device=z.device).view(1, 1, 1, -1)
            n_s_t = torch.tensor(sent_cnt, dtype=z.dtype, device=z.device).view(1, 1, 1, -1)
            log_n_p = torch.log(n_p_t)
            log_n_s = torch.log(n_s_t)
            sp_idx = torch.tensor(sent_parent, dtype=torch.long, device=z.device)
            ts_idx = torch.tensor(tok_sent, dtype=torch.long, device=z.device)
            n_S = len(sent_cnt)

            for k in range(N_LOOP):
                z = z + base.step_emb[k]
                r_parent_k = None  # (1, H, 1, S) for k >= 2 when use_requery
                for u, blk in enumerate(base.shared):
                    h = blk.ln(z)
                    q_t = blk.split(blk.q(h))

                    if k == 0:
                        if u == 0:
                            k_use = torch.cat([para_k_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                            v_use = torch.cat([para_v_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                            scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                            log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                            probs = torch.exp(log_alpha)
                            ent_p = -(probs * log_alpha).sum(dim=-1).mean() * INV_LN2
                            ent_para_np[b_idx, t] = float(ent_p.detach().item())
                        else:
                            k_use = torch.cat([sent_k_sum[1][s] / float(sent_cnt[s]) for s in range(n_S)], dim=2)
                            v_use = torch.cat([sent_v_sum[1][s] / float(sent_cnt[s]) for s in range(n_S)], dim=2)
                            scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                            bias = log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx]
                            log_beta = F.log_softmax(scores + bias, dim=-1)
                            probs = torch.exp(log_beta)
                            ent_s = -(probs * log_beta).sum(dim=-1).mean() * INV_LN2
                            ent_sent_np[b_idx, t] = float(ent_s.detach().item())
                    else:
                        k_use = word_k[u]
                        v_use = word_v[u]
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        if k == 1:
                            bias = log_beta[:, :, :, ts_idx] - log_n_s[:, :, :, ts_idx]
                            scores = scores + bias
                        elif use_requery and k >= 2:
                            if u == 0:
                                rk = k - 2
                                if rho_override is not None:
                                    rho_val = torch.tensor(float(rho_override), dtype=z.dtype, device=z.device)
                                else:
                                    rho_val = torch.sigmoid(torch.sum(h[0, 0] * net.rho_w[rk]) + net.rho_b[rk])
                                rho_np[b_idx, t, rk] = float(rho_val.detach().item())
                                # Aggregate previous loop's word attention gamma^{(k-1, u=1)} into sentence mass m_s^k
                                m_s = torch.zeros((1, H, 1, n_S), dtype=z.dtype, device=z.device)
                                m_s.scatter_add_(3, ts_idx.view(1, 1, 1, -1).expand(1, H, 1, -1), prev_gamma_u1)
                                beta_s = torch.exp(log_beta)
                                r_parent_k = (log_beta - log_n_s) + rho_val * (
                                    torch.log(m_s + REQUERY_EPS) - torch.log(beta_s + REQUERY_EPS)
                                )
                            bias = r_parent_k[:, :, :, ts_idx]
                            if not disable_unbiased_head:
                                # Head h=3 (1 of 4 heads) reads all words WITHOUT parent prior
                                mask_h = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=z.dtype, device=z.device).view(1, H, 1, 1)
                                bias = bias * mask_h
                            scores = scores + bias

                        probs = F.softmax(scores, dim=-1)
                        if use_requery and u == 1 and k in (1, 2):
                            prev_gamma_u1 = probs

                    a = torch.matmul(probs, v_use)
                    y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                    z = y + blk.ff(y)

                h_exit = base.out(z)
                if k == 0:
                    if use_coop:
                        ep_t = torch.tensor(ent_para_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                        es_t = torch.tensor(ent_sent_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                        feat = torch.cat([h_exit[0, 0], ep_t, es_t], dim=0)
                        s_raw = net.stop_fc2(F.gelu(net.stop_fc1(feat)))
                        s_vec = s_raw - s_raw[0:1]
                    else:
                        s_vec = torch.zeros(4, dtype=z.dtype, device=z.device)
                    t_s_list.append(s_vec)
                t_logits_per_k[k].append(base.project(h_exit)[0, 0])

            # 4) Close boundaries AFTER position t completes
            tok_id = int(x[b_idx, t].item())
            close = model_r5._scan_utf8_close(utf8_buf, vb[tok_id]) if tok_id > 0 else 0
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
        {
            "ent_para": ent_para_np,
            "ent_sent": ent_sent_np,
            "w_rows": w_rows_np,
            "p_rows": p_rows_np,
            "s_rows": s_rows_np,
            "rho": rho_np,
        },
    )


def compute_r6b_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    s_pred: torch.Tensor,
    c_norm: torch.Tensor,
    use_coop: bool,
    u_weight: float,
    tau: float,
    eta: float,
    lam: float,
):
    """Exact R6b training objective in bits (Astra 072 §3.1).
    logits: (B, T, 4, V), targets: (B, T), s_pred: (B, T, 4), c_norm: (B, T, 4).
    Returns: (loss_scalar, diag_dict).
    """
    B, T, K, _ = logits.shape
    M = B * T
    y_flat = targets.reshape(M)
    ells = []
    for k in range(K):
        ce_nats = F.cross_entropy(logits[:, :, k, :].reshape(M, V), y_flat, reduction="none")
        ells.append(ce_nats * INV_LN2)
    ell = torch.stack(ells, dim=-1)  # (M, 4) in bits

    a_w = torch.tensor(EXIT_WEIGHTS, dtype=ell.dtype, device=ell.device)
    l_base = (ell * a_w).sum(dim=-1)  # (M,)

    if not use_coop:
        total = l_base.mean()
        return total, {
            "exit_bits": [float(ell[:, k].mean().item()) for k in range(4)],
            "soft_cost": 0.0,
            "hard_cost": 0.0,
            "excess": 0.0,
        }

    s_flat = s_pred.reshape(M, K)
    c_flat = c_norm.reshape(M, K)
    score = (s_flat - lam * c_flat) / tau
    log_pi = F.log_softmax(score, dim=-1)
    pi = torch.exp(log_pi)
    h_pi_bits = -(pi * log_pi).sum(dim=-1) * INV_LN2
    l_route = (pi * (ell + lam * (c_flat - 1.0))).sum(dim=-1) - eta * h_pi_bits

    # L_gain = mean_{k>1} Huber_1(s_k - stopgrad[ell_1 - ell_k])
    true_gain = (ell[:, 0:1] - ell[:, 1:4]).detach()
    l_gain = F.huber_loss(s_flat[:, 1:4], true_gain, reduction="none", delta=1.0).mean(dim=-1)

    total = ((1.0 - u_weight) * l_base + u_weight * l_route + 0.2 * l_gain).mean()
    soft_cost = float((pi * c_flat).sum(dim=-1).mean().item())
    with torch.no_grad():
        hard_score = s_flat - lam * c_flat
        hard_k = torch.argmax(hard_score, dim=-1)
        hard_cost = float(c_flat[torch.arange(M), hard_k].mean().item())
        soft_ell = float((pi * ell).sum(dim=-1).mean().item())
        hard_ell = float(ell[torch.arange(M), hard_k].mean().item())
    return total, {
        "exit_bits": [float(ell[:, k].mean().item()) for k in range(4)],
        "soft_cost": soft_cost,
        "hard_cost": hard_cost,
        "excess": soft_cost - 1.0,
        "soft_ell": soft_ell,
        "hard_ell": hard_ell,
    }
