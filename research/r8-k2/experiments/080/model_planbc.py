"""Consultation 080 (Astra 072 Q3 Step 2): Plan B (2-Stage Stop) vs Plan C (Asymmetric FFN).
Direct showdown for breaking +1.0% vs own equal-FLOPs Fmix on Tesla P40 (GPU 1, 0.00 CCU).

3 Arms (all branching from shared 4,096-update R5-HierParent checkpoint, +4,096 -> 8,192 updates, seed 67):
  1. planb_2stage: 2-stage stopping (Stage 1 at loop 1: stop vs continue; Stage 2 at loop 2 after word read:
                   choose loop 2/3/4 from h2 + parent mass shift + word attention stats, zero extra vocab proj;
                   Stage 2 skipped when stopped at loop 1) + hierarchical cooperative training.
  2. planc_asym:   Asymmetric FFN on shared 2 layers (loop 1 uses first 512ch of 1024ch FFN -> saves exact
                   2 * 2 * 256 * 512 = 524,288 MACs = 1,048,576 FLOPs/pos; loops 2..4 use full 1024ch)
                   + 1-stage budget-aware cooperative training.
  3. planc_base:   Same Asymmetric FFN backbone without cooperative training (L_base control, 4096 -> 8192).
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
DIR_078 = Path(__file__).resolve().parent.parent / "078"
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(DIR_078))
import model_r3  # noqa: E402
import model_r5  # noqa: E402
import model_r6b  # noqa: E402

D = model_r5.D          # 256
V = model_r5.V          # 4096
L = model_r5.L          # 512
H = model_r5.H          # 4
HD = model_r5.HD        # 64
FFN = 4 * D             # 1024
FFN_HALF = FFN // 2     # 512
N_BOT = model_r5.N_BOT  # 1
N_SHARED = model_r5.N_SHARED  # 2
N_LOOP = model_r5.N_LOOP      # 4
EXIT_WEIGHTS = model_r5.EXIT_WEIGHTS  # (0.10, 0.15, 0.25, 0.50)

BASE_PARAMS = model_r5.TOTAL_PARAMS   # 3,412,480
STOP1_IN = D + 2                      # 258 (h1 + ent_para + ent_sent)
STOP2_IN = D + 3                      # 259 (h2 + dm_parent + ent_word2 + max_word2)
STOP_HID = 64

# 1-stage stopper (Plan C coop)
S1C_PARAMS = STOP_HID * STOP1_IN + STOP_HID + 4 * STOP_HID + 4         # 16,836
# 2-stage stopper (Plan B): Stage 1 (258->64->1) + Stage 2 (259->64->3)
PB1_PARAMS = STOP_HID * STOP1_IN + STOP_HID + 1 * STOP_HID + 1         # 16,641
PB2_PARAMS = STOP_HID * STOP2_IN + STOP_HID + 3 * STOP_HID + 3         # 16,835
PLANB_PARAMS = PB1_PARAMS + PB2_PARAMS                                  # 33,476
TOTAL_PARAMS_PLANBC = BASE_PARAMS + S1C_PARAMS + PLANB_PARAMS           # 3,462,792

INV_LN2 = 1.0 / math.log(2.0)

read = model_r5.read
batch = model_r5.batch
R3 = model_r5.R3
cost_r3 = model_r3.cost_r3
load_vocab_bytes = model_r5.load_vocab_bytes
export_vocab_bytes_bin = model_r5.export_vocab_bytes_bin
compute_train_r3_f2_mean_flops = model_r6b.compute_train_r3_f2_mean_flops
coop_schedule = model_r6b.coop_schedule

ARM_SPECS = {
    "planb_2stage": {
        "use_planb": True,
        "use_coop_1stage": False,
        "use_asym_ffn": False,
        "label": "PlanB-2Stage",
    },
    "planc_asym": {
        "use_planb": False,
        "use_coop_1stage": True,
        "use_asym_ffn": True,
        "label": "PlanC-AsymFFN",
    },
    "planc_base": {
        "use_planb": False,
        "use_coop_1stage": False,
        "use_asym_ffn": True,
        "label": "PlanC-Base",
    },
}


class PlanBCNet(nn.Module):
    """Unified Plan B / Plan C model sharing exact R3 backbone layout + dedicated stopper heads."""

    def __init__(self):
        super().__init__()
        self.base = R3()
        # 1-stage stopper for Plan C coop
        self.s1c_fc1 = nn.Linear(STOP1_IN, STOP_HID)
        self.s1c_fc2 = nn.Linear(STOP_HID, 4)
        # 2-stage stopper for Plan B
        self.pb1_fc1 = nn.Linear(STOP1_IN, STOP_HID)
        self.pb1_fc2 = nn.Linear(STOP_HID, 1)
        self.pb2_fc1 = nn.Linear(STOP2_IN, STOP_HID)
        self.pb2_fc2 = nn.Linear(STOP_HID, 3)

    def load_from_r5_checkpoint(self, pt_path: Path, seed: int = 67):
        sd = torch.load(pt_path, weights_only=True, map_location="cpu")
        self.base.load_state_dict(sd, strict=True)
        g = torch.Generator().manual_seed(seed + 8000)
        with torch.no_grad():
            for fc, fan_in in [
                (self.s1c_fc1, STOP1_IN),
                (self.s1c_fc2, STOP_HID),
                (self.pb1_fc1, STOP1_IN),
                (self.pb1_fc2, STOP_HID),
                (self.pb2_fc1, STOP2_IN),
                (self.pb2_fc2, STOP_HID),
            ]:
                b = 1.0 / math.sqrt(fan_in)
                fc.weight.uniform_(-b, b, generator=g)
                fc.bias.uniform_(-b, b, generator=g)

    def ordered_parameters(self):
        return (
            list(self.base.parameters())
            + list(self.s1c_fc1.parameters())
            + list(self.s1c_fc2.parameters())
            + list(self.pb1_fc1.parameters())
            + list(self.pb1_fc2.parameters())
            + list(self.pb2_fc1.parameters())
            + list(self.pb2_fc2.parameters())
        )

    def flatten_params(self) -> np.ndarray:
        flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in self.ordered_parameters()])
        assert len(flat) == TOTAL_PARAMS_PLANBC, f"Expected {TOTAL_PARAMS_PLANBC}, got {len(flat)}"
        return flat

    def flatten_grads(self) -> np.ndarray:
        parts = []
        for p in self.ordered_parameters():
            if p.grad is None:
                parts.append(np.zeros(p.numel(), dtype=np.float32))
            else:
                parts.append(p.grad.detach().cpu().numpy().astype(np.float32).ravel())
        flat = np.concatenate(parts)
        assert len(flat) == TOTAL_PARAMS_PLANBC
        return flat

    def load_flat_params(self, flat: np.ndarray):
        assert len(flat) == TOTAL_PARAMS_PLANBC, f"Expected {TOTAL_PARAMS_PLANBC}, got {len(flat)}"
        off = 0
        with torch.no_grad():
            for p in self.ordered_parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)))
                off += n
        assert off == TOTAL_PARAMS_PLANBC


def cost_planbc(
    lengths: np.ndarray,
    para_rows: np.ndarray,
    sent_rows: np.ndarray,
    use_asym_ffn: bool = False,
    stopper_mode: str = "none",
    h0_in_dim: int = 260,
    h0_hidden: int = 64,
) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) per position for Plan B / Plan C.
    stopper_mode:
      - 'none':     fixed backbone only (no stopper)
      - 'coop1':    1-stage stopper at loop 1 (258->64->4) + hier entropy (P+S)
      - 'h0':       post-hoc H0_nop1_hier at loop 1 (260->64->4) + hier entropy (P+S)
      - 'planb_2s': Stage 1 at loop 1 (258->64->1 + hier entropy P+S) for k>=1,
                    PLUS Stage 2 at loop 2 (259->64->3 + word attn stats & parent mass shift 2*H*(3n+S))
                    ONLY for k>=2 (strictly zero Stage 2 cost when stopped at loop 1!).
    Asymmetric FFN (use_asym_ffn=True):
      Loop 1 shared 2 layers use FFN_HALF=512 instead of 1024 -> saves exact
      2 * 2 * 256 * 512 = 524,288 MACs = 1,048,576 FLOPs/pos on ALL exits k=1..4.
    """
    out = model_r5.cost_r5(
        mode="hierparent",
        lengths=lengths,
        para_rows=para_rows,
        sent_rows=sent_rows,
        in_dim=0,
        hidden=0,
        needs_p1=False,
    ).astype(np.float64)

    n = np.asarray(lengths, dtype=np.float64)
    p = np.asarray(para_rows, dtype=np.float64)
    s = np.asarray(sent_rows, dtype=np.float64)

    if use_asym_ffn:
        # 2 shared layers * (ff1 + ff2) * D * (FFN - FFN_HALF) MACs = 524,288 MACs -> 1,048,576 FLOPs
        saved_flops = 2.0 * float(N_SHARED * 2 * D * (FFN - FFN_HALF))
        out = out - saved_flops

    if stopper_mode == "none":
        pass
    elif stopper_mode == "coop1":
        s1_flops = 2.0 * float((STOP1_IN + 4) * STOP_HID) + 2.0 * float(H) * (p + s)
        out = out + s1_flops[:, None]
    elif stopper_mode == "h0":
        h0_flops = 2.0 * float((h0_in_dim + 4) * h0_hidden) + 2.0 * float(H) * (p + s)
        out = out + h0_flops[:, None]
    elif stopper_mode == "planb_2s":
        s1_flops = 2.0 * float((STOP1_IN + 1) * STOP_HID) + 2.0 * float(H) * (p + s)
        s2_flops = 2.0 * float((STOP2_IN + 3) * STOP_HID) + 2.0 * float(H) * (3.0 * n + s)
        out = out + s1_flops[:, None]
        # Stage 2 executed ONLY if continuing to loop 2..4 (k >= 1 in 0-idx)
        out[:, 1] += s2_flops
        out[:, 2] += s2_flops
        out[:, 3] += s2_flops
    else:
        raise ValueError(f"Unknown stopper_mode: {stopper_mode}")

    return out


def _apply_ff(blk, y: torch.Tensor, half_width: bool) -> torch.Tensor:
    ff_h = blk.ff[0](y)
    if half_width:
        u = F.linear(ff_h, blk.ff[1].weight[:FFN_HALF, :])
        g = F.gelu(u)
        return F.linear(g, blk.ff[3].weight[:, :FFN_HALF])
    return blk.ff[3](blk.ff[2](blk.ff[1](ff_h)))


def forward_planbc_sequential(
    net: PlanBCNet,
    x: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    use_planb: bool,
    use_coop_1stage: bool,
    use_asym_ffn: bool,
    vocab_bytes: list[bytes] | None = None,
):
    """Exact token-by-token CPU sequential reference (autograd-enabled!) for Plan B & Plan C.
    Returns:
      logits:  (B, T, 4, V)
      s_out:   (B, T, 4)
               - For Plan C coop (1-stage): [0, s1, s2, s3]
               - For Plan B (2-stage):      [s_stage1, 0, s2_loop3, s2_loop4]
               - For Plan C base:           zeros
      aux:     dict with ent_para, ent_sent, dm_parent, ent_word2, max_word2, w_rows, p_rows, s_rows
    """
    vb = vocab_bytes or load_vocab_bytes()
    B, T = x.shape
    scale = 1.0 / math.sqrt(HD)
    base = net.base

    all_b_logits = []
    all_b_s = []
    ent_para_np = np.zeros((B, T), dtype=np.float32)
    ent_sent_np = np.zeros((B, T), dtype=np.float32)
    dm_parent_np = np.zeros((B, T), dtype=np.float32)
    ent_word2_np = np.zeros((B, T), dtype=np.float32)
    max_word2_np = np.zeros((B, T), dtype=np.float32)
    w_rows_np = np.zeros((B, T), dtype=np.int32)
    p_rows_np = np.zeros((B, T), dtype=np.int32)
    s_rows_np = np.zeros((B, T), dtype=np.int32)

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

            # 1) Bottom layer (causal, always full FFN)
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
            n_p_t = torch.tensor(para_cnt, dtype=z.dtype, device=z.device).view(1, 1, 1, -1)
            n_s_t = torch.tensor(sent_cnt, dtype=z.dtype, device=z.device).view(1, 1, 1, -1)
            log_n_p = torch.log(n_p_t)
            log_n_s = torch.log(n_s_t)
            sp_idx = torch.tensor(sent_parent, dtype=torch.long, device=z.device)
            ts_idx = torch.tensor(tok_sent, dtype=torch.long, device=z.device)
            n_S = len(sent_cnt)

            pb_s1 = None
            pb_s2 = None
            s1c_vec = None

            for k in range(N_LOOP):
                z = z + base.step_emb[k]
                half_ff = bool(use_asym_ffn and k == 0)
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
                        probs = F.softmax(scores, dim=-1)

                        # Loop 2 u=1 word attention stats + parent mass shift (ephemeral, stopgrad)
                        if k == 1 and u == 1:
                            with torch.no_grad():
                                p_d = probs[0, :, 0, :].double()  # (H, W)
                                ent_w = -torch.where(p_d > 0.0, p_d * torch.log(p_d.clamp_min(1e-38)), torch.zeros_like(p_d)).sum(dim=-1).mean() * INV_LN2
                                max_w = p_d.max(dim=-1).values.mean()
                                m_s = torch.zeros((H, n_S), dtype=torch.float64)
                                m_s.scatter_add_(1, ts_idx.view(1, -1).expand(H, -1), p_d)
                                beta_s = torch.exp(log_beta[0, :, 0, :].double())
                                dm_p = (m_s - beta_s).abs().sum(dim=-1).mean()
                                ent_word2_np[b_idx, t] = float(ent_w.item())
                                max_word2_np[b_idx, t] = float(max_w.item())
                                dm_parent_np[b_idx, t] = float(dm_p.item())

                    a = torch.matmul(probs, v_use)
                    y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                    z = y + _apply_ff(blk, y, half_ff)

                h_exit = base.out(z)
                if k == 0:
                    ep_t = torch.tensor(ent_para_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                    es_t = torch.tensor(ent_sent_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                    feat1 = torch.cat([h_exit[0, 0], ep_t, es_t], dim=0)
                    if use_coop_1stage:
                        s_raw = net.s1c_fc2(F.gelu(net.s1c_fc1(feat1)))
                        s1c_vec = s_raw - s_raw[0:1]
                    elif use_planb:
                        pb_s1 = net.pb1_fc2(F.gelu(net.pb1_fc1(feat1)))[0]
                elif k == 1 and use_planb:
                    dm_t = torch.tensor(dm_parent_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                    ew_t = torch.tensor(ent_word2_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                    mw_t = torch.tensor(max_word2_np[b_idx, t], dtype=z.dtype, device=z.device).view(1)
                    feat2 = torch.cat([h_exit[0, 0], dm_t, ew_t, mw_t], dim=0)
                    s2_raw = net.pb2_fc2(F.gelu(net.pb2_fc1(feat2)))
                    pb_s2 = s2_raw - s2_raw[0:1]

                t_logits_per_k[k].append(base.project(h_exit)[0, 0])

            if use_coop_1stage:
                t_s_list.append(s1c_vec)
            elif use_planb:
                t_s_list.append(torch.stack([pb_s1, pb_s2[0], pb_s2[1], pb_s2[2]], dim=0))
            else:
                t_s_list.append(torch.zeros(4, dtype=z.dtype, device=z.device))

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
            "dm_parent": dm_parent_np,
            "ent_word2": ent_word2_np,
            "max_word2": max_word2_np,
            "w_rows": w_rows_np,
            "p_rows": p_rows_np,
            "s_rows": s_rows_np,
        },
    )


def compute_planbc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    s_pred: torch.Tensor,
    c_norm: torch.Tensor,
    use_planb: bool,
    use_coop_1stage: bool,
    u_weight: float,
    tau: float,
    eta: float,
    lam: float,
):
    """Exact training objective in bits for Plan B (2-stage) & Plan C (1-stage / base)."""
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

    if not use_planb and not use_coop_1stage:
        total = l_base.mean()
        return total, {
            "exit_bits": [float(ell[:, k].mean().item()) for k in range(4)],
            "soft_cost": 0.0,
            "hard_cost": 0.0,
            "excess": 0.0,
        }

    s_flat = s_pred.reshape(M, 4)
    c_flat = c_norm.reshape(M, 4)

    if use_coop_1stage:
        score = (s_flat - lam * c_flat) / tau
        log_pi = F.log_softmax(score, dim=-1)
        pi = torch.exp(log_pi)
        h_pi_bits = -(pi * log_pi).sum(dim=-1) * INV_LN2
        l_route = (pi * (ell + lam * (c_flat - 1.0))).sum(dim=-1) - eta * h_pi_bits
        true_gain = (ell[:, 0:1] - ell[:, 1:4]).detach()
        l_gain = F.huber_loss(s_flat[:, 1:4], true_gain, reduction="none", delta=1.0).mean(dim=-1)
        total = ((1.0 - u_weight) * l_base + u_weight * l_route + 0.2 * l_gain).mean()
        soft_cost = float((pi * c_flat).sum(dim=-1).mean().item())
        with torch.no_grad():
            hard_k = torch.argmax(s_flat - lam * c_flat, dim=-1)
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

    # Plan B: 2-stage hierarchical stopping (Astra 072 §3.3)
    # s_flat[:, 0] = s^(1) (stage 1 continue gain in bits)
    # s_flat[:, 1:4] = [0, s^(2)_3, s^(2)_4] (stage 2 gains relative to loop 2)
    s1 = s_flat[:, 0]
    s2 = s_flat[:, 1:4]  # (M, 3), col 0 is 0
    a1 = (s1 - lam * (c_flat[:, 1] - c_flat[:, 0])) / tau
    p_cont = torch.sigmoid(a1)
    pi1 = 1.0 - p_cont
    log_p_cont = F.logsigmoid(a1)
    log_pi1 = F.logsigmoid(-a1)

    a2 = (s2 - lam * (c_flat[:, 1:4] - c_flat[:, 1:2])) / tau
    log_pi2 = F.log_softmax(a2, dim=-1)
    pi2 = torch.exp(log_pi2)

    ell2_bar = (pi2 * ell[:, 1:4]).sum(dim=-1)
    c2_bar = (pi2 * c_flat[:, 1:4]).sum(dim=-1)

    h1_bits = -(pi1 * log_pi1 + p_cont * log_p_cont) * INV_LN2
    h2_bits = -(pi2 * log_pi2).sum(dim=-1) * INV_LN2
    h_full = h1_bits + p_cont * h2_bits

    l_route = (
        pi1 * (ell[:, 0] + lam * (c_flat[:, 0] - 1.0))
        + p_cont * (ell2_bar + lam * (c2_bar - 1.0))
        - eta * h_full
    )

    # Auxiliary gain regression (Astra 072 §3.3: Stage 1 target uses Stage 2 actual policy expected loss+cost)
    y1 = ((ell[:, 0] - ell2_bar) - lam * (c2_bar - c_flat[:, 1])).detach()
    y2 = (ell[:, 1:2] - ell[:, 2:4]).detach()
    hub1 = F.huber_loss(s1, y1, reduction="none", delta=1.0)
    hub2 = F.huber_loss(s2[:, 1:3], y2, reduction="none", delta=1.0)
    l_gain = (hub1 + hub2[:, 0] + hub2[:, 1]) / 3.0

    total = ((1.0 - u_weight) * l_base + u_weight * l_route + 0.2 * l_gain).mean()
    soft_cost = float((pi1 * c_flat[:, 0] + p_cont * c2_bar).mean().item())
    with torch.no_grad():
        cont_mask = (s1 > lam * (c_flat[:, 1] - c_flat[:, 0]))
        k2_choice = torch.argmax(s2 - lam * (c_flat[:, 1:4] - c_flat[:, 1:2]), dim=-1) + 1
        hard_k = torch.where(cont_mask, k2_choice, torch.zeros_like(k2_choice))
        hard_cost = float(c_flat[torch.arange(M), hard_k].mean().item())
        soft_ell = float((pi1 * ell[:, 0] + p_cont * ell2_bar).mean().item())
        hard_ell = float(ell[torch.arange(M), hard_k].mean().item())
    return total, {
        "exit_bits": [float(ell[:, k].mean().item()) for k in range(4)],
        "soft_cost": soft_cost,
        "hard_cost": hard_cost,
        "excess": soft_cost - 1.0,
        "soft_ell": soft_ell,
        "hard_ell": hard_ell,
    }
