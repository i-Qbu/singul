"""Consultation 075 (Astra 071 R5 Stage 1):
Memory-separated top-down hierarchical recursion (Paragraph -> Sentence -> Word)
vs Count-only hierarchy control (R5-HierCount) vs Flat memory-separated control (R5-FlatSep).

Architecture (identical 3,412,480 params across all 3 arms & R3/R4):
- d=256, V=4096, L=512, H=4, HD=64, FFN=1024
- 1 bottom layer + 2 shared recursive layers x K=4 loops + learnable step_emb[4, 256]
- Ramped exit weights [0.10, 0.15, 0.25, 0.50]

Memory separation (all 3 R5 arms):
- At each read position i, shared-layer word K, V are written ONCE from the bottom causal state b_i:
    h_mem^{(u)} = shared[u].ln(b_i),  (K_word^{(u)}, V_word^{(u)}) = shared[u].memory(h_mem^{(u)}).
- Public memory never depends on upper outputs, stopping depth, or target y.
- Therefore J == F, M == I, w_t == 0 hold structurally for any depth sequence.

Causal boundary determination (071 Q1):
- Scan decoded UTF-8 bytes of committed input IDs x_t left-to-right (x_t=0 is BOS -> empty bytes).
- Carry incomplete UTF-8 trailing bytes across tokens; reset at 512-chunk start or article boundary.
- Sentence boundary: '。', '！', '？', '!', '?'. Paragraph boundary: '\\n' (newline closes open sentence & paragraph).
- If multiple boundaries appear in one ID, close ONCE at ID end with newline taking priority.
- No empty units: token i always belongs to the open (para, sent), and closing increments IDs for token i+1.
- Open (unclosed) sentence/paragraph at position t uses the running mean up to t ONLY (zero future leakage).

Top-down reading (per head h):
- R5-FlatSep:
    All loops k=0..3, u=0..1 read word KV with uniform prior (standard causal attention).
- R5-HierCount:
    k=0, u=0: paragraphs with bias log(n_p)
    k=0, u=1: sentences  with bias log(n_s)   (NO parent alpha!)
    k=1..3, u=0..1: words with uniform prior (NO parent beta!)
- R5-HierParent:
    k=0, u=0: log alpha_p = log_softmax_p(z_p + log n_p)
    k=0, u=1: log beta_s  = log_softmax_s(z_s + log alpha_{parent(s)} + log n_s - log n_{parent(s)})
    k=1, u=0..1: log gamma_i = log_softmax_i(z_i + log beta_{parent(i)} - log n_{parent(i)})
    k=2..3, u=0..1: re-query same word memory with updated query (uniform prior, per 071 L40).
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
sys.path.insert(0, str(DIR_072))
import model_r3  # noqa: E402

D = model_r3.D
V = model_r3.V
L = model_r3.L
H = 4
HD = D // H
N_BOT = model_r3.N_BOT
N_SHARED = model_r3.N_SHARED
N_LOOP = model_r3.N_LOOP
TOTAL_PARAMS = model_r3.TOTAL_PARAMS_R3
EXIT_WEIGHTS = model_r3.EXIT_WEIGHTS

read = model_r3.read
batch = model_r3.batch
loss = model_r3.loss
R3 = model_r3.R3
cost_r3 = model_r3.cost_r3

VALID_MODES = ("flatsep", "hiercount", "hierparent")
MODE_TO_INT = {"flatsep": 0, "hiercount": 1, "hierparent": 2}


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_VOCAB_BYTES_CACHE = None


def load_vocab_bytes(bpe_path: Path | None = None) -> list[bytes]:
    """Return list of length V=4096 where entry 0 is b'' (BOS) and entry i (1..4095) is exact UTF-8 bytes of token i."""
    global _VOCAB_BYTES_CACHE
    if _VOCAB_BYTES_CACHE is not None and bpe_path is None:
        return _VOCAB_BYTES_CACHE
    p = bpe_path or (ROOT_068 / "ranked" / "bpe.json")
    tok = Tokenizer.from_file(str(p))
    u2b = {v: k for k, v in _bytes_to_unicode().items()}
    vb = [b""]
    for i in range(V - 1):
        s = tok.id_to_token(i)
        vb.append(bytes(u2b[ch] for ch in s))
    assert len(vb) == V
    if bpe_path is None:
        _VOCAB_BYTES_CACHE = vb
    return vb


def export_vocab_bytes_bin(out_path: Path, vocab_bytes: list[bytes] | None = None) -> Path:
    """Export compact binary table for C++/CUDA:
    int32 offsets[V+1] followed by raw uint8 bytes[offsets[V]].
    """
    vb = vocab_bytes or load_vocab_bytes()
    offsets = np.zeros(V + 1, dtype=np.int32)
    chunks = []
    for i, b in enumerate(vb):
        offsets[i + 1] = offsets[i] + len(b)
        chunks.append(b)
    raw = b"".join(chunks)
    with open(out_path, "wb") as f:
        offsets.tofile(f)
        f.write(raw)
    return out_path


def _scan_utf8_close(utf8_buf: bytearray, new_bytes: bytes) -> int:
    """Append new_bytes to utf8_buf, consume complete UTF-8 chars, carry trailing incomplete bytes.
    Returns: 0 = none, 1 = sentence close ('。！？!?'), 2 = paragraph close ('\\n', priority).
    """
    if not new_bytes:
        return 0
    utf8_buf.extend(new_bytes)
    close = 0
    pos = 0
    n_b = len(utf8_buf)
    while pos < n_b:
        b0 = utf8_buf[pos]
        if b0 < 0x80:
            if b0 == 0x0A:  # '\n'
                close = 2
            elif b0 == 0x21 or b0 == 0x3F:  # '!' or '?'
                if close < 2:
                    close = 1
            pos += 1
            continue
        elif (b0 & 0xE0) == 0xC0:
            clen = 2
        elif (b0 & 0xF0) == 0xE0:
            clen = 3
        elif (b0 & 0xF8) == 0xF0:
            clen = 4
        else:
            pos += 1
            continue
        if pos + clen > n_b:
            break
        # Check UTF-8 continuation bytes
        valid = True
        for k in range(1, clen):
            if (utf8_buf[pos + k] & 0xC0) != 0x80:
                valid = False
                break
        if not valid:
            pos += 1
            continue
        if clen == 3:
            b1, b2 = utf8_buf[pos + 1], utf8_buf[pos + 2]
            # '。' = E3 80 82, '！' = EF BC 81, '？' = EF BC 9F
            if (b0 == 0xE3 and b1 == 0x80 and b2 == 0x82) or (
                b0 == 0xEF and b1 == 0xBC and (b2 == 0x81 or b2 == 0x9F)
            ):
                if close < 2:
                    close = 1
        pos += clen
    if pos > 0:
        del utf8_buf[:pos]
    return close


def compute_boundaries_batch(x_np: np.ndarray, seg_np: np.ndarray, vocab_bytes: list[bytes] | None = None) -> dict:
    """Compute exact causal paragraph/sentence boundaries for a batch (B, T).
    Resets at start of each row (512-window) and whenever seg changes (article boundary).
    """
    vb = vocab_bytes or load_vocab_bytes()
    B, T = x_np.shape
    para_id = np.zeros((B, T), dtype=np.int32)
    sent_id = np.zeros((B, T), dtype=np.int32)
    para_seg = np.full((B, T), -1, dtype=np.int32)
    sent_seg = np.full((B, T), -1, dtype=np.int32)
    sent_parent_para = np.zeros((B, T), dtype=np.int32)
    n_para_closed = np.zeros((B, T), dtype=np.int32)
    n_sent_closed = np.zeros((B, T), dtype=np.int32)
    n_para_open = np.zeros((B, T), dtype=np.int32)
    n_sent_open = np.zeros((B, T), dtype=np.int32)
    n_para_row = np.zeros(B, dtype=np.int32)
    n_sent_row = np.zeros(B, dtype=np.int32)

    for b in range(B):
        utf8_buf = bytearray()
        cur_p = 0
        cur_s = 0
        cur_seg = int(seg_np[b, 0])
        p_cnt = 0
        s_cnt = 0
        opened_p = False
        opened_s = False

        for t in range(T):
            sg = int(seg_np[b, t])
            if t > 0 and sg != cur_seg:
                # Article boundary: close previous non-empty units and reset UTF-8 buffer
                if opened_p:
                    cur_p += 1
                if opened_s:
                    cur_s += 1
                utf8_buf.clear()
                cur_seg = sg
                p_cnt = 0
                s_cnt = 0
                opened_p = False
                opened_s = False

            para_id[b, t] = cur_p
            sent_id[b, t] = cur_s
            para_seg[b, cur_p] = cur_seg
            sent_seg[b, cur_s] = cur_seg
            sent_parent_para[b, cur_s] = cur_p

            p_cnt += 1
            s_cnt += 1
            n_para_open[b, t] = p_cnt
            n_sent_open[b, t] = s_cnt
            n_para_closed[b, cur_p] = p_cnt
            n_sent_closed[b, cur_s] = s_cnt
            opened_p = True
            opened_s = True

            tok_id = int(x_np[b, t])
            close = _scan_utf8_close(utf8_buf, vb[tok_id]) if tok_id > 0 else 0
            if close == 2:
                cur_p += 1
                cur_s += 1
                p_cnt = 0
                s_cnt = 0
                opened_p = False
                opened_s = False
            elif close == 1:
                cur_s += 1
                s_cnt = 0
                opened_s = False

        n_para_row[b] = cur_p + (1 if opened_p else 0)
        n_sent_row[b] = cur_s + (1 if opened_s else 0)

    return {
        "para_id": para_id,
        "sent_id": sent_id,
        "para_seg": para_seg,
        "sent_seg": sent_seg,
        "sent_parent_para": sent_parent_para,
        "n_para_closed": n_para_closed,
        "n_sent_closed": n_sent_closed,
        "n_para_open": n_para_open,
        "n_sent_open": n_sent_open,
        "n_para_row": n_para_row,
        "n_sent_row": n_sent_row,
    }


def cost_r5(
    mode: str,
    lengths: np.ndarray,
    para_rows: np.ndarray | None = None,
    sent_rows: np.ndarray | None = None,
    in_dim: int = 0,
    hidden: int = 0,
    needs_p1: bool = False,
) -> np.ndarray:
    """Exact FLOPs for R5 arms (N_BOT=1, N_SHARED=2, K,V written ONCE from bottom state):
    - Bottom 1 layer: 12 D^2 + 2 n D
    - Shared 2 layers word KV write (once): 2 * (2 D^2) = 4 D^2
    - Output logit projection (once at chosen exit): D * V
    - Per loop k=1..4 (2 shared layers, Q/O + FFN = 10 D^2 per layer = 20 D^2 per loop):
        * flatsep: attention = 2 * (2 n D) = 4 n D on all loops k=1..4
        * hiercount / hierparent:
            - loop 1: attention = 2 * (P + S) * D   (exact P+S row reduction!)
            - loops 2..4: attention = 4 n D
    - Selector overhead: (in_dim + 4) * hidden + (k > 1) * D * V if needs_p1.
    Returns (N, 4) float64 array of FLOPs = 2 * MACs.
    """
    n = np.asarray(lengths, dtype=np.float64)
    N = len(n)
    out = np.zeros((N, 4), dtype=np.float64)
    base_macs = float(N_BOT) * (12.0 * D ** 2 + 2.0 * n * D) + 4.0 * (D ** 2) + float(D * V)
    mlp_macs = float((in_dim + 4) * hidden) if hidden > 0 else 0.0

    if mode == "flatsep":
        loop1_attn = 4.0 * n * D
    else:
        assert para_rows is not None and sent_rows is not None
        p = np.asarray(para_rows, dtype=np.float64)
        s = np.asarray(sent_rows, dtype=np.float64)
        loop1_attn = 2.0 * (p + s) * D

    loop_other_attn = 4.0 * n * D
    loop_proj_ffn = float(N_SHARED) * 10.0 * (D ** 2)  # 20 D^2

    cum = base_macs + mlp_macs + loop_proj_ffn + loop1_attn
    out[:, 0] = 2.0 * cum
    for k in range(1, 4):
        cum = cum + loop_proj_ffn + loop_other_attn
        extra = float(D * V) if needs_p1 else 0.0
        out[:, k] = 2.0 * (cum + extra)
    return out


def forward_r5_sequential(
    net: R3,
    x: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    mode: str,
    vocab_bytes: list[bytes] | None = None,
    zero_scores: bool = False,
    return_debug: bool = False,
):
    """Exact token-by-token CPU sequential reference (autograd-enabled!) for all 3 R5 arms.
    x, seg, pos: LongTensor (B, T).
    Returns logits (B, T, 4, V) [and optional debug dict if return_debug=True].
    """
    assert mode in VALID_MODES
    vb = vocab_bytes or load_vocab_bytes()
    B, T = x.shape
    scale = 1.0 / math.sqrt(HD)

    all_b_logits = []
    debug_gamma = [] if return_debug else None

    for b_idx in range(B):
        bot_kv = [None] * N_BOT
        # Shared-layer word memory (fixed once per position from b_i)
        word_k = [None] * N_SHARED
        word_v = [None] * N_SHARED

        # Causal hierarchical memory (running sums & counts per unit, reset on seg change)
        # Closed units are immutable; open unit is updated incrementally with current token only.
        utf8_buf = bytearray()
        cur_seg = None
        para_k_sum = [[], []]  # [u][p] -> (1, H, 1, HD)
        para_v_sum = [[], []]
        para_cnt = []          # [p] -> int
        sent_k_sum = [[], []]  # [u][s] -> (1, H, 1, HD)
        sent_v_sum = [[], []]
        sent_cnt = []          # [s] -> int
        sent_parent = []       # [s] -> p_idx
        tok_sent = []          # [local_t] -> s_idx
        need_new_para = True
        need_new_sent = True

        t_logits_per_k = [[] for _ in range(N_LOOP)]
        b_gammas = [] if return_debug else None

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

            # 2) Public memory write ONCE from z_bot (independent of stopping depth & upper outputs)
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
                k_w, v_w = blk.memory(h_mem)  # (1, H, 1, HD)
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
            log_alpha = None  # (1, H, 1, P)
            log_beta = None   # (1, H, 1, S)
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
                    q_t = blk.split(blk.q(h))  # (1, H, 1, HD)

                    if mode == "flatsep" or k >= 1:
                        k_use = word_k[u]
                        v_use = word_v[u]
                        scores = torch.zeros((1, H, 1, k_use.shape[2]), dtype=z.dtype, device=z.device) if zero_scores else (
                            torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        )
                        if mode == "hierparent" and k == 1:
                            # log gamma_i = log_softmax(z_i + log beta_{parent(i)} - log n_{parent(i)})
                            bias = log_beta[:, :, :, ts_idx] - log_n_s[:, :, :, ts_idx]
                            scores = scores + bias
                        probs = F.softmax(scores, dim=-1)
                        if return_debug and k == 1 and u == 0:
                            b_gammas.append(probs[0, 0, 0].detach().cpu().numpy())
                    elif u == 0:
                        # k == 0, u == 0: Paragraph attention
                        k_use = torch.cat([para_k_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        v_use = torch.cat([para_v_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        scores = torch.zeros((1, H, 1, len(para_cnt)), dtype=z.dtype, device=z.device) if zero_scores else (
                            torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        )
                        log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                        probs = torch.exp(log_alpha)
                    else:
                        # k == 0, u == 1: Sentence attention
                        k_use = torch.cat([sent_k_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        v_use = torch.cat([sent_v_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        scores = torch.zeros((1, H, 1, len(sent_cnt)), dtype=z.dtype, device=z.device) if zero_scores else (
                            torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        )
                        if mode == "hierparent":
                            bias = log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx]
                        else:
                            # R5-HierCount: count-only bias log(n_s), NO parent alpha
                            bias = log_n_s
                        log_beta = F.log_softmax(scores + bias, dim=-1)
                        probs = torch.exp(log_beta)

                    a = torch.matmul(probs, v_use)
                    y = z + blk.o(a.transpose(1, 2).reshape_as(z))
                    z = y + blk.ff(y)
                t_logits_per_k[k].append(net.project(net.out(z))[0, 0])

            # 4) Close boundaries AFTER position t completes (takes effect for position t+1)
            tok_id = int(x[b_idx, t].item())
            close = _scan_utf8_close(utf8_buf, vb[tok_id]) if tok_id > 0 else 0
            if close == 2:
                need_new_para = True
                need_new_sent = True
            elif close == 1:
                need_new_sent = True

        seq_logits = torch.stack([torch.stack(t_logits_per_k[k], dim=0) for k in range(N_LOOP)], dim=1)
        all_b_logits.append(seq_logits)
        if return_debug:
            debug_gamma.append(b_gammas)

    out_logits = torch.stack(all_b_logits, dim=0)
    if return_debug:
        return out_logits, {"gamma_k1_u0": debug_gamma}
    return out_logits
