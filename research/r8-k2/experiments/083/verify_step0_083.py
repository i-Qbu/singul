#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gates for 083 (Part 2 Controls):
  A. T_std_eq (D=144, H=3, HD=48, L=16, FFN=560, 4,506,912 params, 0.9975x B):
     - Causality (future perturbation -> 0 bit-diff)
     - PyTorch CPU autograd vs P40 CUDA train_tstd_083 (B=2, T=64, 3 steps & B=1, T=512, 1 step):
       logits < 1e-5, CE < 1e-5, all grads < 1e-4, AdamW 3-step < 1e-4.
  B. R8-RandEMA-Full (R8 with identical bhead + learned EMA, discrete close signal replaced by
     causal empirical random boundary from train_main; ratio loss uses head's tentative close):
     - Causality (future perturbation -> 0 bit-diff)
     - PyTorch CPU sequential autograd vs P40 CUDA train_r8_083 (r8_randema_warmup & r8_randema_full):
       p_fine/p_coarse/logits/s_pred/CE/RL < 1e-5, all grads < 1e-4, AdamW 3-step < 1e-4.
     - Memory separation negative control on ALL dev 320 articles (262,299 pos):
       |J - F| = |M - I| = |w_t| = 0.000e+00.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_082 = Path(__file__).resolve().parent.parent / "082"
WORKDIR = Path(__file__).resolve().parent

BIN_R8 = WORKDIR / "train_r8_083"
BIN_TSTD = WORKDIR / "train_tstd_083"
HAZARD_BIN = WORKDIR / "rand_hazard_train_main.bin"

for _d in (DIR_082, WORKDIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import model_r8_082 as m8  # noqa: E402
import model_tstd_083 as mt  # noqa: E402


def run_gpu(cmd: list[str], gpu_id: str = "0", extra_env: dict | None = None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, env=env, check=True)


def splitmix64_py(x: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & mask


def generate_causal_rand_cls_py(
    seg_np: np.ndarray, pos_keys: np.ndarray, h_coarse: np.ndarray, h_fine_nc: np.ndarray, seed: int = 67
) -> np.ndarray:
    B, T = seg_np.shape
    out = np.zeros((B, T), dtype=np.uint8)
    for b in range(B):
        fl = 0
        cl = 0
        for t in range(T):
            if t > 0 and seg_np[b, t] != seg_np[b, t - 1]:
                fl = 0
                cl = 0
            fl = min(fl + 1, 512)
            cl = min(cl + 1, 512)
            h = splitmix64_py((seed ^ int(pos_keys[b, t])) & 0xFFFFFFFFFFFFFFFF)
            u_c = float(h >> 32) / 4294967296.0
            u_f = float(h & 0xFFFFFFFF) / 4294967296.0
            if u_c < float(h_coarse[cl - 1]):
                out[b, t] = 2
                fl = 0
                cl = 0
            elif u_f < float(h_fine_nc[fl - 1]):
                out[b, t] = 1
                fl = 0
            else:
                out[b, t] = 0
    return out


def forward_r8_randema_sequential(
    net: m8.R8UnifiedNet,
    x: torch.Tensor,
    seg: torch.Tensor,
    pos: torch.Tensor,
    use_coop: bool,
    close_actual: np.ndarray,
):
    """Exact CPU sequential reference for R8-RandEMA-Full:
    - Boundary head runs identically on z_bot -> produces p1, p2, p_fine, p_coarse, close_head.
    - EMA smoothing uses p_coarse / p_fine identically.
    - Discrete row-closing signal uses close_actual (causal random boundary).
    - Returns close_head separately for ratio loss!
    """
    B, T = x.shape
    scale = 1.0 / math.sqrt(m8.HD)
    base = net.base
    dtype = base.emb.weight.dtype
    device = x.device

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

    p1, p2, p_fine, p_coarse = net.bhead(z_bot, seg)
    close_head = m8.hard_close_from_probs(p1, p2)

    word_k, word_v = [], []
    for blk in base.shared:
        h_mem = blk.ln(z_bot)
        kw, vw = blk.memory(h_mem)
        word_k.append(kw)
        word_v.append(vw)

    all_b_logits, all_b_s = [], []
    ent_para_np = np.zeros((B, T), dtype=np.float32)
    ent_sent_np = np.zeros((B, T), dtype=np.float32)
    w_rows_np = np.zeros((B, T), dtype=np.int32)
    p_rows_np = np.zeros((B, T), dtype=np.int32)
    s_rows_np = np.zeros((B, T), dtype=np.int32)

    for b_idx in range(B):
        cur_seg = None
        para_k_sum, para_v_sum, para_cnt = [[], []], [[], []], []
        sent_k_sum, sent_v_sum, sent_cnt, sent_parent, tok_sent = [[], []], [[], []], [], [], []
        need_new_para = need_new_sent = True
        seg_start = 0
        ema_state = [None, None]
        t_logits_per_k = [[] for _ in range(m8.N_LOOP)]
        t_s_list = []

        for t in range(T):
            s_id = int(seg[b_idx, t].item())
            is_seg_start = (cur_seg is None or s_id != cur_seg)
            if is_seg_start:
                para_k_sum, para_v_sum, para_cnt = [[], []], [[], []], []
                sent_k_sum, sent_v_sum, sent_cnt, sent_parent, tok_sent = [[], []], [[], []], [], [], []
                need_new_para = need_new_sent = True
                cur_seg = s_id
                seg_start = t
                ema_state = [None, None]

            if need_new_para:
                para_cnt.append(0)
                for u in range(m8.N_SHARED):
                    para_k_sum[u].append(None)
                    para_v_sum[u].append(None)
                need_new_para = False
            cur_p_idx = len(para_cnt) - 1
            if need_new_sent:
                sent_cnt.append(0)
                sent_parent.append(cur_p_idx)
                for u in range(m8.N_SHARED):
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

            for u in range(m8.N_SHARED):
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
            log_alpha = log_beta = s1c_vec = None

            for k in range(m8.N_LOOP):
                z_cur = z_cur + base.step_emb[k]
                active_ffn = m8.FFN_LOOP1 if k == 0 else m8.FFN_SHARED
                for u, blk in enumerate(base.shared):
                    h = blk.ln(z_cur)
                    q_t = blk.split(blk.q(h))
                    if k >= 1:
                        k_use = word_k[u][b_idx:b_idx + 1, :, seg_start:t + 1, :]
                        v_use = word_v[u][b_idx:b_idx + 1, :, seg_start:t + 1, :]
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        if k == 1:
                            scores = scores + (log_beta[:, :, :, ts_idx] - log_n_s[:, :, :, ts_idx])
                        probs = F.softmax(scores, dim=-1)
                    elif u == 0:
                        k_use = torch.cat([para_k_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        v_use = torch.cat([para_v_sum[0][p] / float(para_cnt[p]) for p in range(len(para_cnt))], dim=2)
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        log_alpha = F.log_softmax(scores + log_n_p, dim=-1)
                        probs = torch.exp(log_alpha)
                        ent_para_np[b_idx, t] = float((-(probs * log_alpha).sum(dim=-1).mean() * m8.INV_LN2).detach().item())
                    else:
                        k_use = torch.cat([sent_k_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        v_use = torch.cat([sent_v_sum[1][s] / float(sent_cnt[s]) for s in range(len(sent_cnt))], dim=2)
                        scores = torch.matmul(q_t, k_use.transpose(-2, -1)) * scale
                        bias = log_alpha[:, :, :, sp_idx] + log_n_s - log_n_p[:, :, :, sp_idx]
                        log_beta = F.log_softmax(scores + bias, dim=-1)
                        probs = torch.exp(log_beta)
                        ent_sent_np[b_idx, t] = float((-(probs * log_beta).sum(dim=-1).mean() * m8.INV_LN2).detach().item())

                    a_merged = torch.matmul(probs, v_use).transpose(1, 2).reshape_as(z_cur)
                    if k == 0:
                        if is_seg_start:
                            s_cur = a_merged
                        else:
                            g_t = p_coarse[b_idx, t - 1] if u == 0 else p_fine[b_idx, t - 1]
                            s_cur = g_t * a_merged + (1.0 - g_t) * ema_state[u]
                        ema_state[u] = s_cur
                        a_eff = (1.0 - m8.EMA_GAMMA) * a_merged + m8.EMA_GAMMA * s_cur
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

            t_s_list.append(s1c_vec if use_coop else torch.zeros(4, dtype=dtype, device=device))

            close = int(close_actual[b_idx, t])
            if close == 2:
                need_new_para = need_new_sent = True
            elif close == 1:
                need_new_sent = True

        seq_logits = torch.stack([torch.stack(t_logits_per_k[k], dim=0) for k in range(m8.N_LOOP)], dim=1)
        all_b_logits.append(seq_logits)
        all_b_s.append(torch.stack(t_s_list, dim=0))

    return (
        torch.stack(all_b_logits, dim=0),
        torch.stack(all_b_s, dim=0),
        p_fine,
        p_coarse,
        close_head,
        {"w_rows": w_rows_np, "p_rows": p_rows_np, "s_rows": s_rows_np},
    )


def check_tstd_causality() -> dict:
    net = mt.TStdEqNet(seed=67).float().eval()
    B, T = 2, 32
    g = torch.Generator().manual_seed(8301)
    x = torch.randint(1, mt.V, (B, T), generator=g)
    x[:, 0] = 0
    seg = torch.zeros((B, T), dtype=torch.long)
    seg[0, 16:] = 1
    seg[1, 10:] = 2
    pos = torch.zeros((B, T), dtype=torch.long)
    for b in range(B):
        c = 0
        for t in range(T):
            if t > 0 and seg[b, t] != seg[b, t - 1]:
                c = 0
            pos[b, t] = c
            c += 1
    with torch.no_grad():
        log1 = net(x, seg, pos)
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 137) % (mt.V - 1) + 1
        log2 = net(x2, seg, pos)
        d_log = float((log1[:, :12] - log2[:, :12]).abs().max().item())
    ok = (d_log == 0.0)
    print(f"  [T_std_eq Causality] d_logits={d_log:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok
    return {"d_logits": d_log, "pass": ok}


def check_tstd_parity(B: int, T: int, steps: int = 3, gpu_id: str = "0") -> dict:
    net = mt.TStdEqNet(seed=67).float()
    init_flat = net.flatten_params()
    pe_np = net.pe.detach().cpu().numpy().astype(np.float32)

    data, off = m8.read(ROOT_068 / "ranked", "train_main")
    xs, ys, segs, poss = [], [], [], []
    for s in range(steps):
        x, y, seg, pos = m8.batch(data, off, start=s * B * T, b=B, l=T)
        xs.append(x); ys.append(y); segs.append(seg); poss.append(pos)

    tmp_dir = Path(tempfile.mkdtemp(prefix="tstd_parity_"))
    try:
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        x_bin = tmp_dir / "x.i32"
        y_bin = tmp_dir / "y.i32"
        seg_bin = tmp_dir / "seg.i32"
        pos_bin = tmp_dir / "pos.i32"
        init_flat.tofile(init_bin)
        pe_np.tofile(pe_bin)
        torch.stack(xs, 0).numpy().astype(np.int32).tofile(x_bin)
        torch.stack(ys, 0).numpy().astype(np.int32).tofile(y_bin)
        torch.stack(segs, 0).numpy().astype(np.int32).tofile(seg_bin)
        torch.stack(poss, 0).numpy().astype(np.int32).tofile(pos_bin)

        run_gpu([
            str(BIN_TSTD), "--parity", str(init_bin), str(pe_bin),
            str(B), str(T), str(steps),
            str(x_bin), str(y_bin), str(seg_bin), str(pos_bin), str(tmp_dir),
        ], gpu_id=gpu_id)

        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        n_save = min(B * T, 64)
        cpu_log_s1 = cpu_grads_s1 = None
        cpu_ce = []
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = net(xs[s], segs[s], poss[s])
            loss = mt.compute_tstd_loss_bits(logits, ys[s])
            loss.backward()
            if s == 0:
                cpu_log_s1 = logits.detach().numpy().reshape(B * T, mt.V)[:n_save].copy()
                cpu_grads_s1 = net.flatten_grads()
            cpu_ce.append(float(loss.item()))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        cpu_after = net.flatten_params()

        cu_log_s1 = np.fromfile(tmp_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(n_save, mt.V)
        cu_grads_s1 = np.fromfile(tmp_dir / "cuda_grads_s1.bin", dtype=np.float32)
        cu_after = np.fromfile(tmp_dir / "cuda_params_after.bin", dtype=np.float32)
        cu_meta = json.loads((tmp_dir / "cuda_parity.json").read_text())

        diff_log = float(np.max(np.abs(cpu_log_s1 - cu_log_s1)))
        diff_ce = float(np.max(np.abs(np.array(cpu_ce) - np.array(cu_meta["step_ce"]))))
        diff_g = float(np.max(np.abs(cpu_grads_s1 - cu_grads_s1)))
        diff_adamw = float(np.max(np.abs(cpu_after - cu_after)))
        ok = (diff_log < 1e-5 and diff_ce < 1e-5 and diff_g < 1e-4 and diff_adamw < 1e-4)
        res = {"B": B, "T": T, "steps": steps, "logits": diff_log, "ce": diff_ce, "grad_all": diff_g, "adamw3": diff_adamw, "pass": ok}
        print(f"  [T_std_eq Parity T={T}] log={diff_log:.2e} ce={diff_ce:.2e} grad={diff_g:.2e} adamw={diff_adamw:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok, f"T_std_eq parity failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_randema_causality(h_coarse: np.ndarray, h_fine_nc: np.ndarray) -> dict:
    net = m8.R8UnifiedNet(seed=67).float().eval()
    B, T = 2, 32
    g = torch.Generator().manual_seed(8302)
    x = torch.randint(1, m8.V, (B, T), generator=g)
    x[:, 0] = 0
    seg = torch.zeros((B, T), dtype=torch.long)
    seg[0, 16:] = 1
    seg[1, 10:] = 2
    pos = torch.zeros((B, T), dtype=torch.long)
    for b in range(B):
        c = 0
        for t in range(T):
            if t > 0 and seg[b, t] != seg[b, t - 1]:
                c = 0
            pos[b, t] = c
            c += 1
    pkeys = np.array([[(b << 16) | t for t in range(T)] for b in range(B)], dtype=np.uint64)
    cls_act = generate_causal_rand_cls_py(seg.numpy(), pkeys, h_coarse, h_fine_nc, seed=67)

    with torch.no_grad():
        log1, s1, pf1, pc1, _, _ = forward_r8_randema_sequential(net, x, seg, pos, True, cls_act)
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 137) % (m8.V - 1) + 1
        log2, s2, pf2, pc2, _, _ = forward_r8_randema_sequential(net, x2, seg, pos, True, cls_act)
        d_pf = float((pf1[:, :12] - pf2[:, :12]).abs().max().item())
        d_pc = float((pc1[:, :12] - pc2[:, :12]).abs().max().item())
        d_log = float((log1[:, :12] - log2[:, :12]).abs().max().item())
        d_s = float((s1[:, :12] - s2[:, :12]).abs().max().item())
    ok = (d_pf == 0.0 and d_pc == 0.0 and d_log == 0.0 and d_s == 0.0)
    print(f"  [R8-RandEMA Causality] d_pf={d_pf:.3e} d_pc={d_pc:.3e} d_log={d_log:.3e} d_s={d_s:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok
    return {"d_pfine": d_pf, "d_pcoarse": d_pc, "d_logits": d_log, "d_s": d_s, "pass": ok}


def check_randema_parity(arm: str, B: int, T: int, steps: int, h_coarse: np.ndarray, h_fine_nc: np.ndarray, gpu_id: str = "1") -> dict:
    use_coop = ("full" in arm)
    _, train_offsets = m8.read(ROOT_068 / "ranked", "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())

    net = m8.R8UnifiedNet(seed=67).float()
    init_flat = net.flatten_params()
    pe_np = net.base.pe.detach().cpu().numpy().astype(np.float32)

    data, off = m8.read(ROOT_068 / "ranked", "train_main")
    xs, ys, segs, poss = [], [], [], []
    for s in range(steps):
        x, y, seg, pos = m8.batch(data, off, start=s * B * T, b=B, l=T)
        xs.append(x); ys.append(y); segs.append(seg); poss.append(pos)

    u_w = 0.6 if use_coop else 0.0
    tau, eta = 0.15, 0.01
    lam_init = 0.08 if use_coop else 0.0
    lambda_ratio = m8.LAMBDA_RATIO

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"randema_parity_{arm}_"))
    try:
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        x_bin = tmp_dir / "x.i32"
        y_bin = tmp_dir / "y.i32"
        seg_bin = tmp_dir / "seg.i32"
        pos_bin = tmp_dir / "pos.i32"
        init_flat.tofile(init_bin)
        pe_np.tofile(pe_bin)
        torch.stack(xs, 0).numpy().astype(np.int32).tofile(x_bin)
        torch.stack(ys, 0).numpy().astype(np.int32).tofile(y_bin)
        torch.stack(segs, 0).numpy().astype(np.int32).tofile(seg_bin)
        torch.stack(poss, 0).numpy().astype(np.int32).tofile(pos_bin)

        run_gpu([
            str(BIN_R8), "--parity", arm,
            str(init_bin), str(pe_bin),
            str(B), str(T), str(steps),
            f"{r3_ref:.10f}", f"{u_w:.6f}", f"{tau:.6f}", f"{eta:.6f}", f"{lam_init:.6f}", f"{lambda_ratio:.6f}",
            str(x_bin), str(y_bin), str(seg_bin), str(pos_bin), str(tmp_dir),
        ], gpu_id=gpu_id, extra_env={"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": "67"})

        active_params = list(net.base.parameters()) + list(net.bhead.parameters())
        if use_coop:
            active_params += list(net.stop_fc1.parameters()) + list(net.stop_fc2.parameters())
        opt = torch.optim.AdamW(active_params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        lam = lam_init
        ema_excess = 0.0
        n_save = min(B * T, 64)
        cpu_log_s1 = cpu_s_s1 = cpu_pf_s1 = cpu_pc_s1 = cpu_grads_s1 = cpu_exit_s1 = None
        cpu_step_obj, cpu_step_rl = [], []

        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            pkeys = np.array([[(s << 32) | (b << 16) | t for t in range(T)] for b in range(B)], dtype=np.uint64)
            cls_act = generate_causal_rand_cls_py(segs[s].numpy(), pkeys, h_coarse, h_fine_nc, seed=67)
            logits, s_pred, pf, pc, close_head, aux = forward_r8_randema_sequential(
                net, xs[s], segs[s], poss[s], use_coop=use_coop, close_actual=cls_act
            )
            c_flops = m8.cost_r8(
                aux["w_rows"].ravel(), aux["p_rows"].ravel(), aux["s_rows"].ravel(),
                stopper_mode="coop1" if use_coop else "none",
            ).reshape(B, T, 4)
            c_norm = torch.from_numpy((c_flops / r3_ref).astype(np.float32))
            total_loss, info = m8.compute_r8_loss(
                logits, ys[s], s_pred, c_norm, pf, pc, close_head,
                use_coop=use_coop, u_weight=u_w, tau=tau, eta=eta, lam=lam, lambda_ratio=lambda_ratio,
            )
            total_loss.backward()
            if s == 0:
                cpu_log_s1 = logits.detach().numpy().reshape(B * T, 4, m8.V)[:n_save].transpose(1, 0, 2).copy()
                cpu_s_s1 = s_pred.detach().numpy().copy()
                cpu_pf_s1 = pf.detach().numpy().copy()
                cpu_pc_s1 = pc.detach().numpy().copy()
                cpu_grads_s1 = net.flatten_grads()
                cpu_exit_s1 = info["exit_bits"]
            cpu_step_obj.append(info["obj_no_ratio"])
            cpu_step_rl.append(info["ratio_loss"])
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            opt.step()
            if use_coop:
                ema_excess = 0.95 * ema_excess + 0.05 * info["excess"]
                lam = max(0.0, lam + 0.02 * ema_excess)

        cpu_after = net.flatten_params()
        cu_log_s1 = np.fromfile(tmp_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, n_save, m8.V)
        cu_s_s1 = np.fromfile(tmp_dir / "cuda_s_s1.bin", dtype=np.float32).reshape(B, T, 4)
        cu_pf_s1 = np.fromfile(tmp_dir / "cuda_pfine_s1.bin", dtype=np.float32).reshape(B, T)
        cu_pc_s1 = np.fromfile(tmp_dir / "cuda_pcoarse_s1.bin", dtype=np.float32).reshape(B, T)
        cu_grads_s1 = np.fromfile(tmp_dir / "cuda_grads_s1.bin", dtype=np.float32)
        cu_after = np.fromfile(tmp_dir / "cuda_params_after.bin", dtype=np.float32)
        cu_meta = json.loads((tmp_dir / "cuda_parity.json").read_text())

        diff_pf = float(np.max(np.abs(cpu_pf_s1 - cu_pf_s1)))
        diff_pc = float(np.max(np.abs(cpu_pc_s1 - cu_pc_s1)))
        diff_log = float(np.max(np.abs(cpu_log_s1 - cu_log_s1)))
        diff_s = float(np.max(np.abs(cpu_s_s1 - cu_s_s1)))
        diff_ce = float(np.max(np.abs(np.array(cpu_exit_s1) - np.array(cu_meta["exit_losses_s1"]))))
        diff_obj = float(np.max(np.abs(np.array(cpu_step_obj) - np.array(cu_meta["step_obj"]))))
        diff_rl = float(np.max(np.abs(np.array(cpu_step_rl) - np.array(cu_meta["step_ratio_loss"]))))
        diff_g_all = float(np.max(np.abs(cpu_grads_s1 - cu_grads_s1)))
        diff_adamw3 = float(np.max(np.abs(cpu_after - cu_after)))

        ok = (
            diff_pf < 1e-5 and diff_pc < 1e-5 and diff_log < 1e-5 and diff_s < 1e-5
            and diff_ce < 1e-5 and diff_obj < 1e-5 and diff_rl < 1e-5
            and diff_g_all < 1e-4 and diff_adamw3 < 1e-4
        )
        res = {
            "arm": arm, "B": B, "T": T, "steps": steps,
            "p_fine": diff_pf, "p_coarse": diff_pc, "logits": diff_log, "s_pred": diff_s,
            "ce": diff_ce, "obj": diff_obj, "ratio_loss": diff_rl,
            "grad_all": diff_g_all, "adamw3": diff_adamw3, "pass": ok,
        }
        print(f"  [R8-RandEMA Parity {arm} T={T}] log={diff_log:.2e} ce={diff_ce:.2e} rl={diff_rl:.2e} grad={diff_g_all:.2e} adamw={diff_adamw3:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok, f"RandEMA parity failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_randema_memsep_dev(gpu_id: str = "1") -> dict:
    net = m8.R8UnifiedNet(seed=67).float().eval()
    dev_data, dev_off = m8.read(ROOT_068 / "ranked", "dev")
    n_tok = len(dev_data)
    tmp_dir = Path(tempfile.mkdtemp(prefix="randema_memsep_"))
    try:
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        net.flatten_params().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
        env_ex = {"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": "67"}

        p_l4 = tmp_dir / "l4.f64"
        run_gpu([
            str(BIN_R8), "--extract", "r8_randema_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(p_l4), str(tmp_dir / "h1.f32"), str(tmp_dir / "sc.f32"),
            str(tmp_dir / "ent.f64"), str(tmp_dir / "rows.i32"), str(tmp_dir / "cls.u8"), str(tmp_dir / "scoop.f32"),
        ], gpu_id=gpu_id, extra_env=env_ex)
        l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)

        rng = np.random.default_rng(8304)
        depths_arb = rng.integers(1, 5, size=n_tok, dtype=np.uint8)
        depths_arb.tofile(tmp_dir / "dep1.u8")
        run_gpu([
            str(BIN_R8), "--eval-mj", "r8_randema_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(tmp_dir / "dep1.u8"), str(tmp_dir / "m1.f64"), str(tmp_dir / "j1.f64"),
        ], gpu_id=gpu_id, extra_env=env_ex)
        m1 = np.fromfile(tmp_dir / "m1.f64", dtype=np.float64)
        j1 = np.fromfile(tmp_dir / "j1.f64", dtype=np.float64)

        depths_flip = depths_arb.copy()
        for s0 in dev_off[:-1].numpy():
            depths_flip[int(s0)] = 4 if depths_flip[int(s0)] != 4 else 1
        depths_flip.tofile(tmp_dir / "dep2.u8")
        run_gpu([
            str(BIN_R8), "--eval-mj", "r8_randema_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(tmp_dir / "dep2.u8"), str(tmp_dir / "m2.f64"), str(tmp_dir / "j2.f64"),
        ], gpu_id=gpu_id, extra_env=env_ex)
        m2 = np.fromfile(tmp_dir / "m2.f64", dtype=np.float64)

        i1 = l4[np.arange(n_tok), depths_arb - 1]
        f2 = l4[:, 1]
        max_jf = float(np.max(np.abs(j1 - f2)))
        max_mi = float(np.max(np.abs(m1 - i1)))
        non_flipped = np.ones(n_tok, dtype=bool)
        for s0 in dev_off[:-1].numpy():
            non_flipped[int(s0)] = False
        max_wt = float(np.max(np.abs(m1[non_flipped] - m2[non_flipped])))
        ok = (max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0)
        print(f"  [R8-RandEMA MemSep] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok
        return {"n_tokens": int(n_tok), "n_articles": int(len(dev_off) - 1), "max_abs_J_minus_F": max_jf, "max_abs_M_minus_I": max_mi, "max_abs_w_t": max_wt, "pass": ok}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    torch.set_num_threads(8)
    gpu_id = os.environ.get("STEP0_GPU", "0")
    haz = np.fromfile(HAZARD_BIN, dtype=np.float32)
    assert len(haz) == 1024
    h_coarse = haz[:512]
    h_fine_nc = haz[512:]

    report = {
        "tstd_causality": check_tstd_causality(),
        "tstd_parity_T64": check_tstd_parity(B=2, T=64, steps=3, gpu_id=gpu_id),
        "tstd_parity_T512": check_tstd_parity(B=1, T=512, steps=1, gpu_id=gpu_id),
        "randema_causality": check_randema_causality(h_coarse, h_fine_nc),
        "randema_parity_warmup_T64": check_randema_parity("r8_randema_warmup", B=2, T=64, steps=3, h_coarse=h_coarse, h_fine_nc=h_fine_nc, gpu_id=gpu_id),
        "randema_parity_full_T64": check_randema_parity("r8_randema_full", B=2, T=64, steps=3, h_coarse=h_coarse, h_fine_nc=h_fine_nc, gpu_id=gpu_id),
        "randema_memsep_pretrain_dev": check_randema_memsep_dev(gpu_id=gpu_id),
    }
    report["all_pass"] = all(v["pass"] for v in report.values())
    out_p = WORKDIR / "step0_report_083.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[STEP0-083] ALL GATES PASSED! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
