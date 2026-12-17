#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gate for Consultation 077 (Astra 072 Step 1: R6a):
1. Causality & Rollback/Replay (0 bit-diff) + Zero-score uniform word weight 1/n (< 1e-6):
   - Future ID mutation, future boundary mutation, all-continue, all-close, alternating,
     article crossing, 511/512/513 chunk reset, rollback & replay (b, boundary, public KV, parent, logits).
2. Exact FP64 3^4=81 Full-Enumeration Gradient Check (< 1e-7):
   - B=1, T=5 (4 active boundary positions i=0..3), ALL 3,421,283 parameters in FP64:
     Exact expected-loss gradient d/dtheta E_z[L(z) + R] vs expectation over (z, i) of the
     1-position counterfactual intervention estimator.
3. CPU Sequential Autograd vs P40 CUDA Trainer Parity (B=2, T=64 AND B=2, T=512, 3 AdamW steps):
   - Step-1 logits & CE < 1e-5, ALL 3,421,283 grads < 1e-4, 3-step AdamW weights < 1e-4.
4. Structural Memory Separation on dev (arbitrary depth sequence & 1-pos flip):
   - |J - F| == 0, |M - I| == 0, |w_t| == 0.
"""
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKDIR))
import model_r6a_077 as m77  # noqa: E402

SEED = 67
TOL_FWD = 1e-5
TOL_BWD = 1e-4
TOL_ENUM = 1e-7
TOL_UNIF = 1e-6


@torch.no_grad()
def test_causality_rollback_and_uniform(net: m77.R6a, dev_tokens: torch.Tensor, dev_offsets: torch.Tensor) -> dict:
    cases = []

    def run_seq_states(x_list: list[int], seg_list: list[int], pos_list: list[int], close_ov: list[int | None] | None = None):
        st = m77.R6aCausalState(net)
        outs = []
        cur_seg = None
        for t in range(len(x_list)):
            if cur_seg is None or seg_list[t] != cur_seg:
                st.reset()
                cur_seg = seg_list[t]
            ov = None if close_ov is None else close_ov[t]
            outs.append(st.step(x_list[t], pos_list[t], close_override=ov))
        return outs

    def max_past_diff(outs1, outs2, cut_t: int) -> dict:
        mb = ma = ml = 0.0
        bad_cls = 0
        bad_par = 0
        for t in range(cut_t):
            mb = max(mb, float((outs1[t]["b"] - outs2[t]["b"]).abs().max().item()))
            ma = max(ma, float((outs1[t]["a"] - outs2[t]["a"]).abs().max().item()))
            ml = max(ml, float((outs1[t]["logits"] - outs2[t]["logits"]).abs().max().item()))
            if outs1[t]["close"] != outs2[t]["close"]:
                bad_cls += 1
            if outs1[t]["sent_parent"] != outs2[t]["sent_parent"] or outs1[t]["para_rows"] != outs2[t]["para_rows"] or outs1[t]["sent_rows"] != outs2[t]["sent_rows"]:
                bad_par += 1
        return {"b": mb, "a": ma, "logits": ml, "bad_cls": bad_cls, "bad_par": bad_par,
                "zero_bit_diff": (mb == 0.0 and ma == 0.0 and ml == 0.0 and bad_cls == 0 and bad_par == 0)}

    s0 = int(dev_offsets[0])
    x_base = [0] + [int(v) for v in dev_tokens[s0:s0 + 31].tolist()]
    seg_base = [0] * 32
    pos_base = list(range(32))
    o_base = run_seq_states(x_base, seg_base, pos_base)

    # 1) Future ID mutation (t >= 16)
    x_fut = list(x_base)
    for t in range(16, 32):
        x_fut[t] = (x_fut[t] % 4094) + 1
    d1 = max_past_diff(o_base, run_seq_states(x_fut, seg_base, pos_base), 16)
    cases.append({"case": "future_id_mutation", "cut_t": 16, **d1, "pass": d1["zero_bit_diff"]})

    # 2) Future boundary mutation (t >= 16)
    c_base = [o["close"] for o in o_base]
    c_fut = [c_base[t] if t < 16 else ((c_base[t] + 1) % 3) for t in range(32)]
    d2 = max_past_diff(o_base, run_seq_states(x_base, seg_base, pos_base, c_fut), 16)
    cases.append({"case": "future_boundary_mutation", "cut_t": 16, **d2, "pass": d2["zero_bit_diff"]})

    # 3) Extreme patterns: all-continue, all-close, alternating (check future mutation at t>=16)
    for pname, pat in [
        ("all_continue", [0] * 32),
        ("all_close", [2] * 32),
        ("alternating_012", [t % 3 for t in range(32)]),
    ]:
        pat2 = [pat[t] if t < 16 else ((pat[t] + 1) % 3) for t in range(32)]
        dp = max_past_diff(run_seq_states(x_base, seg_base, pos_base, pat),
                           run_seq_states(x_base, seg_base, pos_base, pat2), 16)
        cases.append({"case": pname, "cut_t": 16, **dp, "pass": dp["zero_bit_diff"]})

    # 4) Article crossing mid-row
    d_end = int(dev_offsets[1])
    x_ac = [int(v) for v in dev_tokens[d_end - 10:d_end].tolist()] + [0] + [int(v) for v in dev_tokens[d_end:d_end + 9].tolist()]
    seg_ac = [0] * 10 + [1] * 10
    pos_ac = list(range(10)) + list(range(10))
    x_ac2 = x_ac[:10] + [0] + [(v % 4094) + 1 for v in x_ac[11:]]
    dac = max_past_diff(run_seq_states(x_ac, seg_ac, pos_ac), run_seq_states(x_ac2, seg_ac, pos_ac), 10)
    cases.append({"case": "article_crossing", "cut_t": 10, **dac, "pass": dac["zero_bit_diff"]})

    # 5) 511/512/513 chunk boundary reset
    long_doc = next(d for d in range(len(dev_offsets) - 1) if (dev_offsets[d + 1] - dev_offsets[d]) > 600)
    ds = int(dev_offsets[long_doc])
    x_512 = [int(v) for v in dev_tokens[ds + 503:ds + 511].tolist()] + [int(v) for v in dev_tokens[ds + 511:ds + 519].tolist()]
    seg_512 = [0] * 8 + [1] * 8
    pos_512 = list(range(504, 512)) + list(range(0, 8))
    x_512_b = x_512[:8] + [(v % 4094) + 1 for v in x_512[8:]]
    d512 = max_past_diff(run_seq_states(x_512, seg_512, pos_512), run_seq_states(x_512_b, seg_512, pos_512), 8)
    cases.append({"case": "chunk_511_512_513_reset", "cut_t": 8, **d512, "pass": d512["zero_bit_diff"]})

    # 6) Rollback & Replay (speculative branch discard -> exact restore -> replay)
    st = m77.R6aCausalState(net)
    for t in range(12):
        st.step(x_base[t], pos_base[t])
    snap = st.snapshot()
    # Speculate 8 wrong tokens with forced closes
    for t in range(12, 20):
        st.step((x_base[t] % 4094) + 1, pos_base[t], close_override=2)
    # Rollback and replay original tokens t=12..31
    st.restore(snap)
    replay_outs = [o_base[t] for t in range(12)]
    for t in range(12, 32):
        replay_outs.append(st.step(x_base[t], pos_base[t]))
    drb = max_past_diff(o_base, replay_outs, 32)
    cases.append({"case": "rollback_and_replay", "cut_t": 32, **drb, "pass": drb["zero_bit_diff"]})

    # 7) Zero-score uniform word weight 1/n (< 1e-6) across multiple boundary patterns
    x_t = torch.tensor([x_base], dtype=torch.long)
    seg_t = torch.tensor([seg_base], dtype=torch.long)
    pos_t = torch.tensor([pos_base], dtype=torch.long)
    z_bot, _, word_k, word_v = m77.forward_r6a_bottom_and_head(net, x_t, seg_t, pos_t)
    max_unif_err = 0.0
    for pat in [
        np.zeros((1, 32), dtype=np.uint8),
        np.full((1, 32), 2, dtype=np.uint8),
        np.array([[t % 3 for t in range(32)]], dtype=np.uint8),
        np.array([c_base], dtype=np.uint8),
    ]:
        _, err = m77.forward_r6a_upper_sequential(net, z_bot, word_k, word_v, seg_t, pat, zero_score_test=True)
        max_unif_err = max(max_unif_err, err)
    unif_pass = bool(max_unif_err < TOL_UNIF)

    for c in cases:
        print(f"  [CAUSALITY] {c['case']:26s} logits_diff={c['logits']:.1e} b_diff={c['b']:.1e} PASS={c['pass']}", flush=True)
    print(f"  [ZERO-SCORE-UNIFORM] max_abs_err_vs_1/n = {max_unif_err:.3e} (< {TOL_UNIF:.0e}) PASS={unif_pass}", flush=True)

    return {
        "cases": cases,
        "all_causality_pass": all(c["pass"] for c in cases),
        "zero_score_max_err": max_unif_err,
        "zero_score_pass": unif_pass,
        "all_pass": bool(all(c["pass"] for c in cases) and unif_pass),
    }


def test_fp64_3pow4_enumeration(train_tokens: torch.Tensor, train_offsets: torch.Tensor) -> dict:
    """Exact FP64 3^4 = 81 full-enumeration gradient check on ALL 3,421,283 parameters."""
    torch.manual_seed(SEED)
    net = m77.R6a(seed=SEED).double().train()
    # B=1, T=5 in a single article -> 4 active boundary positions i in {0, 1, 2, 3}
    s0 = int(train_offsets[0])
    x = torch.cat([torch.zeros(1, dtype=torch.long), train_tokens[s0:s0 + 4]]).unsqueeze(0)
    y = train_tokens[s0:s0 + 5].unsqueeze(0)
    seg = torch.zeros((1, 5), dtype=torch.long)
    pos = torch.arange(5, dtype=torch.long).unsqueeze(0)

    tau, eps = 0.75, 0.05
    w_rate, w_len = 0.01, 0.01
    N = 5.0

    # 1) Exact expected loss gradient via 3^4 = 81 full enumeration
    net.zero_grad()
    z_bot, a_logits, word_k, word_v = m77.forward_r6a_bottom_and_head(net, x, seg, pos)
    p = m77.compute_probs_from_logits(a_logits, tau, eps)  # (1, 5, 3)

    exp_ce = torch.zeros((), dtype=torch.float64)
    l_pos_table = {}
    for z4 in itertools.product((0, 1, 2), repeat=4):
        prob_z = p[0, 0, z4[0]] * p[0, 1, z4[1]] * p[0, 2, z4[2]] * p[0, 3, z4[3]]
        close_arr = np.array([[z4[0], z4[1], z4[2], z4[3], 0]], dtype=np.uint8)
        logits_z = m77.forward_r6a_upper_sequential(net, z_bot, word_k, word_v, seg, close_arr)
        l_pos_z = m77.per_pos_weighted_ce_bits(logits_z, y)  # (1, 5)
        l_pos_table[z4] = l_pos_z.detach().cpu().numpy()[0]  # (5,)
        exp_ce = exp_ce + prob_z * l_pos_z.mean()

    reg_loss, _ = m77.compute_reg_loss(p, seg, w_rate=w_rate, w_len=w_len)
    (exp_ce + reg_loss).backward()
    g_exact = np.concatenate([prm.grad.detach().cpu().numpy().ravel() for prm in net.parameters()])

    # 2) Exact expectation of the 1-position counterfactual estimator over (z ~ P(z), i ~ Unif({0,1,2,3}))
    #    E_{z,i}[ grad_main(z) + grad_cf(z, i) + grad_reg ]
    #    Note: grad_reg is independent of (z, i).
    #    For each z (weight P_det(z)):
    #      - main path direct gradient (with p detached for weight): P_det(z) * grad(L_main(z))
    #      - counterfactual surrogate averaged over i in {0..3} with q_i=1/4:
    #        sum_{i=0}^3 q_i * (1/(N*q_i)) * sum_c (L_i(c; z_{-i}) - Lbar_i) * p[0, i, c]
    #      Notice q_i * (1/q_i) = 1 when averaged over i! We explicitly sum over all 4 i with q_i = 0.25.
    net.zero_grad()
    z_bot2, a_logits2, word_k2, word_v2 = m77.forward_r6a_bottom_and_head(net, x, seg, pos)
    p2 = m77.compute_probs_from_logits(a_logits2, tau, eps)
    p_det = p2.detach().cpu().numpy()[0]  # (5, 3)

    est_obj = torch.zeros((), dtype=torch.float64)
    q_i = 0.25
    for z4 in itertools.product((0, 1, 2), repeat=4):
        prob_z_det = float(p_det[0, z4[0]] * p_det[1, z4[1]] * p_det[2, z4[2]] * p_det[3, z4[3]])
        close_arr = np.array([[z4[0], z4[1], z4[2], z4[3], 0]], dtype=np.uint8)
        logits_z = m77.forward_r6a_upper_sequential(net, z_bot2, word_k2, word_v2, seg, close_arr)
        l_pos_z = m77.per_pos_weighted_ce_bits(logits_z, y)
        est_obj = est_obj + prob_z_det * l_pos_z.mean()

        # Average over uniform choice of i in {0, 1, 2, 3}
        for i in range(4):
            L_vals = [0.0, 0.0, 0.0]
            for c in range(3):
                z_mod = list(z4)
                z_mod[i] = c
                # Affected range: t in [i+1 .. 4]
                L_vals[c] = float(l_pos_table[tuple(z_mod)][i + 1:].sum())
            L_bar = float(p_det[i, 0] * L_vals[0] + p_det[i, 1] * L_vals[1] + p_det[i, 2] * L_vals[2])
            for c in range(3):
                # Estimator weight for (z, i) is prob_z_det * q_i; estimator divides by (N * q_i)
                coeff = prob_z_det * q_i * ((L_vals[c] - L_bar) / (N * q_i))
                est_obj = est_obj + coeff * p2[0, i, c]

    reg_loss2, _ = m77.compute_reg_loss(p2, seg, w_rate=w_rate, w_len=w_len)
    (est_obj + reg_loss2).backward()
    g_est = np.concatenate([prm.grad.detach().cpu().numpy().ravel() for prm in net.parameters()])

    diff = np.abs(g_exact - g_est)
    max_all = float(diff.max())
    max_base = float(diff[:m77.TOTAL_PARAMS_BASE].max())
    max_bhead = float(diff[m77.TOTAL_PARAMS_BASE:].max())
    bhead_grad_norm = float(np.linalg.norm(g_exact[m77.TOTAL_PARAMS_BASE:]))
    passed = bool(max_all < TOL_ENUM and bhead_grad_norm > 1e-6)
    print(
        f"  [FP64-3^4-ENUM] max_all={max_all:.3e} max_base={max_base:.3e} max_bhead={max_bhead:.3e} "
        f"bhead_gnorm={bhead_grad_norm:.3e} (< {TOL_ENUM:.0e}) PASS={passed}",
        flush=True,
    )
    return {
        "n_enum": 81,
        "n_params": int(len(g_exact)),
        "max_abs_diff_all": max_all,
        "max_abs_diff_base": max_base,
        "max_abs_diff_bhead": max_bhead,
        "bhead_grad_norm": bhead_grad_norm,
        "pass": passed,
    }


def test_cpu_cuda_parity(train_tokens: torch.Tensor, train_offsets: torch.Tensor, B: int, T: int, steps: int) -> dict:
    tau, eps, w_rate, w_len = 0.8, 0.05, 0.01, 0.01
    xs, ys, segs, poss, zs, cis, cqs = [], [], [], [], [], [], []
    rng = np.random.default_rng(7700 + T)
    for s in range(steps):
        x, y, seg, pos = m77.batch(train_tokens, train_offsets, s * B * T, b=B, l=T)
        xs.append(x); ys.append(y); segs.append(seg); poss.append(pos)
        # Fixed sampled boundaries & chosen intervention positions (identical between CPU and CUDA)
        z_s = rng.choice([0, 1, 2], size=(B, T), p=[0.90, 0.04, 0.06]).astype(np.uint8)
        zs.append(z_s)
        ci_s = np.full(B, -1, dtype=np.int32)
        cq_s = np.ones(B, dtype=np.float64)
        seg_np = seg.numpy()
        for b_i in range(B):
            cands = [t for t in range(T - 1) if seg_np[b_i, t + 1] == seg_np[b_i, t]]
            if cands:
                ci_s[b_i] = int(rng.choice(cands))
                cq_s[b_i] = 1.0 / float(len(cands))
        cis.append(ci_s); cqs.append(cq_s)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"r6a_parity_T{T}_"))
    try:
        net_init = m77.R6a(seed=SEED).float().train()
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        net_init.flat_params_np().tofile(init_bin)
        net_init.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        torch.cat(xs, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "x.i32")
        torch.cat(ys, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "y.i32")
        torch.cat(segs, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "seg.i32")
        torch.cat(poss, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "pos.i32")
        np.concatenate(zs, axis=0).astype(np.uint8).tofile(tmp_dir / "z.u8")
        np.concatenate(cis, axis=0).astype(np.int32).tofile(tmp_dir / "ci.i32")
        np.concatenate(cqs, axis=0).astype(np.float64).tofile(tmp_dir / "cq.f64")

        # CPU reference
        net = m77.R6a(seed=SEED).float().train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
        cpu_logits_s1 = None
        cpu_grads_s1 = None
        cpu_exit_s1 = None
        cpu_step_ce = []
        for s in range(steps):
            opt.zero_grad()
            info = m77.cpu_r6a_step_gradients(
                net, xs[s], ys[s], segs[s], poss[s], zs[s], cis[s], cqs[s],
                tau=tau, eps=eps, w_rate=w_rate, w_len=w_len,
            )
            if s == 0:
                n_save = min(B * T, 64)
                l_np = info["logits_main"].cpu().numpy().reshape(-1, 4, m77.V)[:n_save]
                cpu_logits_s1 = np.transpose(l_np, (1, 0, 2))  # (4, n_save, V)
                cpu_exit_s1 = info["exit_ce_bits"]
                cpu_grads_s1 = net.flat_grads_np()
            cpu_step_ce.append(info["ce_bits"])
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        cpu_params_after = net.flat_params_np()

        # CUDA parity run
        out_dir = tmp_dir / "cuda_out"
        out_dir.mkdir()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        subprocess.run([
            str(WORKDIR / "train_r6a_077"),
            "--parity-r6a",
            str(init_bin), str(pe_bin),
            str(B), str(T), str(steps),
            str(tau), str(eps), str(w_rate), str(w_len),
            str(tmp_dir / "x.i32"), str(tmp_dir / "y.i32"),
            str(tmp_dir / "seg.i32"), str(tmp_dir / "pos.i32"),
            str(tmp_dir / "z.u8"), str(tmp_dir / "ci.i32"), str(tmp_dir / "cq.f64"),
            str(out_dir),
        ], env=env, check=True)

        n_save = min(B * T, 64)
        cuda_logits_s1 = np.fromfile(out_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, n_save, m77.V)
        cuda_grads_s1 = np.fromfile(out_dir / "cuda_grads_s1.bin", dtype=np.float32)
        cuda_params_after = np.fromfile(out_dir / "cuda_params_after.bin", dtype=np.float32)
        cuda_meta = json.loads((out_dir / "cuda_parity.json").read_text())

        max_logit_diff = float(np.abs(cpu_logits_s1 - cuda_logits_s1).max())
        max_loss_diff = float(max(
            max(abs(a - b) for a, b in zip(cpu_exit_s1, cuda_meta["exit_losses_s1"])),
            max(abs(a - b) for a, b in zip(cpu_step_ce, cuda_meta["step_ce_bits"])),
        ))
        grad_diff = np.abs(cpu_grads_s1 - cuda_grads_s1)
        max_grad_diff = float(grad_diff.max())
        max_grad_bhead = float(grad_diff[m77.TOTAL_PARAMS_BASE:].max())
        max_param_diff = float(np.abs(cpu_params_after - cuda_params_after).max())

        passed = bool(
            max_logit_diff < TOL_FWD
            and max_loss_diff < TOL_FWD
            and max_grad_diff < TOL_BWD
            and max_param_diff < TOL_BWD
        )
        print(
            f"  [PARITY B={B},T={T:3d},S={steps}] logit={max_logit_diff:.2e} ce={max_loss_diff:.2e} "
            f"grad={max_grad_diff:.2e} (bhead={max_grad_bhead:.2e}) adamw3={max_param_diff:.2e} PASS={passed}",
            flush=True,
        )
        return {
            "B": B, "T": T, "steps": steps,
            "max_logit_diff": max_logit_diff,
            "max_ce_diff": max_loss_diff,
            "max_grad_diff": max_grad_diff,
            "max_grad_diff_bhead": max_grad_bhead,
            "max_param_diff_3step": max_param_diff,
            "pass": passed,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_memory_separation_init(dev_tokens: torch.Tensor, dev_offsets: torch.Tensor) -> dict:
    """Verify |J-F| == |M-I| == |w_t| == 0 on full dev with CUDA R6a engine."""
    n_dev = len(dev_tokens)
    tmp_dir = Path(tempfile.mkdtemp(prefix="r6a_memsep_"))
    try:
        net = m77.R6a(seed=SEED).float().eval()
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        net.flat_params_np().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        p_l4 = tmp_dir / "l4.f64"
        subprocess.run([
            str(WORKDIR / "train_r6a_077"), "--extract-r6a",
            str(w_bin), str(pe_bin), str(ROOT_068 / "ranked" / "dev"),
            str(p_l4), str(tmp_dir / "h1.f32"), str(tmp_dir / "sc.f32"),
            str(tmp_dir / "ent.f64"), str(tmp_dir / "rows.i32"), str(tmp_dir / "cls.u8"),
        ], env=env, check=True)
        dev_l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_dev, 4)
        F2 = dev_l4[:, 1]

        def run_mj(d0: np.ndarray, tag: str):
            p_d = tmp_dir / f"d_{tag}.u8"
            p_m = tmp_dir / f"m_{tag}.f64"
            p_j = tmp_dir / f"j_{tag}.f64"
            (d0.astype(np.uint8) + 1).tofile(p_d)
            subprocess.run([
                str(WORKDIR / "train_r6a_077"), "--eval-mj-r6a",
                str(w_bin), str(pe_bin), str(ROOT_068 / "ranked" / "dev"),
                str(p_d), str(p_m), str(p_j),
            ], env=env, check=True)
            return np.fromfile(p_m, dtype=np.float64), np.fromfile(p_j, dtype=np.float64)

        rng = np.random.default_rng(7701)
        rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
        I_rand = dev_l4[np.arange(n_dev), rand_d0]
        M_rand, J_rand = run_mj(rand_d0, "rand")
        max_jf = float(np.abs(J_rand - F2).max())
        max_mi = float(np.abs(M_rand - I_rand).max())

        d_a = np.ones(n_dev, dtype=np.int64)
        d_b = np.ones(n_dev, dtype=np.int64)
        flips = []
        off_np = dev_offsets.numpy()
        for doc in range(len(off_np) - 1):
            s0, s1 = int(off_np[doc]), int(off_np[doc + 1])
            if s1 - s0 > 20:
                fp = s0 + min(10, (s1 - s0) // 4)
                d_a[fp] = 0; d_b[fp] = 3
                flips.append((fp, s1))
        M_a, _ = run_mj(d_a, "wa")
        M_b, _ = run_mj(d_b, "wb")
        max_wt = max(abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum())) for fp, s1 in flips)
        passed = bool(max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0)
        print(f"  [MEM-SEP full dev] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} PASS={passed}", flush=True)
        return {"max_abs_J_minus_F": max_jf, "max_abs_M_minus_I": max_mi, "max_abs_wt": max_wt, "pass": passed}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    dev_tokens, dev_offsets = m77.read(ROOT_068 / "ranked", "dev")
    tr_tokens, tr_offsets = m77.read(ROOT_068 / "ranked", "train_main")
    net = m77.R6a(seed=SEED).float().eval()

    print("=== [STEP 0.1] Causality, Rollback/Replay (0 bit-diff) & Zero-Score Uniformity (<1e-6) ===", flush=True)
    res_caus = test_causality_rollback_and_uniform(net, dev_tokens, dev_offsets)

    print("=== [STEP 0.2] Exact FP64 3^4=81 Enumeration Gradient Check (<1e-7) ===", flush=True)
    res_enum = test_fp64_3pow4_enumeration(tr_tokens, tr_offsets)

    print("=== [STEP 0.3] CPU Sequential Autograd vs P40 CUDA Parity (B=2, T=64 & T=512, 3 AdamW steps) ===", flush=True)
    res_p64 = test_cpu_cuda_parity(tr_tokens, tr_offsets, B=2, T=64, steps=3)
    res_p512 = test_cpu_cuda_parity(tr_tokens, tr_offsets, B=2, T=512, steps=3)

    print("=== [STEP 0.4] Full dev Memory Separation (|J-F|=|M-I|=|w_t|=0) ===", flush=True)
    res_msep = test_memory_separation_init(dev_tokens, dev_offsets)

    all_pass = bool(res_caus["all_pass"] and res_enum["pass"] and res_p64["pass"] and res_p512["pass"] and res_msep["pass"])
    report = {
        "date": "2026-12-16",
        "experiment": "v3_p40_r6a_077",
        "causality_rollback_uniform": res_caus,
        "fp64_3pow4_enumeration": res_enum,
        "parity_b2_t64_s3": res_p64,
        "parity_b2_t512_s3": res_p512,
        "memory_separation_full_dev": res_msep,
        "all_pass": all_pass,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = WORKDIR / "step0_report_077.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[STEP 0 DONE] all_pass={all_pass} elapsed={report['elapsed_s']}s -> {out_p}", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
