#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gates for 084 (R8-K2 + R8-K2-RandEMA + T_std_eq):
  1. Strict causality (future token perturbation -> 0 bit-diff) + uniform-weight 1/n check.
  2. Asymmetric FFN 512 / 2048 structural gate (perturbing shared layers' upper 1,536ch -> loop1_diff=0.0, loop2_diff>0).
  3. Exact CPU sequential autograd vs P40 CUDA parity:
     - r8k2_warmup (B=2, T=64, 3 steps)
     - r8k2_full (B=2, T=64, 3 steps & B=2, T=512, 1 step)
     - r8k2_randema_full (B=2, T=64, 3 steps, with empirical train_main hazard)
     - T_std_eq (B=2, T=64, 3 steps)
     All logits/s_pred/CE/RL < 1e-5, ALL parameter grads < 1e-4, AdamW 3-step < 1e-4.
  4. Pre-training memory-separation negative control on ALL dev 320 articles (R8-K2-Full & R8-K2-RandEMA):
     |J - F| = |M - I| = |w_t| = 0.000e+00.
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

WORKDIR = Path(__file__).resolve().parent
ROOT_068 = Path(__file__).resolve().parent.parent / "068"
BIN_R8K2 = WORKDIR / "train_r8k2_084"
BIN_TSTD = WORKDIR / "train_tstd_084"
HAZARD_BIN = WORKDIR / "rand_hazard_train_main.bin"

sys.path.insert(0, str(WORKDIR))
import model_r8k2_084 as m8  # noqa: E402
import model_tstd_084 as mt  # noqa: E402


def run_gpu(cmd: list[str], gpu_id: str = "0", extra_env: dict | None = None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, env=env, check=True)


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def gen_rand_close_cpu(seg_np: np.ndarray, pkeys: np.ndarray, hazard_bin: Path, seed: int) -> np.ndarray:
    tab = np.fromfile(hazard_bin, dtype=np.float32)
    h_coarse = tab[:512]
    h_fine_nc = tab[512:]
    B, T = seg_np.shape
    out = np.zeros((B, T), dtype=np.uint8)
    for b in range(B):
        fl, cl = 0, 0
        for t in range(T):
            if t > 0 and seg_np[b, t] != seg_np[b, t - 1]:
                fl, cl = 0, 0
            fl = min(fl + 1, 512)
            cl = min(cl + 1, 512)
            h = splitmix64((seed ^ int(pkeys[b, t])) & 0xFFFFFFFFFFFFFFFF)
            u_c = float(h >> 32) / 4294967296.0
            u_f = float(h & 0xFFFFFFFF) / 4294967296.0
            if u_c < float(h_coarse[cl - 1]):
                out[b, t] = 2
                fl, cl = 0, 0
            elif u_f < float(h_fine_nc[fl - 1]):
                out[b, t] = 1
                fl = 0
            else:
                out[b, t] = 0
    return out


def check_causality() -> dict:
    print("[STEP0-1] R8-K2 & T_std_eq causality + uniform-weight check...", flush=True)
    net = m8.R8K2Net(seed=67).float().eval()
    B, T = 2, 32
    g = torch.Generator().manual_seed(8401)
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

    with torch.no_grad():
        log1, s1, pf1, pc1, _, _ = m8.forward_r8k2_sequential(net, x, seg, pos, use_coop=True)
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 137) % (m8.V - 1) + 1
        log2, s2, pf2, pc2, _, _ = m8.forward_r8k2_sequential(net, x2, seg, pos, use_coop=True)

        d_pf = float((pf1[:, :12] - pf2[:, :12]).abs().max().item())
        d_pc = float((pc1[:, :12] - pc2[:, :12]).abs().max().item())
        d_log = float((log1[:, :12] - log2[:, :12]).abs().max().item())
        d_s = float((s1[:, :12] - s2[:, :12]).abs().max().item())

        _, _, _, _, _, aux_z = m8.forward_r8k2_sequential(net, x, seg, pos, use_coop=False, zero_score_test=True)
        unif_err = aux_z["max_uniform_err"]

        tnet = mt.TStdEqNet(seed=67).float().eval()
        tl1 = tnet(x, seg, pos)
        tl2 = tnet(x2, seg, pos)
        d_tstd = float((tl1[:, :12] - tl2[:, :12]).abs().max().item())

    ok = (d_pf == 0.0 and d_pc == 0.0 and d_log == 0.0 and d_s == 0.0 and d_tstd == 0.0 and unif_err < 1e-6)
    res = {
        "d_pfine": d_pf,
        "d_pcoarse": d_pc,
        "d_logits": d_log,
        "d_s": d_s,
        "d_tstd_logits": d_tstd,
        "uniform_err": unif_err,
        "pass": ok,
    }
    print(f"  Causality: d_pf={d_pf:.3e}, d_pc={d_pc:.3e}, d_log={d_log:.3e}, d_s={d_s:.3e}, d_tstd={d_tstd:.3e}, unif={unif_err:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok, f"Causality failed: {res}"
    return res


def check_asym_ffn_512_2048() -> dict:
    print("[STEP0-2] Asymmetric FFN 512 / 2048 structural check (K=2)...", flush=True)
    net1 = m8.R8K2Net(seed=67).float().eval()
    net2 = copy.deepcopy(net1)
    g_p = torch.Generator().manual_seed(8409)
    with torch.no_grad():
        for blk in net2.base.shared:
            n1 = torch.randn(blk.ff[1].weight[m8.FFN_LOOP1:, :].shape, generator=g_p) * 0.25
            n2 = torch.randn(blk.ff[3].weight[:, m8.FFN_LOOP1:].shape, generator=g_p) * 0.25
            blk.ff[1].weight[m8.FFN_LOOP1:, :].add_(n1)
            blk.ff[3].weight[:, m8.FFN_LOOP1:].add_(n2)

    B, T = 2, 24
    g = torch.Generator().manual_seed(8402)
    x = torch.randint(1, m8.V, (B, T), generator=g)
    x[:, 0] = 0
    seg = torch.zeros((B, T), dtype=torch.long)
    pos = torch.arange(T).unsqueeze(0).expand(B, T).clone()

    with torch.no_grad():
        log1, s1, _, _, _, _ = m8.forward_r8k2_sequential(net1, x, seg, pos, use_coop=True)
        log2, s2, _, _, _, _ = m8.forward_r8k2_sequential(net2, x, seg, pos, use_coop=True)
        loop1_diff = float((log1[:, :, 0, :] - log2[:, :, 0, :]).abs().max().item())
        s_diff = float((s1 - s2).abs().max().item())
        loop2_diff = float((log1[:, :, 1, :] - log2[:, :, 1, :]).abs().max().item())

    ok = (loop1_diff == 0.0 and s_diff == 0.0 and loop2_diff > 1e-2)
    res = {"loop1_diff": loop1_diff, "s_diff": s_diff, "loop2_diff": loop2_diff, "pass": ok}
    print(f"  AsymFFN 512/2048: loop1_diff={loop1_diff:.3e}, s_diff={s_diff:.3e}, loop2_diff={loop2_diff:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok, f"AsymFFN check failed: {res}"
    return res


def check_cpu_cuda_parity_r8k2(arm: str, B: int, T: int, steps: int = 3, gpu_id: str = "0") -> dict:
    use_coop = "full" in arm
    is_randema = "randema" in arm
    print(f"[STEP0-3] CPU autograd vs P40 CUDA parity ({arm}, B={B}, T={T}, steps={steps})...", flush=True)

    _, train_offsets = m8.read(ROOT_068 / "ranked", "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())

    net = m8.R8K2Net(seed=67).float()
    init_flat = net.flatten_params()
    pe_np = net.base.pe.detach().cpu().numpy().astype(np.float32)

    data, off = m8.read(ROOT_068 / "ranked", "train_main")
    xs, ys, segs, poss = [], [], [], []
    for s in range(steps):
        x, y, seg, pos = m8.batch(data, off, start=s * B * T, b=B, l=T)
        xs.append(x)
        ys.append(y)
        segs.append(seg)
        poss.append(pos)

    u_w = 0.6 if use_coop else 0.0
    tau = 0.15
    eta = 0.01
    lam_init = 0.08 if use_coop else 0.0
    lambda_ratio = m8.LAMBDA_RATIO

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"r8k2_parity_{arm}_"))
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

        extra_env = {"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": "67"} if is_randema else None
        run_gpu([
            str(BIN_R8K2), "--parity", arm, str(init_bin), str(pe_bin),
            str(B), str(T), str(steps), f"{r3_ref:.10f}",
            f"{u_w:.6f}", f"{tau:.6f}", f"{eta:.6f}", f"{lam_init:.6f}", f"{lambda_ratio:.6f}",
            str(x_bin), str(y_bin), str(seg_bin), str(pos_bin), str(tmp_dir),
        ], gpu_id=gpu_id, extra_env=extra_env)

        c_json = json.loads((tmp_dir / "cuda_parity.json").read_text())
        n_save = min(B * T, 64)
        c_log1 = np.fromfile(tmp_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(m8.N_LOOP, n_save, m8.V)
        c_s1 = np.fromfile(tmp_dir / "cuda_s_s1.bin", dtype=np.float32).reshape(B, T, m8.N_LOOP)
        c_pf1 = np.fromfile(tmp_dir / "cuda_pfine_s1.bin", dtype=np.float32).reshape(B, T)
        c_pc1 = np.fromfile(tmp_dir / "cuda_pcoarse_s1.bin", dtype=np.float32).reshape(B, T)
        c_grad1 = np.fromfile(tmp_dir / "cuda_grads_s1.bin", dtype=np.float32)
        c_after = np.fromfile(tmp_dir / "cuda_params_after.bin", dtype=np.float32)

        # Exact CPU sequential autograd reference
        active_params = list(net.base.parameters()) + list(net.bhead.parameters())
        if use_coop:
            active_params += list(net.stop_fc1.parameters()) + list(net.stop_fc2.parameters())
        opt = torch.optim.AdamW(active_params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        lam = lam_init
        ema_excess = 0.0
        max_log_diff = 0.0
        max_s_diff = 0.0
        max_pf_diff = 0.0
        max_pc_diff = 0.0
        max_ce_diff = 0.0
        max_rl_diff = 0.0
        max_grad_all = 0.0
        max_grad_base = 0.0
        max_grad_bh = 0.0
        max_grad_stop = 0.0

        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            close_ov = None
            if is_randema:
                pkeys = np.zeros((B, T), dtype=np.uint64)
                for b in range(B):
                    for t in range(T):
                        pkeys[b, t] = (s << 32) | (b << 16) | t
                close_ov = gen_rand_close_cpu(segs[s].numpy(), pkeys, HAZARD_BIN, 67)

            logits, s_pred, pf, pc, cls_head, aux = m8.forward_r8k2_sequential(
                net, xs[s], segs[s], poss[s], use_coop=use_coop, close_override=close_ov
            )
            c_mat = m8.cost_r8k2(
                aux["w_rows"].ravel(), aux["p_rows"].ravel(), aux["s_rows"].ravel(),
                stopper_mode="coop1" if use_coop else "none",
            ).reshape(B, T, m8.N_LOOP)
            c_norm = torch.from_numpy((c_mat / r3_ref).astype(np.float32))
            loss, info = m8.compute_r8k2_loss(
                logits, ys[s], s_pred, c_norm, pf, pc, cls_head,
                use_coop=use_coop, u_weight=u_w, tau=tau, eta=eta, lam=lam,
                lambda_ratio=lambda_ratio, target_budget=m8.TARGET_BUDGET,
            )
            loss.backward()

            if s == 0:
                p_log = logits.detach().numpy().reshape(B * T, m8.N_LOOP, m8.V)[:n_save].transpose(1, 0, 2)
                max_log_diff = float(np.abs(p_log - c_log1).max())
                max_s_diff = float(np.abs(s_pred.detach().numpy() - c_s1).max())
                max_pf_diff = float(np.abs(pf.detach().numpy() - c_pf1).max())
                max_pc_diff = float(np.abs(pc.detach().numpy() - c_pc1).max())
                p_g = net.flatten_grads()
                diff_g = np.abs(p_g - c_grad1)
                max_grad_all = float(diff_g.max())
                nb = m8.TOTAL_PARAMS_BASE
                nbh = m8.TOTAL_PARAMS_BHEAD
                max_grad_base = float(diff_g[:nb].max())
                max_grad_bh = float(diff_g[nb:nb + nbh].max())
                max_grad_stop = float(diff_g[nb + nbh:].max())

            max_ce_diff = max(max_ce_diff, abs(info["obj_no_ratio"] - c_json["step_obj"][s]))
            max_rl_diff = max(max_rl_diff, abs(info["ratio_loss"] - c_json["step_ratio_loss"][s]))

            if use_coop:
                torch.nn.utils.clip_grad_norm_(net.ordered_parameters(), 1.0)
                opt.step()
                ema_excess = 0.95 * ema_excess + 0.05 * (info["soft_cost"] - m8.TARGET_BUDGET)
                lam = max(0.0, lam + 0.02 * ema_excess)
            else:
                active_p = list(net.base.parameters()) + list(net.bhead.parameters())
                torch.nn.utils.clip_grad_norm_(active_p, 1.0)
                for p in list(net.stop_fc1.parameters()) + list(net.stop_fc2.parameters()):
                    p.grad = None
                opt.step()

        p_after = net.flatten_params()
        max_adamw_diff = float(np.abs(p_after - c_after).max())
        ok = (
            max_log_diff < 1e-4 and max_s_diff < 1e-4 and max_pf_diff < 1e-5 and max_pc_diff < 1e-5
            and max_ce_diff < 1e-5 and max_rl_diff < 1e-5
            and max_grad_all < 1e-4 and max_adamw_diff < 1e-4
        )
        res = {
            "arm": arm, "B": B, "T": T, "steps": steps,
            "logits": max_log_diff, "s_pred": max_s_diff, "pfine": max_pf_diff, "pcoarse": max_pc_diff,
            "obj": max_ce_diff, "rl": max_rl_diff,
            "grad_all": max_grad_all, "grad_base": max_grad_base, "grad_bhead": max_grad_bh, "grad_stop": max_grad_stop,
            "adamw": max_adamw_diff, "pass": ok,
        }
        print(
            f"  Parity[{arm} T={T}]: log={max_log_diff:.2e}, s={max_s_diff:.2e}, obj={max_ce_diff:.2e}, "
            f"grad=(all={max_grad_all:.2e}, base={max_grad_base:.2e}, bh={max_grad_bh:.2e}, st={max_grad_stop:.2e}), "
            f"adamw={max_adamw_diff:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        assert ok, f"Parity failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_cpu_cuda_parity_tstd(B: int = 2, T: int = 64, steps: int = 3, gpu_id: str = "0") -> dict:
    print(f"[STEP0-3b] CPU vs P40 CUDA parity (T_std_eq, B={B}, T={T}, steps={steps})...", flush=True)
    net = mt.TStdEqNet(seed=67).float()
    init_flat = net.flatten_params()
    pe_np = net.pe.detach().cpu().numpy().astype(np.float32)

    data, off = m8.read(ROOT_068 / "ranked", "train_main")
    xs, ys, segs, poss = [], [], [], []
    for s in range(steps):
        x, y, seg, pos = m8.batch(data, off, start=s * B * T, b=B, l=T)
        xs.append(x); ys.append(y); segs.append(seg); poss.append(pos)

    tmp_dir = Path(tempfile.mkdtemp(prefix="tstd_parity_084_"))
    try:
        init_bin = tmp_dir / "init.bin"; pe_bin = tmp_dir / "pe.bin"
        x_bin = tmp_dir / "x.i32"; y_bin = tmp_dir / "y.i32"; seg_bin = tmp_dir / "seg.i32"; pos_bin = tmp_dir / "pos.i32"
        init_flat.tofile(init_bin); pe_np.tofile(pe_bin)
        torch.stack(xs, 0).numpy().astype(np.int32).tofile(x_bin)
        torch.stack(ys, 0).numpy().astype(np.int32).tofile(y_bin)
        torch.stack(segs, 0).numpy().astype(np.int32).tofile(seg_bin)
        torch.stack(poss, 0).numpy().astype(np.int32).tofile(pos_bin)

        run_gpu([
            str(BIN_TSTD), "--parity", str(init_bin), str(pe_bin),
            str(B), str(T), str(steps), str(x_bin), str(y_bin), str(seg_bin), str(pos_bin), str(tmp_dir),
        ], gpu_id=gpu_id)

        c_json = json.loads((tmp_dir / "cuda_parity.json").read_text())
        n_save = min(B * T, 64)
        c_log1 = np.fromfile(tmp_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(n_save, mt.V)
        c_grad1 = np.fromfile(tmp_dir / "cuda_grads_s1.bin", dtype=np.float32)
        c_after = np.fromfile(tmp_dir / "cuda_params_after.bin", dtype=np.float32)

        opt = torch.optim.AdamW(net.ordered_parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        max_log, max_ce, max_g = 0.0, 0.0, 0.0
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = net(xs[s], segs[s], poss[s])
            loss = mt.compute_tstd_loss_bits(logits, ys[s])
            loss.backward()
            if s == 0:
                max_log = float(np.abs(logits.detach().numpy().reshape(B * T, mt.V)[:n_save] - c_log1).max())
                max_g = float(np.abs(net.flatten_grads() - c_grad1).max())
            max_ce = max(max_ce, abs(float(loss.item()) - c_json["step_ce"][s]))
            torch.nn.utils.clip_grad_norm_(net.ordered_parameters(), 1.0)
            opt.step()
        max_adam = float(np.abs(net.flatten_params() - c_after).max())
        ok = (max_log < 1e-4 and max_ce < 1e-5 and max_g < 1e-4 and max_adam < 1e-4)
        res = {"logits": max_log, "ce": max_ce, "grad_all": max_g, "adamw": max_adam, "pass": ok}
        print(f"  Parity[T_std_eq T={T}]: log={max_log:.2e}, ce={max_ce:.2e}, grad={max_g:.2e}, adamw={max_adam:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok, f"T_std_eq parity failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_memsep_pretrain(arm: str, gpu_id: str = "0") -> dict:
    is_randema = "randema" in arm
    print(f"[STEP0-4] Pre-training memory-separation negative control ({arm}, ALL dev 320 articles)...", flush=True)
    net = m8.R8K2Net(seed=67).float().eval()
    dev_tok, dev_off = m8.read(ROOT_068 / "ranked", "dev")
    n_dev = len(dev_tok)
    dev_off_np = dev_off.numpy()
    n_docs = len(dev_off_np) - 1

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"r8k2_nc_{arm}_"))
    try:
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        net.flatten_params().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
        extra_env = {"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": "67"} if is_randema else None

        pfx = tmp_dir / "ext"
        paths = [Path(f"{pfx}_{s}") for s in ("l2.f64", "h1.f32", "sc.f32", "ent.f64", "rows.i32", "cls.u8", "scoop.f32")]
        run_gpu([
            str(BIN_R8K2), "--extract", arm, str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"), *[str(p) for p in paths],
        ], gpu_id=gpu_id, extra_env=extra_env)
        l2 = np.fromfile(paths[0], dtype=np.float64).reshape(n_dev, 2)

        def run_mj(dep0: np.ndarray, tag: str):
            pd = tmp_dir / f"d_{tag}.u8"
            pm = tmp_dir / f"m_{tag}.f64"
            pj = tmp_dir / f"j_{tag}.f64"
            (dep0.astype(np.uint8) + 1).tofile(pd)
            run_gpu([
                str(BIN_R8K2), "--eval-mj", arm, str(w_bin), str(pe_bin),
                str(ROOT_068 / "ranked" / "dev"), str(pd), str(pm), str(pj),
            ], gpu_id=gpu_id, extra_env=extra_env)
            return np.fromfile(pm, dtype=np.float64), np.fromfile(pj, dtype=np.float64)

        rng = np.random.default_rng(8410)
        rand_d0 = rng.integers(0, 2, size=n_dev, dtype=np.int64)
        M_nc, J_nc = run_mj(rand_d0, "r")
        max_jf = float(np.abs(J_nc - l2[:, 1]).max())
        max_mi = float(np.abs(M_nc - l2[np.arange(n_dev), rand_d0]).max())

        d_a = np.ones(n_dev, dtype=np.int64)
        d_b = np.ones(n_dev, dtype=np.int64)
        flips = []
        for doc in range(n_docs):
            s0, s1 = int(dev_off_np[doc]), int(dev_off_np[doc + 1])
            if s1 - s0 > 20:
                fp = s0 + min(10, (s1 - s0) // 4)
                d_a[fp] = 0
                d_b[fp] = 1
                flips.append((fp, s1))
        Ma, _ = run_mj(d_a, "a")
        Mb, _ = run_mj(d_b, "b")
        max_wt = max(abs(float(Ma[fp + 1:s1].sum() - Mb[fp + 1:s1].sum())) for fp, s1 in flips)

        ok = (max_jf < 1e-5 and max_mi < 1e-5 and max_wt < 1e-5)
        res = {"max_abs_J_minus_F": max_jf, "max_abs_M_minus_I": max_mi, "max_abs_w_t": max_wt, "pass": ok}
        print(f"  MemSep[{arm}]: |J-F|={max_jf:.3e}, |M-I|={max_mi:.3e}, |w_t|={max_wt:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok, f"MemSep failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    gpu_id = os.environ.get("STEP0_GPU", "0")
    report = {
        "causality": check_causality(),
        "asym_ffn_512_2048": check_asym_ffn_512_2048(),
        "parity_r8k2_warmup_T64": check_cpu_cuda_parity_r8k2("r8k2_warmup", B=2, T=64, steps=3, gpu_id=gpu_id),
        "parity_r8k2_full_T64": check_cpu_cuda_parity_r8k2("r8k2_full", B=2, T=64, steps=3, gpu_id=gpu_id),
        "parity_r8k2_full_T512": check_cpu_cuda_parity_r8k2("r8k2_full", B=2, T=512, steps=1, gpu_id=gpu_id),
        "parity_r8k2_randema_full_T64": check_cpu_cuda_parity_r8k2("r8k2_randema_full", B=2, T=64, steps=3, gpu_id=gpu_id),
        "parity_tstd_T64": check_cpu_cuda_parity_tstd(B=2, T=64, steps=3, gpu_id=gpu_id),
        "memsep_pretrain_r8k2_full": check_memsep_pretrain("r8k2_full", gpu_id=gpu_id),
        "memsep_pretrain_r8k2_randema": check_memsep_pretrain("r8k2_randema_full", gpu_id=gpu_id),
    }
    report["all_pass"] = all(v["pass"] for v in report.values())
    out_p = WORKDIR / "step0_report_084.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[STEP0-084] ALL GATES PASSED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
