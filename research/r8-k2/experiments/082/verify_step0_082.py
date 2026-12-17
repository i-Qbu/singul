#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gates for 082 (R8 Unified):
  1. Strict causality (future token perturbation -> 0 bit-diff on past b / p / logits) + uniform-weight 1/n check.
  2. Asymmetric FFN 512 / 2048 structural gate (perturbing shared layers' upper 1,536ch -> loop1_diff=0.0, loop234_diff>0).
  3. Exact CPU sequential autograd vs P40 CUDA parity on R8-Full & R8-Base (B=2, T=64 and R8-Full T=512):
     p_fine/p_coarse/logits/s_pred/CE/RL < 1e-5, ALL parameter grads (base, bhead, stop) < 1e-4, AdamW 3-step < 1e-4.
  4. Pre-training memory-separation negative control on ALL dev 320 articles (arbitrary depths + 1-pos flip):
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
BIN_R8 = WORKDIR / "train_r8_082"

sys.path.insert(0, str(WORKDIR))
import model_r8_082 as m8  # noqa: E402


def run_gpu(cmd: list[str], gpu_id: str = "0"):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    subprocess.run(cmd, env=env, check=True)


def check_causality() -> dict:
    print("[STEP0-1] Causality & uniform-weight check...", flush=True)
    net = m8.R8UnifiedNet(seed=67).float().eval()
    B, T = 2, 32
    g = torch.Generator().manual_seed(8201)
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
        log1, s1, pf1, pc1, _, _ = m8.forward_r8_sequential(net, x, seg, pos, use_coop=True)
        # Perturb future positions t >= 12
        x2 = x.clone()
        x2[:, 12:] = (x2[:, 12:] + 137) % (m8.V - 1) + 1
        log2, s2, pf2, pc2, _, _ = m8.forward_r8_sequential(net, x2, seg, pos, use_coop=True)

        d_pf = float((pf1[:, :12] - pf2[:, :12]).abs().max().item())
        d_pc = float((pc1[:, :12] - pc2[:, :12]).abs().max().item())
        d_log = float((log1[:, :12] - log2[:, :12]).abs().max().item())
        d_s = float((s1[:, :12] - s2[:, :12]).abs().max().item())

        _, _, _, _, _, aux_z = m8.forward_r8_sequential(net, x, seg, pos, use_coop=False, zero_score_test=True)
        unif_err = aux_z["max_uniform_err"]

    ok = (d_pf == 0.0 and d_pc == 0.0 and d_log == 0.0 and d_s == 0.0 and unif_err < 1e-6)
    res = {
        "d_pfine": d_pf,
        "d_pcoarse": d_pc,
        "d_logits": d_log,
        "d_s": d_s,
        "uniform_err": unif_err,
        "pass": ok,
    }
    print(f"  Causality: d_pf={d_pf:.3e}, d_pc={d_pc:.3e}, d_log={d_log:.3e}, d_s={d_s:.3e}, unif={unif_err:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok, f"Causality failed: {res}"
    return res


def check_asym_ffn_512_2048() -> dict:
    print("[STEP0-2] Asymmetric FFN 512 / 2048 structural check...", flush=True)
    net1 = m8.R8UnifiedNet(seed=67).float().eval()
    net2 = copy.deepcopy(net1)
    g_p = torch.Generator().manual_seed(8209)
    with torch.no_grad():
        for blk in net2.base.shared:
            # Perturb upper 1,536 channels [512:2048] of ff1 and ff2 with random noise
            n1 = torch.randn(blk.ff[1].weight[m8.FFN_LOOP1:, :].shape, generator=g_p) * 0.25
            n2 = torch.randn(blk.ff[3].weight[:, m8.FFN_LOOP1:].shape, generator=g_p) * 0.25
            blk.ff[1].weight[m8.FFN_LOOP1:, :].add_(n1)
            blk.ff[3].weight[:, m8.FFN_LOOP1:].add_(n2)

    B, T = 2, 24
    g = torch.Generator().manual_seed(8202)
    x = torch.randint(1, m8.V, (B, T), generator=g)
    x[:, 0] = 0
    seg = torch.zeros((B, T), dtype=torch.long)
    pos = torch.arange(T).unsqueeze(0).expand(B, T).clone()

    with torch.no_grad():
        log1, s1, _, _, _, _ = m8.forward_r8_sequential(net1, x, seg, pos, use_coop=True)
        log2, s2, _, _, _, _ = m8.forward_r8_sequential(net2, x, seg, pos, use_coop=True)
        loop1_diff = float((log1[:, :, 0, :] - log2[:, :, 0, :]).abs().max().item())
        s_diff = float((s1 - s2).abs().max().item())
        loop234_diff = float((log1[:, :, 1:, :] - log2[:, :, 1:, :]).abs().max().item())

    ok = (loop1_diff == 0.0 and s_diff == 0.0 and loop234_diff > 1e-2)
    res = {
        "loop1_diff": loop1_diff,
        "s_diff": s_diff,
        "loop234_diff": loop234_diff,
        "pass": ok,
    }
    print(f"  AsymFFN 512/2048: loop1_diff={loop1_diff:.3e}, s_diff={s_diff:.3e}, loop234_diff={loop234_diff:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    assert ok, f"AsymFFN check failed: {res}"
    return res


def check_cpu_cuda_parity(arm: str, B: int, T: int, steps: int = 3, gpu_id: str = "0") -> dict:
    use_coop = m8.ARM_SPECS[arm]["use_coop"]
    print(f"[STEP0-3] CPU autograd vs P40 CUDA parity ({arm}, B={B}, T={T}, steps={steps})...", flush=True)

    _, train_offsets = m8.read(ROOT_068 / "ranked", "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())

    net = m8.R8UnifiedNet(seed=67).float()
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

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"r8_parity_{arm}_"))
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
        ], gpu_id=gpu_id)

        # CPU reference with exact same AdamW & dual lambda update
        active_params = list(net.base.parameters()) + list(net.bhead.parameters())
        if use_coop:
            active_params += list(net.stop_fc1.parameters()) + list(net.stop_fc2.parameters())
        opt = torch.optim.AdamW(active_params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        lam = lam_init
        ema_excess = 0.0
        n_save = min(B * T, 64)
        cpu_log_s1 = None
        cpu_s_s1 = None
        cpu_pf_s1 = None
        cpu_pc_s1 = None
        cpu_grads_s1 = None
        cpu_exit_s1 = None
        cpu_step_obj = []
        cpu_step_rl = []

        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            logits, s_pred, pf, pc, close_arr, aux = m8.forward_r8_sequential(
                net, xs[s], segs[s], poss[s], use_coop=use_coop
            )
            c_flops = m8.cost_r8(
                aux["w_rows"].ravel(), aux["p_rows"].ravel(), aux["s_rows"].ravel(),
                stopper_mode="coop1" if use_coop else "none",
            ).reshape(B, T, 4)
            c_norm = torch.from_numpy((c_flops / r3_ref).astype(np.float32))
            total_loss, info = m8.compute_r8_loss(
                logits, ys[s], s_pred, c_norm, pf, pc, close_arr,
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

        # Load CUDA outputs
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

        n_base = m8.TOTAL_PARAMS_BASE
        n_bh = m8.TOTAL_PARAMS_BHEAD
        diff_g_base = float(np.max(np.abs(cpu_grads_s1[:n_base] - cu_grads_s1[:n_base])))
        diff_g_bh = float(np.max(np.abs(cpu_grads_s1[n_base:n_base + n_bh] - cu_grads_s1[n_base:n_base + n_bh])))
        diff_g_stop = float(np.max(np.abs(cpu_grads_s1[n_base + n_bh:] - cu_grads_s1[n_base + n_bh:])))
        diff_g_all = max(diff_g_base, diff_g_bh, diff_g_stop)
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
            "grad_all": diff_g_all, "grad_base": diff_g_base, "grad_bhead": diff_g_bh, "grad_stop": diff_g_stop,
            "adamw3": diff_adamw3,
            "pass": ok,
        }
        print(
            f"  Parity[{arm} T={T}]: pf={diff_pf:.2e} pc={diff_pc:.2e} log={diff_log:.2e} s={diff_s:.2e} "
            f"ce={diff_ce:.2e} rl={diff_rl:.2e} g(base={diff_g_base:.2e},bh={diff_g_bh:.2e},st={diff_g_stop:.2e}) "
            f"adamw3={diff_adamw3:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        assert ok, f"Parity failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_memory_separation_dev(pt_path: Path | None = None, gpu_id: str = "0") -> dict:
    tag = "post" if pt_path is not None else "pre"
    print(f"[STEP0-4] Memory separation negative control ({tag}-train, ALL dev 320 articles)...", flush=True)
    net = m8.R8UnifiedNet(seed=67).float().eval()
    if pt_path is not None:
        net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)

    dev_data, dev_off = m8.read(ROOT_068 / "ranked", "dev")
    n_tok = len(dev_data)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"r8_memsep_{tag}_"))
    try:
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        net.flatten_params().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        p_l4 = tmp_dir / "l4.f64"
        p_h1 = tmp_dir / "h1.f32"
        p_sc = tmp_dir / "sc.f32"
        p_ent = tmp_dir / "ent.f64"
        p_rows = tmp_dir / "rows.i32"
        p_cls = tmp_dir / "cls.u8"
        p_scoop = tmp_dir / "scoop.f32"

        run_gpu([
            str(BIN_R8), "--extract", "r8_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_cls), str(p_scoop),
        ], gpu_id=gpu_id)
        l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)

        rng = np.random.default_rng(8204)
        depths_arb = rng.integers(1, 5, size=n_tok, dtype=np.uint8)
        p_dep1 = tmp_dir / "dep1.u8"
        p_m1 = tmp_dir / "m1.f64"
        p_j1 = tmp_dir / "j1.f64"
        depths_arb.tofile(p_dep1)
        run_gpu([
            str(BIN_R8), "--eval-mj", "r8_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(p_dep1), str(p_m1), str(p_j1),
        ], gpu_id=gpu_id)
        m1 = np.fromfile(p_m1, dtype=np.float64)
        j1 = np.fromfile(p_j1, dtype=np.float64)

        # 1-position flip test (flip first position of each article to 1 vs 4)
        depths_flip = depths_arb.copy()
        for s0 in dev_off[:-1].numpy():
            depths_flip[int(s0)] = 4 if depths_flip[int(s0)] != 4 else 1
        p_dep2 = tmp_dir / "dep2.u8"
        p_m2 = tmp_dir / "m2.f64"
        p_j2 = tmp_dir / "j2.f64"
        depths_flip.tofile(p_dep2)
        run_gpu([
            str(BIN_R8), "--eval-mj", "r8_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(p_dep2), str(p_m2), str(p_j2),
        ], gpu_id=gpu_id)
        m2 = np.fromfile(p_m2, dtype=np.float64)

        # Compare against independent l4
        idx = np.arange(n_tok)
        i1 = l4[idx, depths_arb - 1]
        f2 = l4[:, 1]
        max_jf = float(np.max(np.abs(j1 - f2)))
        max_mi = float(np.max(np.abs(m1 - i1)))
        # w_t: difference on non-flipped positions
        non_flipped = np.ones(n_tok, dtype=bool)
        for s0 in dev_off[:-1].numpy():
            non_flipped[int(s0)] = False
        max_wt = float(np.max(np.abs(m1[non_flipped] - m2[non_flipped])))

        ok = (max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0)
        res = {
            "n_tokens": int(n_tok),
            "n_articles": int(len(dev_off) - 1),
            "max_abs_J_minus_F": max_jf,
            "max_abs_M_minus_I": max_mi,
            "max_abs_w_t": max_wt,
            "pass": ok,
        }
        print(f"  MemSep ({tag}, {n_tok} tok): |J-F|={max_jf:.3e}, |M-I|={max_mi:.3e}, |w_t|={max_wt:.3e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok, f"Memory separation failed: {res}"
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    report = {
        "causality": check_causality(),
        "asym_ffn_512_2048": check_asym_ffn_512_2048(),
        "parity_r8_base_T64": check_cpu_cuda_parity("r8_base", B=2, T=64, steps=3, gpu_id=gpu_id),
        "parity_r8_full_T64": check_cpu_cuda_parity("r8_full", B=2, T=64, steps=3, gpu_id=gpu_id),
        "parity_r8_full_T512": check_cpu_cuda_parity("r8_full", B=1, T=512, steps=1, gpu_id=gpu_id),
        "memsep_pretrain_dev": check_memory_separation_dev(pt_path=None, gpu_id=gpu_id),
    }
    report["all_pass"] = all(v["pass"] for v in report.values())
    out_path = WORKDIR / "step0_report_082.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[STEP0-082] ALL GATES PASSED! Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
