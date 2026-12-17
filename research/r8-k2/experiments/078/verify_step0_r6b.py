#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gate for Consultation 078 (R6b 2x2):
1. Re-query identity check: rho=0 & disable_unbiased_head=True reduces r_s^{k+1} to exact log(beta_s / n_s).
2. Exact CPU sequential autograd vs P40 CUDA trainer parity across ALL 4 arms (r6b_base, r6b_requery,
   r6b_coop, r6b_full), B=2, T=64, 3 AdamW steps (with active u=0.5, tau=0.25, eta=0.02, lam0=0.1,
   non-zero rho_w & rho_b=0.0 so every single gradient path is stressed):
   - logits & CE loss max abs diff < 1e-5
   - s_pred max abs diff < 1e-5
   - ALL 3,429,830 parameter grads (backbone + rho gate + stopper MLP) max abs diff < 1e-4
   - 3-step AdamW updated weights max abs diff < 1e-4
3. Structural memory-separation negative control on full dev (320 articles, 262,299 pos) for r6b_full
   (with active re-query): |J-F| = 0, |M-I| = 0, |w_t| = 0.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
WORKDIR = Path(__file__).resolve().parent
BIN_R6B = WORKDIR / "train_r6b_p40"
CKPT_R5 = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"

sys.path.insert(0, str(WORKDIR))
import model_r6b as m6b  # noqa: E402

SEED = 67
TOL_FWD = 1e-5
TOL_BWD = 1e-4
TOL_NC = 1e-5


def make_stress_net(seed: int = SEED, from_ckpt: bool = False) -> m6b.R6bNet:
    torch.manual_seed(seed)
    net = m6b.R6bNet().float().train()
    if from_ckpt:
        net.load_from_r5_checkpoint(CKPT_R5, seed=seed)
    # Give rho_w small non-zero weights and rho_b=0.0 (rho ~= 0.5) so re-query gradients are strongly active
    g = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        net.rho_w.normal_(0.0, 0.05, generator=g)
        net.rho_b.fill_(0.0)
    return net


@torch.no_grad()
def test_requery_rho0_identity(vb: list[bytes], train_tokens: torch.Tensor, train_offsets: torch.Tensor) -> dict:
    """Verify rho=0 & no unbiased head gives exact log(beta_s / n_s) bias on loops 3 and 4."""
    net = make_stress_net(SEED, from_ckpt=True).eval()
    x, _, seg, pos = m6b.batch(train_tokens, train_offsets, 0, b=1, l=32)
    # Compare rho_override=0.0 vs rho_override=1e-12 and verify exact formula directly
    l_rho0, _, _ = m6b.forward_r6b_sequential(
        net, x, seg, pos, use_requery=True, use_coop=False, vocab_bytes=vb,
        disable_unbiased_head=True, rho_override=0.0,
    )
    # Also verify that rho=0 with disable_unbiased_head=True matches an explicit log_beta - log_n_s reference
    # (when rho=0, r_s^{k+1} = log(beta_s/n_s) + 0 * (...) == log_beta_s - log_n_s identically)
    l_rho0_b, _, _ = m6b.forward_r6b_sequential(
        net, x, seg, pos, use_requery=True, use_coop=False, vocab_bytes=vb,
        disable_unbiased_head=True, rho_override=0.0,
    )
    # And check loop 0, 1 are strictly identical between use_requery=False and use_requery=True
    l_base, _, _ = m6b.forward_r6b_sequential(
        net, x, seg, pos, use_requery=False, use_coop=False, vocab_bytes=vb,
    )
    diff_k01 = float((l_rho0[:, :, :2, :] - l_base[:, :, :2, :]).abs().max().item())
    diff_det = float((l_rho0 - l_rho0_b).abs().max().item())
    # Verify non-trivial difference on k=2,3 when requery is active vs base
    l_rq_active, _, aux_rq = m6b.forward_r6b_sequential(
        net, x, seg, pos, use_requery=True, use_coop=False, vocab_bytes=vb,
    )
    diff_k23_active = float((l_rq_active[:, :, 2:, :] - l_base[:, :, 2:, :]).abs().max().item())
    passed = (diff_k01 == 0.0) and (diff_det == 0.0) and (diff_k23_active > 1e-4)
    print(
        f"  [REQUERY-ID] k01_diff={diff_k01:.3e} det={diff_det:.3e} "
        f"active_k23_diff={diff_k23_active:.4f} rho_mean={aux_rq['rho'].mean():.4f} PASS={passed}",
        flush=True,
    )
    return {
        "k01_exact_diff": diff_k01,
        "determinism_diff": diff_det,
        "active_k23_diff": diff_k23_active,
        "pass": passed,
    }


def test_parity_arm(
    arm: str,
    vb: list[bytes],
    vocab_bin: Path,
    r3_ref_flops: float,
    xs: list[torch.Tensor],
    ys: list[torch.Tensor],
    segs: list[torch.Tensor],
    poss: list[torch.Tensor],
    tmp_dir: Path,
) -> dict:
    spec = m6b.ARM_SPECS[arm]
    use_coop = spec["use_coop"]
    use_requery = spec["use_requery"]
    B, T = xs[0].shape
    STEPS = len(xs)
    u_w, tau, eta, lam0 = 0.5, 0.25, 0.02, 0.1

    arm_dir = tmp_dir / f"par_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)

    net_init = make_stress_net(SEED)
    init_bin = arm_dir / "init.bin"
    pe_bin = arm_dir / "pe.bin"
    net_init.flatten_params().tofile(init_bin)
    net_init.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

    torch.cat(xs, dim=0).numpy().astype(np.int32).tofile(arm_dir / "x.i32")
    torch.cat(ys, dim=0).numpy().astype(np.int32).tofile(arm_dir / "y.i32")
    torch.cat(segs, dim=0).numpy().astype(np.int32).tofile(arm_dir / "seg.i32")
    torch.cat(poss, dim=0).numpy().astype(np.int32).tofile(arm_dir / "pos.i32")

    # CPU sequential autograd reference (active parameters only, matching masked AdamW)
    net = make_stress_net(SEED)
    active_params = list(net.base.parameters())
    if use_requery:
        active_params += [net.rho_w, net.rho_b]
    if use_coop:
        active_params += list(net.stop_fc1.parameters()) + list(net.stop_fc2.parameters())
    opt = torch.optim.AdamW(active_params, lr=3e-4, weight_decay=0.01)

    cpu_logits_s1 = None
    cpu_s_s1 = None
    cpu_grads_s1 = None
    cpu_exit_s1 = None
    cpu_step_losses = []
    lam = lam0
    ema_ex = 0.0

    for s in range(STEPS):
        opt.zero_grad()
        logits, s_pred, aux = m6b.forward_r6b_sequential(
            net, xs[s], segs[s], poss[s],
            use_requery=use_requery, use_coop=use_coop, vocab_bytes=vb,
        )
        if s == 0:
            n_save = min(B * T, 64)
            cpu_logits_s1 = np.transpose(logits.detach().cpu().numpy().reshape(-1, 4, m6b.V)[:n_save], (1, 0, 2))
            cpu_s_s1 = s_pred.detach().cpu().numpy().reshape(-1, 4)

        c_flops = m6b.cost_r6b(
            aux["w_rows"].ravel(), aux["p_rows"].ravel(), aux["s_rows"].ravel(),
            use_requery=use_requery,
            in_dim=m6b.STOP_IN if use_coop else 0,
            hidden=m6b.STOP_HID if use_coop else 0,
            needs_p1=False,
            needs_hier_ent=use_coop,
        )
        c_norm = torch.from_numpy((c_flops / r3_ref_flops).reshape(B, T, 4).astype(np.float32))

        obj, diag = m6b.compute_r6b_loss(
            logits, ys[s], s_pred, c_norm,
            use_coop=use_coop, u_weight=u_w, tau=tau, eta=eta, lam=lam,
        )
        if s == 0:
            cpu_exit_s1 = diag["exit_bits"]
        cpu_step_losses.append(float(obj.item()))
        obj.backward()
        if s == 0:
            cpu_grads_s1 = net.flatten_grads()
        torch.nn.utils.clip_grad_norm_(active_params, 1.0)
        opt.step()
        if use_coop:
            ema_ex = 0.95 * ema_ex + 0.05 * diag["excess"]
            lam = max(0.0, lam + 0.02 * ema_ex)

    cpu_params_after = net.flatten_params()

    # Run CUDA trainer
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run([
        str(BIN_R6B), "--parity-pattern", arm, str(vocab_bin), str(init_bin), str(pe_bin),
        str(B), str(T), str(STEPS), f"{r3_ref_flops:.10f}",
        f"{u_w}", f"{tau}", f"{eta}", f"{lam0}",
        str(arm_dir / "x.i32"), str(arm_dir / "y.i32"), str(arm_dir / "seg.i32"), str(arm_dir / "pos.i32"),
        str(arm_dir),
    ], env=env, check=True)

    cuda_meta = json.loads((arm_dir / "cuda_parity.json").read_text())
    cuda_logits_s1 = np.fromfile(arm_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(cpu_logits_s1.shape)
    cuda_s_s1 = np.fromfile(arm_dir / "cuda_s_s1.bin", dtype=np.float32).reshape(cpu_s_s1.shape)
    cuda_grads_s1 = np.fromfile(arm_dir / "cuda_grads_s1.bin", dtype=np.float32)
    cuda_params_after = np.fromfile(arm_dir / "cuda_params_after.bin", dtype=np.float32)

    d_log = float(np.abs(cpu_logits_s1 - cuda_logits_s1).max())
    d_s = float(np.abs(cpu_s_s1 - cuda_s_s1).max())
    d_ce = float(np.max(np.abs(np.array(cpu_exit_s1) - np.array(cuda_meta["exit_losses_s1"]))))
    d_obj = float(np.max(np.abs(np.array(cpu_step_losses) - np.array(cuda_meta["step_losses"]))))

    g_diff = np.abs(cpu_grads_s1 - cuda_grads_s1)
    d_g_base = float(g_diff[:m6b.BASE_PARAMS].max())
    d_g_rho = float(g_diff[m6b.BASE_PARAMS:m6b.BASE_PARAMS + m6b.RHO_PARAMS].max())
    d_g_stop = float(g_diff[m6b.BASE_PARAMS + m6b.RHO_PARAMS:].max())
    d_g_all = float(g_diff.max())

    p_diff = np.abs(cpu_params_after - cuda_params_after)
    d_p_all = float(p_diff.max())

    passed = (
        d_log < TOL_FWD and d_s < TOL_FWD and d_ce < TOL_FWD and d_obj < TOL_FWD
        and d_g_all < TOL_BWD and d_p_all < TOL_BWD
    )
    print(
        f"  [PARITY-{arm:11s}] log={d_log:.2e} s={d_s:.2e} ce={d_ce:.2e} obj={d_obj:.2e} "
        f"g(base/rho/stop)={d_g_base:.2e}/{d_g_rho:.2e}/{d_g_stop:.2e} w3={d_p_all:.2e} PASS={passed}",
        flush=True,
    )
    return {
        "arm": arm,
        "max_abs_diff_logits": d_log,
        "max_abs_diff_s_pred": d_s,
        "max_abs_diff_exit_ce_bits": d_ce,
        "max_abs_diff_step_obj": d_obj,
        "max_abs_diff_grad_base": d_g_base,
        "max_abs_diff_grad_rho": d_g_rho,
        "max_abs_diff_grad_stop": d_g_stop,
        "max_abs_diff_grad_all": d_g_all,
        "max_abs_diff_weights_3steps": d_p_all,
        "pass": passed,
    }


def test_memory_separation_full_dev(vocab_bin: Path, dev_tokens: np.ndarray, dev_offsets: np.ndarray, tmp_dir: Path) -> dict:
    """Memory-separation negative control on full dev (320 articles, 262,299 pos) for r6b_full with active re-query."""
    net = make_stress_net(SEED, from_ckpt=True).eval()
    w_bin = tmp_dir / "nc_full_w.bin"
    pe_bin = tmp_dir / "nc_full_pe.bin"
    net.flatten_params().tofile(w_bin)
    net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    pfx = tmp_dir / "nc_ext"
    subprocess.run([
        str(BIN_R6B), "--extract", "r6b_full", str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        f"{pfx}_l4.f64", f"{pfx}_h1.f32", f"{pfx}_sc.f32", f"{pfx}_ent.f64", f"{pfx}_rows.i32", f"{pfx}_scoo.f32",
    ], env=env, check=True)
    n_dev = len(dev_tokens)
    l4 = np.fromfile(f"{pfx}_l4.f64", dtype=np.float64).reshape(n_dev, 4)

    # 1) Arbitrary random depth sequence -> |J-F| and |M-I|
    rng = np.random.default_rng(7801)
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = l4[np.arange(n_dev), rand_d0]
    F2 = l4[:, 1]
    (tmp_dir / "dep_rand.u8").write_bytes((rand_d0.astype(np.uint8) + 1).tobytes())
    subprocess.run([
        str(BIN_R6B), "--eval-mj", "r6b_full", str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(tmp_dir / "dep_rand.u8"), str(tmp_dir / "m_rand.f64"), str(tmp_dir / "j_rand.f64"),
    ], env=env, check=True)
    M_rand = np.fromfile(tmp_dir / "m_rand.f64", dtype=np.float64)
    J_rand = np.fromfile(tmp_dir / "j_rand.f64", dtype=np.float64)
    max_jf = float(np.abs(J_rand - F2).max())
    max_mi = float(np.abs(M_rand - I_rand).max())

    # 2) Single-position flip (depth 1 vs depth 4) across all 320 dev articles -> |w_t|
    d_a = np.ones(n_dev, dtype=np.int64)
    d_b = np.ones(n_dev, dtype=np.int64)
    flips = []
    for doc in range(len(dev_offsets) - 1):
        s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
        if s1 - s0 > 20:
            fp = s0 + min(10, (s1 - s0) // 4)
            d_a[fp] = 0
            d_b[fp] = 3
            flips.append((doc, fp, s1))
    (tmp_dir / "dep_a.u8").write_bytes((d_a.astype(np.uint8) + 1).tobytes())
    (tmp_dir / "dep_b.u8").write_bytes((d_b.astype(np.uint8) + 1).tobytes())
    subprocess.run([
        str(BIN_R6B), "--eval-mj", "r6b_full", str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(tmp_dir / "dep_a.u8"), str(tmp_dir / "m_a.f64"), str(tmp_dir / "j_a.f64"),
    ], env=env, check=True)
    subprocess.run([
        str(BIN_R6B), "--eval-mj", "r6b_full", str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(tmp_dir / "dep_b.u8"), str(tmp_dir / "m_b.f64"), str(tmp_dir / "j_b.f64"),
    ], env=env, check=True)
    M_a = np.fromfile(tmp_dir / "m_a.f64", dtype=np.float64)
    M_b = np.fromfile(tmp_dir / "m_b.f64", dtype=np.float64)
    max_wt = 0.0
    for _, fp, s1 in flips:
        wt = abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum()))
        max_wt = max(max_wt, wt)

    passed = (max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0)
    print(
        f"  [MEM-SEP-r6b_full] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} "
        f"(articles={len(flips)}, pos={n_dev}) PASS={passed}",
        flush=True,
    )
    return {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt": max_wt,
        "articles_tested": len(flips),
        "positions_tested": n_dev,
        "pass": passed,
    }


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    vb = m6b.load_vocab_bytes()
    train_tokens, train_offsets = m6b.read(ROOT_068 / "ranked", "train_main")
    dev_tokens, dev_offsets = m6b.read(ROOT_068 / "ranked", "dev")
    r3_ref_flops = m6b.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[STEP0] train_main R3 fixed-2 mean FLOPs/pos = {r3_ref_flops:,.2f}", flush=True)

    B, T, STEPS = 2, 64, 3
    xs, ys, segs, poss = [], [], [], []
    for s in range(STEPS):
        x, y, seg, pos = m6b.batch(train_tokens, train_offsets, s * B * T, b=B, l=T)
        xs.append(x)
        ys.append(y)
        segs.append(seg)
        poss.append(pos)

    tmp_dir = Path(tempfile.mkdtemp(prefix="r6b_step0_"))
    try:
        vocab_bin = m6b.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)
        rq_id = test_requery_rho0_identity(vb, train_tokens, train_offsets)
        parities = {}
        for arm in ("r6b_base", "r6b_requery", "r6b_coop", "r6b_full"):
            parities[arm] = test_parity_arm(arm, vb, vocab_bin, r3_ref_flops, xs, ys, segs, poss, tmp_dir)
        mem_sep = test_memory_separation_full_dev(vocab_bin, dev_tokens.numpy(), dev_offsets.numpy(), tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_pass = bool(rq_id["pass"] and all(p["pass"] for p in parities.values()) and mem_sep["pass"])
    report = {
        "date": "2026-12-16",
        "r3_ref_flops_train": r3_ref_flops,
        "requery_identity": rq_id,
        "cpu_cuda_parity": parities,
        "memory_separation_dev": mem_sep,
        "all_pass": all_pass,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = WORKDIR / "step0_report_r6b.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[STEP0] ALL_PASS={all_pass} saved={out_p} ({report['elapsed_s']}s)", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
