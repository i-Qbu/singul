#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gate for Consultation 080 (Plan B vs Plan C):
1. Plan C Asymmetric FFN exact structural check: mutating shared ff1[512:] & ff2[:, 512:]
   produces EXACT 0.0 diff on loop-1 logits and non-zero diff on loops 2..4.
2. Exact CPU sequential autograd vs P40 CUDA trainer parity across ALL 3 arms
   (planb_2stage, planc_asym, planc_base), B=2, T=64, 3 AdamW steps:
   - logits, s_pred, exit CE, step obj max abs diff < 1e-5
   - ALL 3,462,792 parameter grads (base, s1c, pb1, pb2) max abs diff < 1e-4
   - 3-step AdamW updated weights max abs diff < 1e-4
3. Structural memory-separation negative control on full dev (320 articles, 262,299 pos)
   for BOTH planb_2stage and planc_asym: |J-F| = 0, |M-I| = 0, |w_t| = 0.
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
BIN_PBC = WORKDIR / "train_planbc_p40"
CKPT_R5 = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"

sys.path.insert(0, str(WORKDIR))
import model_planbc as mpbc  # noqa: E402

SEED = 67
TOL_FWD = 1e-5
TOL_BWD = 1e-4
ALL_ARMS = ("planb_2stage", "planc_asym", "planc_base")


def make_stress_net(seed: int = SEED, from_ckpt: bool = False) -> mpbc.PlanBCNet:
    torch.manual_seed(seed)
    net = mpbc.PlanBCNet().float().train()
    if from_ckpt:
        net.load_from_r5_checkpoint(CKPT_R5, seed=seed)
    return net


@torch.no_grad()
def test_planc_asym_structural(vb: list[bytes], train_tokens: torch.Tensor, train_offsets: torch.Tensor) -> dict:
    """Verify loop-1 logits are strictly invariant (0.0 diff) to upper 512 FFN channels of shared layers."""
    net1 = make_stress_net(SEED, from_ckpt=True).eval()
    net2 = make_stress_net(SEED, from_ckpt=True).eval()
    for blk in net2.base.shared:
        blk.ff[1].weight[mpbc.FFN_HALF:, :].add_(0.5)
        blk.ff[3].weight[:, mpbc.FFN_HALF:].add_(0.5)
    x, _, seg, pos = mpbc.batch(train_tokens, train_offsets, 0, b=1, l=32)
    l1, _, _ = mpbc.forward_planbc_sequential(net1, x, seg, pos, False, True, True, vocab_bytes=vb)
    l2, _, _ = mpbc.forward_planbc_sequential(net2, x, seg, pos, False, True, True, vocab_bytes=vb)
    diff_k0 = float((l1[:, :, 0, :] - l2[:, :, 0, :]).abs().max().item())
    diff_k13 = float((l1[:, :, 1:, :] - l2[:, :, 1:, :]).abs().max().item())
    passed = (diff_k0 == 0.0) and (diff_k13 > 1e-2)
    print(f"  [PLANC-ASYM-STRUCT] loop1_diff={diff_k0:.3e} loop234_diff={diff_k13:.4f} PASS={passed}", flush=True)
    return {"loop1_upper512_diff": diff_k0, "loop234_upper512_diff": diff_k13, "pass": passed}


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
    spec = mpbc.ARM_SPECS[arm]
    use_planb = spec["use_planb"]
    use_coop_1stage = spec["use_coop_1stage"]
    use_asym_ffn = spec["use_asym_ffn"]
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

    net = make_stress_net(SEED)
    active_params = list(net.base.parameters())
    if use_coop_1stage:
        active_params += list(net.s1c_fc1.parameters()) + list(net.s1c_fc2.parameters())
    if use_planb:
        active_params += (
            list(net.pb1_fc1.parameters()) + list(net.pb1_fc2.parameters())
            + list(net.pb2_fc1.parameters()) + list(net.pb2_fc2.parameters())
        )
    opt = torch.optim.AdamW(active_params, lr=3e-4, weight_decay=0.01)

    cpu_logits_s1 = cpu_s_s1 = cpu_grads_s1 = cpu_exit_s1 = None
    cpu_step_losses = []
    lam = lam0
    ema_ex = 0.0
    stopper_mode = "planb_2s" if use_planb else ("coop1" if use_coop_1stage else "none")

    for s in range(STEPS):
        opt.zero_grad()
        logits, s_pred, aux = mpbc.forward_planbc_sequential(
            net, xs[s], segs[s], poss[s],
            use_planb=use_planb, use_coop_1stage=use_coop_1stage,
            use_asym_ffn=use_asym_ffn, vocab_bytes=vb,
        )
        if s == 0:
            n_save = min(B * T, 64)
            cpu_logits_s1 = np.transpose(logits.detach().cpu().numpy().reshape(-1, 4, mpbc.V)[:n_save], (1, 0, 2))
            cpu_s_s1 = s_pred.detach().cpu().numpy().reshape(-1, 4)

        c_flops = mpbc.cost_planbc(
            aux["w_rows"].ravel(), aux["p_rows"].ravel(), aux["s_rows"].ravel(),
            use_asym_ffn=use_asym_ffn, stopper_mode=stopper_mode,
        )
        c_norm = torch.from_numpy((c_flops / r3_ref_flops).reshape(B, T, 4).astype(np.float32))

        obj, diag = mpbc.compute_planbc_loss(
            logits, ys[s], s_pred, c_norm,
            use_planb=use_planb, use_coop_1stage=use_coop_1stage,
            u_weight=u_w, tau=tau, eta=eta, lam=lam,
        )
        if s == 0:
            cpu_exit_s1 = diag["exit_bits"]
        cpu_step_losses.append(float(obj.item()))
        obj.backward()
        if s == 0:
            cpu_grads_s1 = net.flatten_grads()
        torch.nn.utils.clip_grad_norm_(active_params, 1.0)
        opt.step()
        if use_planb or use_coop_1stage:
            ema_ex = 0.95 * ema_ex + 0.05 * diag["excess"]
            lam = max(0.0, lam + 0.02 * ema_ex)

    cpu_params_after = net.flatten_params()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run([
        str(BIN_PBC), "--parity-pattern", arm, str(vocab_bin), str(init_bin), str(pe_bin),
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
    o0 = mpbc.BASE_PARAMS
    o1 = o0 + mpbc.S1C_PARAMS
    o2 = o1 + mpbc.PB1_PARAMS
    d_g_base = float(g_diff[:o0].max())
    d_g_s1c = float(g_diff[o0:o1].max())
    d_g_pb1 = float(g_diff[o1:o2].max())
    d_g_pb2 = float(g_diff[o2:].max())
    d_g_all = float(g_diff.max())

    p_diff = np.abs(cpu_params_after - cuda_params_after)
    d_p_all = float(p_diff.max())

    passed = (
        d_log < TOL_FWD and d_s < TOL_FWD and d_ce < TOL_FWD and d_obj < TOL_FWD
        and d_g_all < TOL_BWD and d_p_all < TOL_BWD
    )
    print(
        f"  [PARITY-{arm:12s}] log={d_log:.2e} s={d_s:.2e} ce={d_ce:.2e} obj={d_obj:.2e} "
        f"g(base/s1c/pb1/pb2)={d_g_base:.2e}/{d_g_s1c:.2e}/{d_g_pb1:.2e}/{d_g_pb2:.2e} w3={d_p_all:.2e} PASS={passed}",
        flush=True,
    )
    return {
        "arm": arm,
        "max_abs_diff_logits": d_log,
        "max_abs_diff_s_pred": d_s,
        "max_abs_diff_exit_ce_bits": d_ce,
        "max_abs_diff_step_obj": d_obj,
        "max_abs_diff_grad_base": d_g_base,
        "max_abs_diff_grad_s1c": d_g_s1c,
        "max_abs_diff_grad_pb1": d_g_pb1,
        "max_abs_diff_grad_pb2": d_g_pb2,
        "max_abs_diff_grad_all": d_g_all,
        "max_abs_diff_weights_3steps": d_p_all,
        "pass": passed,
    }


def test_memory_separation_full_dev(arm: str, vocab_bin: Path, dev_tokens: np.ndarray, dev_offsets: np.ndarray, tmp_dir: Path) -> dict:
    net = make_stress_net(SEED, from_ckpt=True).eval()
    w_bin = tmp_dir / f"nc_{arm}_w.bin"
    pe_bin = tmp_dir / f"nc_{arm}_pe.bin"
    net.flatten_params().tofile(w_bin)
    net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    pfx = tmp_dir / f"nc_ext_{arm}"
    subprocess.run([
        str(BIN_PBC), "--extract", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        f"{pfx}_l4.f64", f"{pfx}_h1.f32", f"{pfx}_sc.f32", f"{pfx}_ent.f64", f"{pfx}_rows.i32", f"{pfx}_scoo.f32",
    ], env=env, check=True)
    n_dev = len(dev_tokens)
    l4 = np.fromfile(f"{pfx}_l4.f64", dtype=np.float64).reshape(n_dev, 4)

    rng = np.random.default_rng(8001 if arm == "planb_2stage" else 8002)
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = l4[np.arange(n_dev), rand_d0]
    F2 = l4[:, 1]
    (tmp_dir / f"dep_{arm}_rand.u8").write_bytes((rand_d0.astype(np.uint8) + 1).tobytes())
    subprocess.run([
        str(BIN_PBC), "--eval-mj", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(tmp_dir / f"dep_{arm}_rand.u8"), str(tmp_dir / f"m_{arm}_rand.f64"), str(tmp_dir / f"j_{arm}_rand.f64"),
    ], env=env, check=True)
    M_rand = np.fromfile(tmp_dir / f"m_{arm}_rand.f64", dtype=np.float64)
    J_rand = np.fromfile(tmp_dir / f"j_{arm}_rand.f64", dtype=np.float64)
    max_jf = float(np.abs(J_rand - F2).max())
    max_mi = float(np.abs(M_rand - I_rand).max())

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
    (tmp_dir / f"dep_{arm}_a.u8").write_bytes((d_a.astype(np.uint8) + 1).tobytes())
    (tmp_dir / f"dep_{arm}_b.u8").write_bytes((d_b.astype(np.uint8) + 1).tobytes())
    subprocess.run([
        str(BIN_PBC), "--eval-mj", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(tmp_dir / f"dep_{arm}_a.u8"), str(tmp_dir / f"m_{arm}_a.f64"), str(tmp_dir / f"j_{arm}_a.f64"),
    ], env=env, check=True)
    subprocess.run([
        str(BIN_PBC), "--eval-mj", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(tmp_dir / f"dep_{arm}_b.u8"), str(tmp_dir / f"m_{arm}_b.f64"), str(tmp_dir / f"j_{arm}_b.f64"),
    ], env=env, check=True)
    M_a = np.fromfile(tmp_dir / f"m_{arm}_a.f64", dtype=np.float64)
    M_b = np.fromfile(tmp_dir / f"m_{arm}_b.f64", dtype=np.float64)
    max_wt = 0.0
    for _, fp, s1 in flips:
        wt = abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum()))
        max_wt = max(max_wt, wt)

    passed = (max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0)
    print(
        f"  [MEM-SEP-{arm:12s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} "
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
    vb = mpbc.load_vocab_bytes()
    train_tokens, train_offsets = mpbc.read(ROOT_068 / "ranked", "train_main")
    dev_tokens, dev_offsets = mpbc.read(ROOT_068 / "ranked", "dev")
    r3_ref_flops = mpbc.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[STEP0-080] train_main R3 fixed-2 mean FLOPs/pos = {r3_ref_flops:,.2f}", flush=True)

    B, T, STEPS = 2, 64, 3
    xs, ys, segs, poss = [], [], [], []
    for s in range(STEPS):
        x, y, seg, pos = mpbc.batch(train_tokens, train_offsets, s * B * T, b=B, l=T)
        xs.append(x); ys.append(y); segs.append(seg); poss.append(pos)

    tmp_dir = Path(tempfile.mkdtemp(prefix="planbc_step0_"))
    try:
        vocab_bin = mpbc.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)
        asym_struct = test_planc_asym_structural(vb, train_tokens, train_offsets)
        parities = {}
        for arm in ALL_ARMS:
            parities[arm] = test_parity_arm(arm, vb, vocab_bin, r3_ref_flops, xs, ys, segs, poss, tmp_dir)
        mem_sep = {}
        for arm in ("planb_2stage", "planc_asym"):
            mem_sep[arm] = test_memory_separation_full_dev(arm, vocab_bin, dev_tokens.numpy(), dev_offsets.numpy(), tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_pass = bool(
        asym_struct["pass"]
        and all(p["pass"] for p in parities.values())
        and all(m["pass"] for m in mem_sep.values())
    )
    report = {
        "date": "2026-12-16",
        "r3_ref_flops_train": r3_ref_flops,
        "planc_asym_structural": asym_struct,
        "cpu_cuda_parity": parities,
        "memory_separation_dev": mem_sep,
        "all_pass": all_pass,
        "elapsed_s": time.time() - t0,
    }
    out_p = WORKDIR / "step0_report_planbc.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[STEP0-080] ALL_PASS={all_pass} (elapsed {report['elapsed_s']:.1f}s) -> {out_p}", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
