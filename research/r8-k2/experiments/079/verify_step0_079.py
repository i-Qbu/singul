#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gates for 079 (R7-HNet) on P40 GPU 0 (CUDA_VISIBLE_DEVICES=0):
1. Causality (future token mutation -> 0 bit-diff on past b, p1, p2, p_fine, p_coarse, logits;
   cross-article isolation -> 0 bit-diff; zero-score uniform 1/n check < 1e-6).
2. CPU sequential autograd vs P40 CUDA trainer (B=2, T=64 and B=2, T=512, AdamW 3 steps):
   - p_fine / p_coarse < 1e-5, logits < 1e-5, CE < 1e-5, Ratio Loss < 1e-5
   - all parameter grads (base + every H-Net boundary head tensor) < 1e-4
   - AdamW 3-step updated params < 1e-4
3. Memory separation negative control on full dev 320 articles (|J-F|=|M-I|=|w_t|=0).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
BIN_079 = WORKDIR / "train_r7_hnet_079"

sys.path.insert(0, str(WORKDIR))
import model_r7_hnet_079 as m79  # noqa: E402


def run_gpu0(cmd: list[str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run(cmd, env=env, check=True)


def check_causality_and_uniform():
    print("=== [STEP 0.1] Causality (Future Mutation & Article Isolation) + Uniform 1/n ===", flush=True)
    net = m79.R7HNet(seed=67).float().eval()
    # Slightly perturb w1, w2 from 0 so linear terms are also active in causality check
    with torch.no_grad():
        g = torch.Generator().manual_seed(999)
        net.bhead.w1.normal_(0.0, 0.05, generator=g)
        net.bhead.w2.normal_(0.0, 0.05, generator=g)

    T = 40
    rng = np.random.default_rng(7901)
    x_a = torch.from_numpy(rng.integers(0, m79.V, size=(1, T), dtype=np.int64))
    seg = torch.tensor([[0] * 18 + [1] * 22], dtype=torch.long)
    pos = torch.tensor([list(range(18)) + list(range(22))], dtype=torch.long)

    # Future mutation after t0=11
    t0 = 11
    x_b = x_a.clone()
    x_b[0, t0 + 1:] = torch.tensor(rng.integers(0, m79.V, size=T - (t0 + 1)), dtype=torch.long)

    with torch.no_grad():
        zb_a, p1_a, p2_a, pf_a, pc_a, wk_a, wv_a = m79.forward_r7_bottom_and_head(net, x_a, seg, pos)
        cls_a = m79.hard_close_from_probs(p1_a, p2_a)
        log_a, uni_err = m79.forward_r7_upper_sequential(net, zb_a, wk_a, wv_a, seg, pf_a, pc_a, cls_a, zero_score_test=True)
        log_a_real = m79.forward_r7_upper_sequential(net, zb_a, wk_a, wv_a, seg, pf_a, pc_a, cls_a, zero_score_test=False)

        zb_b, p1_b, p2_b, pf_b, pc_b, wk_b, wv_b = m79.forward_r7_bottom_and_head(net, x_b, seg, pos)
        cls_b = m79.hard_close_from_probs(p1_b, p2_b)
        log_b_real = m79.forward_r7_upper_sequential(net, zb_b, wk_b, wv_b, seg, pf_b, pc_b, cls_b, zero_score_test=False)

    d_zb = float((zb_a[:, :t0 + 1] - zb_b[:, :t0 + 1]).abs().max().item())
    d_p = float(max(
        (p1_a[:, :t0 + 1] - p1_b[:, :t0 + 1]).abs().max().item(),
        (p2_a[:, :t0 + 1] - p2_b[:, :t0 + 1]).abs().max().item(),
        (pf_a[:, :t0 + 1] - pf_b[:, :t0 + 1]).abs().max().item(),
        (pc_a[:, :t0 + 1] - pc_b[:, :t0 + 1]).abs().max().item(),
    ))
    d_log = float((log_a_real[:, :t0 + 1] - log_b_real[:, :t0 + 1]).abs().max().item())

    # Cross-article isolation: mutate article 0, check article 1 (t >= 18) is 0 bit-diff
    x_c = x_a.clone()
    x_c[0, :18] = torch.tensor(rng.integers(0, m79.V, size=18), dtype=torch.long)
    with torch.no_grad():
        zb_c, p1_c, p2_c, pf_c, pc_c, wk_c, wv_c = m79.forward_r7_bottom_and_head(net, x_c, seg, pos)
        cls_c = m79.hard_close_from_probs(p1_c, p2_c)
        log_c_real = m79.forward_r7_upper_sequential(net, zb_c, wk_c, wv_c, seg, pf_c, pc_c, cls_c, zero_score_test=False)

    d_art_zb = float((zb_a[:, 18:] - zb_c[:, 18:]).abs().max().item())
    d_art_p = float(max(
        (pf_a[:, 18:] - pf_c[:, 18:]).abs().max().item(),
        (pc_a[:, 18:] - pc_c[:, 18:]).abs().max().item(),
    ))
    d_art_log = float((log_a_real[:, 18:] - log_c_real[:, 18:]).abs().max().item())

    passed = (
        d_zb == 0.0 and d_p == 0.0 and d_log == 0.0
        and d_art_zb == 0.0 and d_art_p == 0.0 and d_art_log == 0.0
        and uni_err < 1e-6
    )
    print(
        f"  future_mut: d_b={d_zb:.3e} d_p={d_p:.3e} d_log={d_log:.3e} | "
        f"cross_art: d_b={d_art_zb:.3e} d_p={d_art_p:.3e} d_log={d_art_log:.3e} | "
        f"uni_1/n={uni_err:.3e} PASS={passed}",
        flush=True,
    )
    assert passed, "Causality / Uniform check FAILED"
    return {
        "future_mut_max_diff": {"b": d_zb, "p": d_p, "logits": d_log},
        "cross_article_max_diff": {"b": d_art_zb, "p": d_art_p, "logits": d_art_log},
        "uniform_1_over_n_err": uni_err,
        "pass": passed,
    }


def check_cpu_cuda_parity(B: int, T: int, steps: int = 3, lambda_ratio: float = 0.05):
    print(f"=== [STEP 0.2] CPU Sequential Autograd vs P40 CUDA (B={B}, T={T}, AdamW {steps} steps) ===", flush=True)
    tok, doc = m79.read(ROOT_068 / "ranked", "train_main")
    net = m79.R7HNet(seed=67).float().train()
    # Slightly activate w1, w2 and force some hard boundaries in parity test so both F>0 and linear terms are exercised!
    with torch.no_grad():
        g = torch.Generator().manual_seed(7902)
        net.bhead.w1.normal_(0.0, 0.05, generator=g)
        net.bhead.w2.normal_(0.0, 0.05, generator=g)
        net.bhead.beta.copy_(torch.tensor([-0.6, -0.9], dtype=torch.float32))

    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"r7_parity_T{T}_"))
    try:
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        net.flat_params_np().tofile(init_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        all_x, all_y, all_seg, all_pos = [], [], [], []
        batches = []
        for s in range(steps):
            x, y, seg, pos = m79.batch(tok, doc, 67 + s * 13, B, T)
            batches.append((x, y, seg, pos))
            all_x.append(x.numpy().astype(np.int32).ravel())
            all_y.append(y.numpy().astype(np.int32).ravel())
            all_seg.append(seg.numpy().astype(np.int32).ravel())
            all_pos.append(pos.numpy().astype(np.int32).ravel())

        np.concatenate(all_x).tofile(tmp_dir / "x.i32")
        np.concatenate(all_y).tofile(tmp_dir / "y.i32")
        np.concatenate(all_seg).tofile(tmp_dir / "seg.i32")
        np.concatenate(all_pos).tofile(tmp_dir / "pos.i32")

        run_gpu0([
            str(BIN_079), "--parity-r7",
            str(init_bin), str(pe_bin),
            str(B), str(T), str(steps), str(lambda_ratio),
            str(tmp_dir / "x.i32"), str(tmp_dir / "y.i32"),
            str(tmp_dir / "seg.i32"), str(tmp_dir / "pos.i32"),
            str(tmp_dir),
        ])

        n_save = min(B * T, 64)
        cpu_logits_s1 = None
        cpu_pf_s1 = None
        cpu_pc_s1 = None
        cpu_grads_s1 = None
        cpu_ce_steps = []
        cpu_rl_steps = []

        for s, (x, y, seg, pos) in enumerate(batches):
            opt.zero_grad()
            z_bot, p1, p2, pf, pc, wk, wv = m79.forward_r7_bottom_and_head(net, x, seg, pos)
            cls = m79.hard_close_from_probs(p1, p2)
            logits = m79.forward_r7_upper_sequential(net, z_bot, wk, wv, seg, pf, pc, cls)
            ce = m79.per_pos_weighted_ce_bits(logits, y).mean()
            rl, _ = m79.compute_ratio_loss(pf, pc, cls, lambda_ratio)
            loss = ce + rl
            loss.backward()
            if s == 0:
                cpu_logits_s1 = logits.detach().cpu().numpy().reshape(B * T, 4, m79.V)[:n_save].transpose(1, 0, 2).copy()
                cpu_pf_s1 = pf.detach().cpu().numpy().ravel().copy()
                cpu_pc_s1 = pc.detach().cpu().numpy().ravel().copy()
                cpu_grads_s1 = net.flat_grads_np().copy()
            cpu_ce_steps.append(float(ce.item()))
            cpu_rl_steps.append(float(rl.item()))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        cpu_after = net.flat_params_np()

        cuda_logits_s1 = np.fromfile(tmp_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, n_save, m79.V)
        cuda_pf_s1 = np.fromfile(tmp_dir / "cuda_pfine_s1.bin", dtype=np.float32)
        cuda_pc_s1 = np.fromfile(tmp_dir / "cuda_pcoarse_s1.bin", dtype=np.float32)
        cuda_grads_s1 = np.fromfile(tmp_dir / "cuda_grads_s1.bin", dtype=np.float32)
        cuda_after = np.fromfile(tmp_dir / "cuda_params_after.bin", dtype=np.float32)
        cpar = json.loads((tmp_dir / "cuda_parity.json").read_text())

        err_pf = float(np.abs(cpu_pf_s1 - cuda_pf_s1).max())
        err_pc = float(np.abs(cpu_pc_s1 - cuda_pc_s1).max())
        err_log = float(np.abs(cpu_logits_s1 - cuda_logits_s1).max())
        err_ce = float(max(abs(a - b) for a, b in zip(cpu_ce_steps, cpar["step_ce_bits"])))
        err_rl = float(max(abs(a - b) for a, b in zip(cpu_rl_steps, cpar["step_ratio_loss"])))
        err_grad_all = float(np.abs(cpu_grads_s1 - cuda_grads_s1).max())
        err_grad_base = float(np.abs(cpu_grads_s1[:m79.TOTAL_PARAMS_BASE] - cuda_grads_s1[:m79.TOTAL_PARAMS_BASE]).max())
        err_grad_bh = float(np.abs(cpu_grads_s1[m79.TOTAL_PARAMS_BASE:] - cuda_grads_s1[m79.TOTAL_PARAMS_BASE:]).max())
        err_after = float(np.abs(cpu_after - cuda_after).max())

        # Per-bhead-tensor grad diff breakdown
        off = m79.TOTAL_PARAMS_BASE
        bh_breakdown = {}
        for name, p in net.bhead.named_parameters():
            n = p.numel()
            bh_breakdown[name] = float(np.abs(cpu_grads_s1[off:off + n] - cuda_grads_s1[off:off + n]).max())
            off += n

        passed = bool(
            err_pf < 1e-5 and err_pc < 1e-5 and err_log < 1e-5 and err_ce < 1e-5 and err_rl < 1e-5
            and err_grad_all < 1e-4 and err_after < 1e-4
        )
        print(
            f"  [T={T}] p_fine={err_pf:.2e} p_coarse={err_pc:.2e} logit={err_log:.2e} ce={err_ce:.2e} rl={err_rl:.2e} | "
            f"grad_all={err_grad_all:.2e} (base={err_grad_base:.2e}, bh={err_grad_bh:.2e}) adamw3={err_after:.2e} PASS={passed}",
            flush=True,
        )
        if not passed:
            print("  bhead grad breakdown:", bh_breakdown, flush=True)
        assert passed, f"CPU/CUDA parity FAILED for T={T}"
        return {
            "B": B, "T": T, "steps": steps,
            "max_err_pfine": err_pf,
            "max_err_pcoarse": err_pc,
            "max_err_logits": err_log,
            "max_err_ce_bits": err_ce,
            "max_err_ratio_loss": err_rl,
            "max_err_grad_all": err_grad_all,
            "max_err_grad_base": err_grad_base,
            "max_err_grad_bhead": err_grad_bh,
            "bhead_grad_breakdown": bh_breakdown,
            "max_err_adamw3": err_after,
            "pass": passed,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_memory_separation_init():
    print("=== [STEP 0.3] Memory Separation Negative Control (Full Dev 320 Articles, Init Weights, GPU 0) ===", flush=True)
    dev_tok, dev_doc = m79.read(ROOT_068 / "ranked", "dev")
    n_dev = len(dev_tok)
    dev_offsets = np.fromfile(ROOT_068 / "ranked" / "dev.idx", dtype=np.uint32).astype(np.int64)
    net = m79.R7HNet(seed=67).float().eval()

    tmp_dir = Path(tempfile.mkdtemp(prefix="r7_memsep_"))
    try:
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        net.flat_params_np().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        p_l4 = tmp_dir / "l4.f64"
        p_h1 = tmp_dir / "h1.f32"
        p_sc = tmp_dir / "sc.f32"
        p_ent = tmp_dir / "ent.f64"
        p_rows = tmp_dir / "rows.i32"
        p_cls = tmp_dir / "cls.u8"
        run_gpu0([
            str(BIN_079), "--extract-r7", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_cls),
        ])
        l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_dev, 4)

        rng = np.random.default_rng(7903)
        rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
        p_dep = tmp_dir / "dep.u8"
        p_m = tmp_dir / "m.f64"
        p_j = tmp_dir / "j.f64"
        (rand_d0.astype(np.uint8) + 1).tofile(p_dep)
        run_gpu0([
            str(BIN_079), "--eval-mj-r7", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"), str(p_dep), str(p_m), str(p_j),
        ])
        M_r = np.fromfile(p_m, dtype=np.float64)
        J_r = np.fromfile(p_j, dtype=np.float64)
        I_r = l4[np.arange(n_dev), rand_d0]
        F2 = l4[:, 1]
        max_jf = float(np.abs(J_r - F2).max())
        max_mi = float(np.abs(M_r - I_r).max())

        d_a = np.ones(n_dev, dtype=np.int64)
        d_b = np.ones(n_dev, dtype=np.int64)
        flips = []
        for doc in range(len(dev_offsets) - 1):
            s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
            if s1 - s0 > 20:
                fp = s0 + min(10, (s1 - s0) // 4)
                d_a[fp] = 0
                d_b[fp] = 3
                flips.append((fp, s1))
        (d_a.astype(np.uint8) + 1).tofile(p_dep)
        run_gpu0([str(BIN_079), "--eval-mj-r7", str(w_bin), str(pe_bin), str(ROOT_068 / "ranked" / "dev"), str(p_dep), str(p_m), str(p_j)])
        M_a = np.fromfile(p_m, dtype=np.float64)
        (d_b.astype(np.uint8) + 1).tofile(p_dep)
        run_gpu0([str(BIN_079), "--eval-mj-r7", str(w_bin), str(pe_bin), str(ROOT_068 / "ranked" / "dev"), str(p_dep), str(p_m), str(p_j)])
        M_b = np.fromfile(p_m, dtype=np.float64)
        max_wt = max(abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum())) for fp, s1 in flips)

        passed = bool(max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0)
        print(f"  [MEMSEP-DEV320] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} PASS={passed}", flush=True)
        assert passed, "Memory separation FAILED"
        return {
            "max_abs_J_minus_F": max_jf,
            "max_abs_M_minus_I": max_mi,
            "max_abs_wt_downstream": max_wt,
            "pass": passed,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    torch.set_num_threads(8)
    r_caus = check_causality_and_uniform()
    r_p64 = check_cpu_cuda_parity(B=2, T=64, steps=3, lambda_ratio=0.05)
    r_p512 = check_cpu_cuda_parity(B=2, T=512, steps=3, lambda_ratio=0.05)
    r_ms = check_memory_separation_init()

    all_pass = bool(r_caus["pass"] and r_p64["pass"] and r_p512["pass"] and r_ms["pass"])
    rep = {
        "date": "2026-12-16",
        "experiment": "v3_p40_hnet_boundary_079",
        "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=0)",
        "causality_and_uniform": r_caus,
        "parity_T64": r_p64,
        "parity_T512": r_p512,
        "memory_separation_init_dev320": r_ms,
        "all_pass": all_pass,
    }
    out_p = WORKDIR / "step0_report_079.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\n[STEP 0 COMPLETE] all_pass={all_pass} -> {out_p}", flush=True)
    assert all_pass


if __name__ == "__main__":
    main()
