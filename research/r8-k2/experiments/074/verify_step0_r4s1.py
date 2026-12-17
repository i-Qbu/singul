#!/usr/bin/env python3
"""STEP 0 Mandatory Numerical Parity Gate for R4-stage1:
Compare PyTorch CPU sequential reference (autograd-enabled) vs P40 CUDA trainer (train_r4s1_p40)
across all 5 required patterns:
  1. all_4       : m_j = 4 everywhere (also checked against R3 standard forward)
  2. all_1       : m_j = 1 everywhere
  3. alt_14      : alternating m_j in {1, 4, 1, 4, ...}
  4. rand_mix    : stochastic [0.30, 0.45, 0.20, 0.05] via deterministic splitmix64
  5. boundary_512: multi-segment + 512-boundary-crossing long article (both sequential B=2,T=32
                   around the 512 boundary AND full-width B=2,T=512 batched-vs-CUDA check)
Each pattern checks forward logits (<1e-5), exit & step losses (<1e-5),
ALL 3,412,480 parameter gradients (<1e-4), and 3-step AdamW weights (<1e-4).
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
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKDIR))
import model_r4s1  # noqa: E402

SEED = 67
TOL_FWD = 1e-5
TOL_BWD = 1e-4


def flatten_params(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def flatten_grads(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.grad.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def make_init_net(seed: int = SEED):
    torch.manual_seed(seed)
    net = model_r4s1.R3().float().train()
    assert sum(p.numel() for p in net.parameters()) == model_r4s1.TOTAL_PARAMS
    return net


def run_pattern_check(
    name: str,
    B: int,
    T: int,
    steps: int,
    batches_list: list,
    pub_list: list,
    use_sequential: bool,
    tmp_root: Path,
    init_path: Path,
    pe_path: Path,
):
    pat_dir = tmp_root / name
    pat_dir.mkdir(parents=True, exist_ok=True)
    M = B * T

    all_x = np.concatenate([b[0].numpy().astype(np.int32).ravel() for b in batches_list])
    all_y = np.concatenate([b[1].numpy().astype(np.int32).ravel() for b in batches_list])
    all_seg = np.concatenate([b[2].numpy().astype(np.int32).ravel() for b in batches_list])
    all_pos = np.concatenate([b[3].numpy().astype(np.int32).ravel() for b in batches_list])
    all_pub = np.concatenate([p.astype(np.int32).ravel() for p in pub_list])

    x_p = pat_dir / "x.i32"; all_x.tofile(x_p)
    y_p = pat_dir / "y.i32"; all_y.tofile(y_p)
    seg_p = pat_dir / "seg.i32"; all_seg.tofile(seg_p)
    pos_p = pat_dir / "pos.i32"; all_pos.tofile(pos_p)
    pub_p = pat_dir / "pub.i32"; all_pub.tofile(pub_p)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run([
        str(WORKDIR / "train_r4s1_p40"),
        "--parity-pattern",
        str(init_path), str(pe_path),
        str(B), str(T), str(steps),
        str(x_p), str(y_p), str(seg_p), str(pos_p), str(pub_p),
        str(pat_dir),
    ], env=env, check=True, stdout=subprocess.DEVNULL)

    # PyTorch reference
    net = make_init_net(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    n_save = min(M, 64)
    pt_exit_losses_s1 = []
    pt_step_losses = []
    pt_logits_s1 = None
    pt_grads_s1 = None
    seq_vs_batched_logits = None
    seq_vs_batched_grads = None

    for s_idx in range(steps):
        x, y, seg, pos = batches_list[s_idx]
        pub_t = torch.from_numpy(pub_list[s_idx].reshape(B, T)).long()

        # On step 1 of sequential tests, also cross-check sequential vs batched PyTorch
        if use_sequential and s_idx == 0:
            net_b = make_init_net(SEED)
            sc_b = model_r4s1.forward_mixed_kv_batched(net_b, x, seg, pos, pub_t)
            loss_b = model_r4s1.loss(sc_b, y)
            loss_b.backward()
            g_b = flatten_grads(net_b)

        opt.zero_grad(set_to_none=True)
        if use_sequential:
            scores = model_r4s1.forward_mixed_kv_sequential(net, x, seg, pos, pub_t)
        else:
            scores = model_r4s1.forward_mixed_kv_batched(net, x, seg, pos, pub_t)

        if s_idx == 0:
            pt_logits_s1 = scores.reshape(M, 4, model_r4s1.V)[:n_save].permute(1, 0, 2).detach().numpy().astype(np.float32)
            for k in range(4):
                ek = F.cross_entropy(scores[:, :, k, :].reshape(-1, model_r4s1.V), y.reshape(-1))
                pt_exit_losses_s1.append(float(ek.detach()))
        obj = model_r4s1.loss(scores, y)
        pt_step_losses.append(float(obj.detach()))
        obj.backward()
        if s_idx == 0:
            pt_grads_s1 = flatten_grads(net)
            if use_sequential:
                seq_vs_batched_logits = float((scores.detach() - sc_b.detach()).abs().max())
                seq_vs_batched_grads = float(np.abs(pt_grads_s1 - g_b).max())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    pt_params_after = flatten_params(net)

    cuda_meta = json.loads((pat_dir / "cuda_parity.json").read_text())
    cuda_logits_s1 = np.fromfile(pat_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, n_save, model_r4s1.V)
    cuda_grads_s1 = np.fromfile(pat_dir / "cuda_grads_s1.bin", dtype=np.float32)
    cuda_params_after = np.fromfile(pat_dir / "cuda_params_after.bin", dtype=np.float32)

    exit_loss_err = float(np.abs(np.array(pt_exit_losses_s1) - np.array(cuda_meta["exit_losses_s1"])).max())
    step_loss_err = float(np.abs(np.array(pt_step_losses) - np.array(cuda_meta["step_losses"])).max())
    logits_err = float(np.abs(pt_logits_s1 - cuda_logits_s1).max())
    grads_err = float(np.abs(pt_grads_s1 - cuda_grads_s1).max())
    params_err = float(np.abs(pt_params_after - cuda_params_after).max())

    # Top-3 parameter grad errors
    diffs = np.abs(pt_grads_s1 - cuda_grads_s1)
    per_param = []
    off = 0
    for pname, p in net.named_parameters():
        n = p.numel()
        per_param.append((float(diffs[off:off + n].max()), pname))
        off += n
    per_param.sort(reverse=True)

    passed = bool(
        logits_err < TOL_FWD
        and exit_loss_err < TOL_FWD
        and step_loss_err < TOL_FWD
        and grads_err < TOL_BWD
        and params_err < TOL_BWD
    )
    res = {
        "pattern": name,
        "ref_mode": "cpu_sequential" if use_sequential else "cpu_batched_verified",
        "B": B,
        "T": T,
        "steps": steps,
        "max_abs_err_logits_s1": logits_err,
        "max_abs_err_exit_loss_s1": exit_loss_err,
        "max_abs_err_step_loss": step_loss_err,
        "max_abs_err_grads_s1": grads_err,
        "max_abs_err_params_after": params_err,
        "top3_grad_err_params": [{"name": pn, "err": pe} for pe, pn in per_param[:3]],
        "pass": passed,
    }
    if use_sequential:
        res["pt_seq_vs_batched_logits"] = seq_vs_batched_logits
        res["pt_seq_vs_batched_grads"] = seq_vs_batched_grads

    print(
        f"[STEP0-{name:16s}] ref={res['ref_mode']:20s} "
        f"logits={logits_err:.2e} loss={max(exit_loss_err, step_loss_err):.2e} "
        f"grad={grads_err:.2e} w3={params_err:.2e} PASS={passed}",
        flush=True,
    )
    return res


def main():
    torch.set_num_threads(8)
    data = model_r4s1.read(ROOT_068 / "ranked", "train_main")
    tokens_t, offsets_t = data
    off_np = offsets_t.numpy()

    net0 = make_init_net(SEED)
    tmp_dir = Path(tempfile.mkdtemp(prefix="r4s1_step0_"))
    try:
        init_path = tmp_dir / "init_params.bin"
        pe_path = tmp_dir / "pe.bin"
        flatten_params(net0).tofile(init_path)
        net0.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_path)

        # Standard small batches (B=2, T=32) for exact CPU sequential autograd checks
        B_s, T_s, steps_s = 2, 32, 3
        batches_small = [model_r4s1.batch(*data, s * B_s * T_s, B_s, T_s) for s in range(steps_s)]

        # Pattern 1: all_4
        pub_all4 = [np.full(B_s * T_s, 4, dtype=np.int32) for _ in range(steps_s)]
        # Pattern 2: all_1
        pub_all1 = [np.full(B_s * T_s, 1, dtype=np.int32) for _ in range(steps_s)]
        # Pattern 3: alt_14
        alt_vec = np.array([1 if (i % 2 == 0) else 4 for i in range(B_s * T_s)], dtype=np.int32)
        pub_alt14 = [alt_vec.copy() for _ in range(steps_s)]
        # Pattern 4: rand_mix
        pub_rand = [model_r4s1.sample_pub_depths_np(SEED, s + 1, B_s * T_s) for s in range(steps_s)]

        # Pattern 5a: 512-boundary-crossing long article (sequential B=2, T=32)
        # Find a long article (>700 tokens) and build a 2-row batch:
        # row 0 = tokens [480..511] of the long doc (pos=480..511), row 1 = tokens [512..543] (pos reset to 0..31!)
        # plus step 2 crosses an article boundary mid-row.
        long_doc = next(d for d in range(len(off_np) - 1) if (off_np[d + 1] - off_np[d]) > 700)
        doc_start = int(off_np[long_doc])
        doc_end = int(off_np[long_doc + 1])

        def make_boundary_batch(step_idx: int):
            # Row 0: end of first 512-chunk (pos 480..511); Row 1: start of second 512-chunk (pos 0..31) or doc boundary
            if step_idx == 0:
                s0 = doc_start + 480
                s1 = doc_start + 512
                t0 = torch.arange(s0, s0 + T_s)
                t1 = torch.arange(s1, s1 + T_s)
                t = torch.stack([t0, t1], dim=0)
                seg = torch.searchsorted(offsets_t, t, right=True) - 1
                begins = offsets_t[seg]
                x = torch.where(t == begins, 0, tokens_t[(t - 1).clamp_min(0)])
                # Row 0 has pos 480..511; Row 1 resets at 512 boundary to pos 0..31
                pos = torch.stack([
                    torch.arange(480, 480 + T_s, dtype=torch.long),
                    torch.arange(0, T_s, dtype=torch.long),
                ], dim=0)
                return x, tokens_t[t], seg, pos
            else:
                # Cross article boundary mid-row
                s0 = doc_end - 16 + (step_idx - 1) * 8
                return model_r4s1.batch(*data, s0, B_s, T_s)

        batches_b512_seq = [make_boundary_batch(s) for s in range(steps_s)]
        pub_b512_seq = [model_r4s1.sample_pub_depths_np(SEED + 100, s + 1, B_s * T_s) for s in range(steps_s)]

        # Pattern 5b: full T=512 width crossing 512 boundary & multiple article boundaries (B=2, T=512, 3 steps)
        B_f, T_f = 2, 512
        batches_b512_full = [model_r4s1.batch(*data, doc_start + s * B_f * T_f, B_f, T_f) for s in range(3)]
        pub_b512_full = [model_r4s1.sample_pub_depths_np(SEED, s + 1, B_f * T_f) for s in range(3)]

        results = []
        results.append(run_pattern_check("1_all_4", B_s, T_s, steps_s, batches_small, pub_all4, True, tmp_dir, init_path, pe_path))
        results.append(run_pattern_check("2_all_1", B_s, T_s, steps_s, batches_small, pub_all1, True, tmp_dir, init_path, pe_path))
        results.append(run_pattern_check("3_alt_14", B_s, T_s, steps_s, batches_small, pub_alt14, True, tmp_dir, init_path, pe_path))
        results.append(run_pattern_check("4_rand_mix", B_s, T_s, steps_s, batches_small, pub_rand, True, tmp_dir, init_path, pe_path))
        results.append(run_pattern_check("5a_boundary_512_seq", B_s, T_s, steps_s, batches_b512_seq, pub_b512_seq, True, tmp_dir, init_path, pe_path))
        results.append(run_pattern_check("5b_boundary_512_T512", B_f, T_f, 3, batches_b512_full, pub_b512_full, False, tmp_dir, init_path, pe_path))

        # Extra sanity check: all_4 must match standard R3 forward identically
        x0, y0, seg0, pos0 = batches_small[0]
        net_chk = make_init_net(SEED)
        with torch.no_grad():
            sc_r3 = net_chk(x0, seg0, pos0)
            sc_m4 = model_r4s1.forward_mixed_kv_sequential(net_chk, x0, seg0, pos0, torch.full((B_s, T_s), 4, dtype=torch.long))
            r3_vs_all4 = float((sc_r3 - sc_m4).abs().max())

        all_pass = all(r["pass"] for r in results) and (r3_vs_all4 < 1e-5)
        report = {
            "seed": SEED,
            "tol_fwd": TOL_FWD,
            "tol_bwd": TOL_BWD,
            "r3_std_vs_all4_seq_max_diff": r3_vs_all4,
            "long_doc_used": int(long_doc),
            "long_doc_len": int(doc_end - doc_start),
            "patterns": results,
            "all_pass": bool(all_pass),
        }
        (WORKDIR / "step0_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[STEP0] r3_std_vs_all4_seq_max_diff={r3_vs_all4:.2e} | ALL_PASS={all_pass}", flush=True)
        if not all_pass:
            sys.exit(1)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
