#!/usr/bin/env python3
"""STEP 0 Verification Gate for Consultation 076 (R5-HierRand + hier-entropy extractor):
1. Causality test: mutating future random boundaries (t >= cut_t) causes ZERO (0.0) change
   in past logits (t < cut_t) across mid-chunk, consecutive closures, 511/512/513 chunk reset,
   and article boundary crossing.
2. Boundary stats comparison on train_main & dev: R5-HierParent vs R5-HierRand
   (avg P, S, W, ge2_para, ge2_sent, loop-1 row reduction).
3. Exact CPU sequential autograd reference vs P40 CUDA trainer for R5-HierRand:
   B=2, T=64, 3 AdamW steps -> logits < 1e-5, loss < 1e-5, ALL 3,412,480 grads < 1e-4, 3-step weights < 1e-4.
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
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(WORKDIR))
import model_r5_076 as m76  # noqa: E402
import build_rand_dist as brd  # noqa: E402

SEED = 67
TOL_FWD = 1e-5
TOL_BWD = 1e-4


def flatten_params(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def flatten_grads(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.grad.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def make_init_net(seed: int = SEED):
    torch.manual_seed(seed)
    net = m76.R3().float().train()
    assert sum(p.numel() for p in net.parameters()) == m76.TOTAL_PARAMS
    return net


@torch.no_grad()
def test_rand_causality(net: m76.R3, rt: dict, dev_tokens: torch.Tensor, dev_offsets: torch.Tensor) -> dict:
    cases = []

    def check_case(name: str, x: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, c1: np.ndarray, c2: np.ndarray, cut_t: int):
        l1 = m76.forward_r5_rand_sequential(net, x, seg, pos, rt, close_override=c1)
        l2 = m76.forward_r5_rand_sequential(net, x, seg, pos, rt, close_override=c2)
        diff = float((l1[:, :cut_t] - l2[:, :cut_t]).abs().max().item())
        passed = (diff == 0.0)
        cases.append({"case": name, "cut_t": cut_t, "max_abs_diff_past": diff, "pass": passed})
        print(f"  [RAND-CAUSALITY] {name:26s} cut_t={cut_t:3d} past_max_diff={diff:.3e} PASS={passed}", flush=True)

    s0 = int(dev_offsets[0])
    x_base = torch.cat([torch.zeros(1, dtype=torch.long), dev_tokens[s0:s0 + 31]]).unsqueeze(0)
    seg_base = torch.zeros((1, 32), dtype=torch.long)
    pos_base = torch.arange(32, dtype=torch.long).unsqueeze(0)
    c_base = rt["data"][0:1, :32].copy()

    # (a) Mid-chunk mutation at t >= 16
    c_a = c_base.copy()
    c_a[0, 16:] = (c_a[0, 16:] + 1) % 3
    check_case("a_mid_chunk_rand_mutate", x_base, seg_base, pos_base, c_base, c_a, 16)

    # (b) Consecutive paragraph closures at t=14..18
    c_b = c_base.copy()
    c_b[0, 14:19] = 2
    check_case("b_consec_para_close", x_base, seg_base, pos_base, c_base, c_b, 14)

    # (c) 511/512/513 chunk boundary reset
    long_doc = next(d for d in range(len(dev_offsets) - 1) if (dev_offsets[d + 1] - dev_offsets[d]) > 600)
    ds = int(dev_offsets[long_doc])
    x_d = torch.cat([dev_tokens[ds + 503:ds + 511], dev_tokens[ds + 511:ds + 519]]).unsqueeze(0)
    seg_d = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
    pos_d = torch.tensor([list(range(504, 512)) + list(range(0, 8))], dtype=torch.long)
    c_d1 = np.zeros((1, 16), dtype=np.uint8)
    c_d1[0, 3] = 1
    c_d2 = c_d1.copy()
    c_d2[0, 8:] = 2
    check_case("c_boundary_511_512_513", x_d, seg_d, pos_d, c_d1, c_d2, 8)

    # (d) Article crossing mid-row
    d_end = int(dev_offsets[1])
    x_e = torch.cat([dev_tokens[d_end - 10:d_end], torch.zeros(1, dtype=torch.long), dev_tokens[d_end:d_end + 9]]).unsqueeze(0)
    seg_e = torch.tensor([[0] * 10 + [1] * 10], dtype=torch.long)
    pos_e = torch.tensor([list(range(10)) + list(range(10))], dtype=torch.long)
    c_e1 = np.zeros((1, 20), dtype=np.uint8)
    c_e1[0, 4] = 2
    c_e2 = c_e1.copy()
    c_e2[0, 10:] = 1
    check_case("d_article_crossing", x_e, seg_e, pos_e, c_e1, c_e2, 10)

    return {"cases": cases, "all_pass": all(c["pass"] for c in cases)}


def test_cpu_cuda_parity_hierrand(rt: dict, rt_bin: Path, train_tokens: torch.Tensor, train_offsets: torch.Tensor) -> dict:
    B, T, STEPS = 2, 64, 3
    xs, ys, segs, poss = [], [], [], []
    for s in range(STEPS):
        x, y, seg, pos = m76.batch(train_tokens, train_offsets, s * B * T, b=B, l=T)
        xs.append(x)
        ys.append(y)
        segs.append(seg)
        poss.append(pos)

    tmp_dir = Path(tempfile.mkdtemp(prefix="r5_076_parity_"))
    try:
        net_init = make_init_net(SEED)
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        flatten_params(net_init).tofile(init_bin)
        net_init.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        torch.cat(xs, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "x.i32")
        torch.cat(ys, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "y.i32")
        torch.cat(segs, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "seg.i32")
        torch.cat(poss, dim=0).numpy().astype(np.int32).tofile(tmp_dir / "pos.i32")

        # CPU reference (autograd)
        net = make_init_net(SEED)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        cpu_logits_s1 = None
        cpu_grads_s1 = None
        cpu_exit_s1 = None
        cpu_step_losses = []
        for s in range(STEPS):
            opt.zero_grad()
            logits = m76.forward_r5_rand_sequential(net, xs[s], segs[s], poss[s], rt)  # (B, T, 4, V)
            if s == 0:
                cpu_logits_s1 = logits.detach().cpu().numpy().reshape(-1, 4, m76.V)[:64]
                cpu_logits_s1 = np.transpose(cpu_logits_s1, (1, 0, 2))  # (4, 64, V)
            exit_losses = []
            obj = 0.0
            for k in range(4):
                lk = F.cross_entropy(logits[:, :, k, :].reshape(-1, m76.V), ys[s].reshape(-1))
                exit_losses.append(float(lk.item()))
                obj = obj + m76.EXIT_WEIGHTS[k] * lk
            if s == 0:
                cpu_exit_s1 = exit_losses
            cpu_step_losses.append(float(obj.item()))
            obj.backward()
            if s == 0:
                cpu_grads_s1 = flatten_grads(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        cpu_params_after = flatten_params(net)

        # CUDA parity run
        out_dir = tmp_dir / "cuda_out"
        out_dir.mkdir()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        subprocess.run([
            str(WORKDIR / "train_r5_076"),
            "--parity-pattern", "hierrand",
            str(rt_bin), str(init_bin), str(pe_bin),
            str(B), str(T), str(STEPS),
            str(tmp_dir / "x.i32"), str(tmp_dir / "y.i32"),
            str(tmp_dir / "seg.i32"), str(tmp_dir / "pos.i32"),
            str(out_dir),
        ], env=env, check=True)

        cuda_logits_s1 = np.fromfile(out_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, 64, m76.V)
        cuda_grads_s1 = np.fromfile(out_dir / "cuda_grads_s1.bin", dtype=np.float32)
        cuda_params_after = np.fromfile(out_dir / "cuda_params_after.bin", dtype=np.float32)
        cuda_meta = json.loads((out_dir / "cuda_parity.json").read_text())

        max_logit_diff = float(np.abs(cpu_logits_s1 - cuda_logits_s1).max())
        max_loss_diff = float(max(
            max(abs(a - b) for a, b in zip(cpu_exit_s1, cuda_meta["exit_losses_s1"])),
            max(abs(a - b) for a, b in zip(cpu_step_losses, cuda_meta["step_losses"])),
        ))
        max_grad_diff = float(np.abs(cpu_grads_s1 - cuda_grads_s1).max())
        max_param_diff = float(np.abs(cpu_params_after - cuda_params_after).max())

        passed = bool(
            max_logit_diff < TOL_FWD
            and max_loss_diff < TOL_FWD
            and max_grad_diff < TOL_BWD
            and max_param_diff < TOL_BWD
        )
        print(
            f"  [PARITY-hierrand] logit={max_logit_diff:.2e} loss={max_loss_diff:.2e} "
            f"grad={max_grad_diff:.2e} adamw3={max_param_diff:.2e} PASS={passed}",
            flush=True,
        )
        return {
            "max_logit_diff": max_logit_diff,
            "max_loss_diff": max_loss_diff,
            "max_grad_diff": max_grad_diff,
            "max_param_diff_3step": max_param_diff,
            "pass": passed,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    rt_bin = WORKDIR / "rand_templates_train_main.bin"
    if not rt_bin.exists():
        brd.main()
    rt = m76.load_rand_templates(rt_bin)

    dev_tokens, dev_offsets = m76.read(ROOT_068 / "ranked", "dev")
    tr_tokens, tr_offsets = m76.read(ROOT_068 / "ranked", "train_main")
    net = make_init_net(SEED)

    print("=== [STEP 0.1] R5-HierRand Causality Test (Future Boundary Mutation => 0.000 Past Diff) ===", flush=True)
    caus = test_rand_causality(net, rt, dev_tokens, dev_offsets)

    print("=== [STEP 0.2] Boundary Stats: R5-HierRand vs R5-HierParent (train_main & dev) ===", flush=True)
    step0_075 = json.loads((DIR_075 / "step0_parity_report.json").read_text())
    rand_stats = {
        "dev": brd.eval_template_stats("dev", rt["data"], rt["seed"]),
        "train_main": brd.eval_template_stats("train_main", rt["data"], rt["seed"]),
    }
    for sp in ("train_main", "dev"):
        p_st = step0_075["boundary_stats"][sp]
        r_st = rand_stats[sp]
        print(
            f"  [{sp:10s}] HierParent: ge2P={p_st['ge2_para_rate']*100:.2f}% ge2S={p_st['ge2_sent_rate']*100:.2f}% "
            f"(P,S,W)=({p_st['avg_para_rows']:.2f},{p_st['avg_sent_rows']:.2f},{p_st['avg_word_rows']:.2f}) "
            f"| HierRand: ge2P={r_st['ge2_para_rate']*100:.2f}% ge2S={r_st['ge2_sent_rate']*100:.2f}% "
            f"(P,S,W)=({r_st['avg_para_rows']:.2f},{r_st['avg_sent_rows']:.2f},{r_st['avg_word_rows']:.2f})",
            flush=True,
        )

    print("=== [STEP 0.3] CPU Sequential Autograd vs P40 CUDA Parity (R5-HierRand, B=2, T=64, 3 AdamW steps) ===", flush=True)
    parity = test_cpu_cuda_parity_hierrand(rt, rt_bin, tr_tokens, tr_offsets)

    all_pass = bool(caus["all_pass"] and parity["pass"])
    report = {
        "date": "2026-12-16",
        "experiment": "v3_p40_r5_ctrl_076",
        "causality_hierrand": caus,
        "boundary_stats_hierparent": step0_075["boundary_stats"],
        "boundary_stats_hierrand": rand_stats,
        "parity_hierrand": parity,
        "all_pass": all_pass,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = WORKDIR / "step0_report_076.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[STEP 0 DONE] all_pass={all_pass} elapsed={report['elapsed_s']}s -> {out_p}", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
