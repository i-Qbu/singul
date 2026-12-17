#!/usr/bin/env python3
"""Train 082 (R8 Unified) using both Tesla P40 GPUs (0.00 CCU, sealed_test untouched):
  Stage 1 (GPU 0): R8-Warmup (4,096 updates, seed=67, L_base + Ratio Loss) -> model_r8_s4096_seed67.pt
  Stage 2 (GPU 0 & GPU 1 in parallel, +4,096 -> 8,192 total updates):
    - GPU 1: R8-Base (L_base + Ratio Loss, identical arch & update count control) -> model_r8_base_s8192_seed67.pt
    - GPU 0: R8-Full (L_coop at eq_r3_f2 + Ratio Loss, zero-tax 1-stage stopper)  -> model_r8_full_s8192_seed67.pt
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch

WORKDIR = Path(__file__).resolve().parent
ROOT_068 = Path(__file__).resolve().parent.parent / "068"
BIN_R8 = WORKDIR / "train_r8_082"

sys.path.insert(0, str(WORKDIR))
import model_r8_082 as m8  # noqa: E402


def flat_to_pt(bin_path: Path, pt_path: Path):
    flat = np.fromfile(bin_path, dtype=np.float32)
    net = m8.R8UnifiedNet(seed=67).float().eval()
    net.load_flat_params(flat)
    torch.save(net.state_dict(), pt_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=67)
    ap.add_argument("--warmup-steps", type=int, default=4096)
    ap.add_argument("--stage2-steps", type=int, default=4096)
    ap.add_argument("--lambda-ratio", type=float, default=m8.LAMBDA_RATIO)
    ap.add_argument("--skip-warmup", action="store_true")
    args = ap.parse_args()

    _, train_offsets = m8.read(ROOT_068 / "ranked", "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[TRAIN-082] train_main R3 fixed-2 mean FLOPs/pos = {r3_ref:,.2f}", flush=True)

    pt_warmup = WORKDIR / f"model_r8_s{args.warmup_steps}_seed{args.seed}.pt"
    log_warmup = WORKDIR / "train_log_r8_warmup.json"
    total_steps = args.warmup_steps + args.stage2_steps
    pt_base = WORKDIR / f"model_r8_base_s{total_steps}_seed{args.seed}.pt"
    log_base = WORKDIR / "train_log_r8_base.json"
    pt_full = WORKDIR / f"model_r8_full_s{total_steps}_seed{args.seed}.pt"
    log_full = WORKDIR / "train_log_r8_full.json"

    tmp_dir = Path(tempfile.mkdtemp(prefix="r8_train_"))
    try:
        pe_bin = tmp_dir / "pe.bin"
        net0 = m8.R8UnifiedNet(seed=args.seed).float().eval()
        net0.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        # Stage 1: Common Warmup on GPU 0
        if not args.skip_warmup:
            init_bin = tmp_dir / "init_warmup.bin"
            out_w_warmup = tmp_dir / "w_warmup.bin"
            net0.flatten_params().tofile(init_bin)
            env0 = os.environ.copy()
            env0["CUDA_VISIBLE_DEVICES"] = "0"
            print(f"\n========== [Stage 1 / GPU 0] R8-Warmup ({args.warmup_steps} steps, seed={args.seed}) ==========", flush=True)
            t0 = time.time()
            subprocess.run([
                str(BIN_R8), "--train", "r8_warmup",
                str(init_bin), str(pe_bin), str(ROOT_068 / "ranked" / "train_main"),
                str(args.warmup_steps), str(args.seed), f"{r3_ref:.10f}",
                str(out_w_warmup), str(log_warmup), f"{args.lambda_ratio:.6f}",
            ], env=env0, check=True)
            flat_to_pt(out_w_warmup, pt_warmup)
            out_w_warmup.unlink(missing_ok=True)
            print(f"[SAVED] {pt_warmup} ({pt_warmup.stat().st_size:,} bytes) in {time.time() - t0:.1f}s", flush=True)
        else:
            assert pt_warmup.exists(), f"Missing warmup checkpoint: {pt_warmup}"
            print(f"[TRAIN-082] Reusing existing warmup checkpoint: {pt_warmup}", flush=True)

        # Stage 2: Parallel branch on GPU 1 (R8-Base) and GPU 0 (R8-Full)
        net_s1 = m8.R8UnifiedNet(seed=args.seed).float().eval()
        net_s1.load_state_dict(torch.load(pt_warmup, weights_only=True, map_location="cpu"), strict=True)
        net_s1.reinit_stopper(seed=args.seed)  # Fresh deterministic stopper init at step 4096
        s1_bin = tmp_dir / "init_stage2.bin"
        net_s1.flatten_params().tofile(s1_bin)

        out_w_base = tmp_dir / "w_r8_base.bin"
        out_w_full = tmp_dir / "w_r8_full.bin"

        env_gpu0 = os.environ.copy()
        env_gpu0["CUDA_VISIBLE_DEVICES"] = "0"
        env_gpu1 = os.environ.copy()
        env_gpu1["CUDA_VISIBLE_DEVICES"] = "1"

        cmd_base = [
            str(BIN_R8), "--train", "r8_base",
            str(s1_bin), str(pe_bin), str(ROOT_068 / "ranked" / "train_main"),
            str(args.stage2_steps), str(args.seed), f"{r3_ref:.10f}",
            str(out_w_base), str(log_base), f"{args.lambda_ratio:.6f}",
        ]
        cmd_full = [
            str(BIN_R8), "--train", "r8_full",
            str(s1_bin), str(pe_bin), str(ROOT_068 / "ranked" / "train_main"),
            str(args.stage2_steps), str(args.seed), f"{r3_ref:.10f}",
            str(out_w_full), str(log_full), f"{args.lambda_ratio:.6f}",
        ]

        print(f"\n========== [Stage 2 / PARALLEL] GPU 1: R8-Base & GPU 0: R8-Full (+{args.stage2_steps} -> {total_steps} steps) ==========", flush=True)
        t1 = time.time()
        p_base = subprocess.Popen(cmd_base, env=env_gpu1)
        p_full = subprocess.Popen(cmd_full, env=env_gpu0)
        rc_base = p_base.wait()
        rc_full = p_full.wait()
        if rc_base != 0 or rc_full != 0:
            raise RuntimeError(f"Parallel Stage 2 failed: rc_base={rc_base}, rc_full={rc_full}")

        flat_to_pt(out_w_base, pt_base)
        flat_to_pt(out_w_full, pt_full)
        out_w_base.unlink(missing_ok=True)
        out_w_full.unlink(missing_ok=True)
        print(f"[SAVED] {pt_base} ({pt_base.stat().st_size:,} bytes)", flush=True)
        print(f"[SAVED] {pt_full} ({pt_full.stat().st_size:,} bytes)", flush=True)
        print(f"[TRAIN-082] Stage 2 parallel wall time: {time.time() - t1:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
