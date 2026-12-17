#!/usr/bin/env python3
"""Part 2 Parallel Training on 2x Tesla P40 (0.00 CCU, sealed_test untouched, seed=67, 8,192 updates):
  - GPU 0: T_std_eq (standard non-recursive causal Transformer, 4,506,912 params, 0.9975x B)
           8,192 updates from scratch (saving intermediate step 4,096 + final step 8,192).
  - GPU 1: R8-RandEMA-Full (R8 with identical bhead + learned EMA, discrete close signal replaced
           by causal empirical random boundary from train_main).
           COMPLETELY SEPARATE FROM SCRATCH (zero reuse of 082 warmup!):
           Stage 1 (4,096 updates) -> Stage 2 (+4,096 -> 8,192 total updates).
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


def flat_to_pt_r8(bin_path: Path, pt_path: Path, seed: int = 67):
    flat = np.fromfile(bin_path, dtype=np.float32)
    net = m8.R8UnifiedNet(seed=seed).float().eval()
    net.load_flat_params(flat)
    torch.save(net.state_dict(), pt_path)


def flat_to_pt_tstd(bin_path: Path, pt_path: Path, seed: int = 67):
    flat = np.fromfile(bin_path, dtype=np.float32)
    net = mt.TStdEqNet(seed=seed).float().eval()
    net.load_flat_params(flat)
    torch.save(net.state_dict(), pt_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=67)
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--warmup-steps", type=int, default=4096)
    args = ap.parse_args()

    stage2_steps = args.steps - args.warmup_steps
    assert stage2_steps > 0
    assert HAZARD_BIN.exists(), f"Missing {HAZARD_BIN}"

    _, train_offsets = m8.read(ROOT_068 / "ranked", "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[TRAIN-PART2] train_main R3 fixed-2 mean FLOPs/pos = {r3_ref:,.2f}", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="part2_train_083_"))
    try:
        # Prepare T_std_eq init (GPU 0)
        net_tstd0 = mt.TStdEqNet(seed=args.seed).float().eval()
        tstd_init = tmp_dir / "tstd_init.bin"
        tstd_pe = tmp_dir / "tstd_pe.bin"
        tstd_w4096 = tmp_dir / "tstd_w4096.bin"
        tstd_w8192 = tmp_dir / "tstd_w8192.bin"
        net_tstd0.flatten_params().tofile(tstd_init)
        net_tstd0.pe.detach().cpu().numpy().astype(np.float32).tofile(tstd_pe)
        log_tstd = WORKDIR / "train_log_tstd_eq.json"

        # Prepare R8-RandEMA-Full init from scratch (GPU 1)
        net_r80 = m8.R8UnifiedNet(seed=args.seed).float().eval()
        r8_init = tmp_dir / "r8_init.bin"
        r8_pe = tmp_dir / "r8_pe.bin"
        r8_w4096 = tmp_dir / "r8_randema_w4096.bin"
        r8_s2_init = tmp_dir / "r8_randema_s2_init.bin"
        r8_w8192 = tmp_dir / "r8_randema_w8192.bin"
        net_r80.flatten_params().tofile(r8_init)
        net_r80.base.pe.detach().cpu().numpy().astype(np.float32).tofile(r8_pe)
        log_re_s1 = WORKDIR / "train_log_r8_randema_warmup.json"
        log_re_s2 = WORKDIR / "train_log_r8_randema_full.json"

        env_gpu0 = os.environ.copy()
        env_gpu0["CUDA_VISIBLE_DEVICES"] = "0"

        env_gpu1 = os.environ.copy()
        env_gpu1["CUDA_VISIBLE_DEVICES"] = "1"
        env_gpu1["R8_HAZARD_BIN"] = str(HAZARD_BIN)
        env_gpu1["R8_RAND_SEED"] = str(args.seed)

        cmd_tstd = [
            str(BIN_TSTD), "--train",
            str(tstd_init), str(tstd_pe), str(ROOT_068 / "ranked" / "train_main"),
            str(args.steps), str(args.seed),
            str(tstd_w8192), str(log_tstd),
            str(args.warmup_steps), str(tstd_w4096),
        ]
        cmd_re_s1 = [
            str(BIN_R8), "--train", "r8_randema_warmup",
            str(r8_init), str(r8_pe), str(ROOT_068 / "ranked" / "train_main"),
            str(args.warmup_steps), str(args.seed), f"{r3_ref:.10f}",
            str(r8_w4096), str(log_re_s1), f"{m8.LAMBDA_RATIO:.6f}",
        ]

        print("\n========== [PART 2 PARALLEL] GPU 0: T_std_eq (8192) & GPU 1: R8-RandEMA-Full (Stage1 4096 -> Stage2 4096) ==========", flush=True)
        t0 = time.time()
        p_tstd = subprocess.Popen(cmd_tstd, env=env_gpu0)
        p_re_s1 = subprocess.Popen(cmd_re_s1, env=env_gpu1)

        rc_s1 = p_re_s1.wait()
        if rc_s1 != 0:
            p_tstd.terminate()
            raise RuntimeError(f"R8-RandEMA Stage 1 failed: rc={rc_s1}")

        # Save Stage 1 checkpoint and launch Stage 2 on GPU 1 immediately (while GPU 0 may still be running)
        pt_re_4096 = WORKDIR / f"model_r8_randema_s{args.warmup_steps}_seed{args.seed}.pt"
        flat_to_pt_r8(r8_w4096, pt_re_4096, seed=args.seed)
        print(f"[SAVED] {pt_re_4096} ({pt_re_4096.stat().st_size:,} bytes) at t={time.time()-t0:.1f}s", flush=True)

        net_re_s1 = m8.R8UnifiedNet(seed=args.seed).float().eval()
        net_re_s1.load_state_dict(torch.load(pt_re_4096, weights_only=True, map_location="cpu"), strict=True)
        net_re_s1.reinit_stopper(seed=args.seed)
        net_re_s1.flatten_params().tofile(r8_s2_init)

        cmd_re_s2 = [
            str(BIN_R8), "--train", "r8_randema_full",
            str(r8_s2_init), str(r8_pe), str(ROOT_068 / "ranked" / "train_main"),
            str(stage2_steps), str(args.seed), f"{r3_ref:.10f}",
            str(r8_w8192), str(log_re_s2), f"{m8.LAMBDA_RATIO:.6f}",
        ]
        p_re_s2 = subprocess.Popen(cmd_re_s2, env=env_gpu1)

        rc_tstd = p_tstd.wait()
        rc_s2 = p_re_s2.wait()
        if rc_tstd != 0 or rc_s2 != 0:
            raise RuntimeError(f"Parallel training failed: rc_tstd={rc_tstd}, rc_re_s2={rc_s2}")

        pt_tstd_4096 = WORKDIR / f"model_tstd_eq_s{args.warmup_steps}_seed{args.seed}.pt"
        pt_tstd_8192 = WORKDIR / f"model_tstd_eq_s{args.steps}_seed{args.seed}.pt"
        pt_re_8192 = WORKDIR / f"model_r8_randema_full_s{args.steps}_seed{args.seed}.pt"
        flat_to_pt_tstd(tstd_w4096, pt_tstd_4096, seed=args.seed)
        flat_to_pt_tstd(tstd_w8192, pt_tstd_8192, seed=args.seed)
        flat_to_pt_r8(r8_w8192, pt_re_8192, seed=args.seed)

        print(f"[SAVED] {pt_tstd_4096} ({pt_tstd_4096.stat().st_size:,} bytes)", flush=True)
        print(f"[SAVED] {pt_tstd_8192} ({pt_tstd_8192.stat().st_size:,} bytes)", flush=True)
        print(f"[SAVED] {pt_re_8192} ({pt_re_8192.stat().st_size:,} bytes)", flush=True)
        print(f"[TRAIN-PART2] Total parallel wall time: {time.time() - t0:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
