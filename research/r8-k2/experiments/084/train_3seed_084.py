#!/usr/bin/env python3
"""084 Parallel 3-Seed Training on 2x Tesla P40 (0.00 CCU, sealed_test untouched).
Trains 3 independent seeds (67, 68, 69) from scratch for:
  1. R8-K2-Full (K=2, asym FFN 512/2048, R7-HNet boundary + EMA, Stage 1 4096 -> Stage 2 4096 @ 0.85B)
  2. R8-K2-RandEMA (K=2, independent from scratch, empirical train_main random boundary + EMA)
  3. T_std_eq (D=144, H=3, L=16, FFN=560, 4,506,912 params, 8,192 updates)
     + seed 67 T_std_eq_match_train_flops (extended to exact train-FLOPs-matched step 9,734).

GPU assignment alternates across seeds & models for balanced ~26-29 min wall time:
  GPU 0 stream: s67 R8-K2-Full -> s68 T_std_eq -> s69 R8-K2-Full -> s67 R8-K2-RandEMA -> s69 R8-K2-RandEMA
  GPU 1 stream: s67 T_std_eq (8192+9734) -> s68 R8-K2-Full -> s68 R8-K2-RandEMA -> s69 T_std_eq
"""
import argparse
import concurrent.futures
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
WORKDIR = Path(__file__).resolve().parent
BIN_R8K2 = WORKDIR / "train_r8k2_084"
BIN_TSTD = WORKDIR / "train_tstd_084"
HAZARD_BIN = WORKDIR / "rand_hazard_train_main.bin"

sys.path.insert(0, str(WORKDIR))
import model_r8k2_084 as m8  # noqa: E402
import model_tstd_084 as mt  # noqa: E402


def flat_to_pt_r8k2(bin_path: Path, pt_path: Path, seed: int):
    flat = np.fromfile(bin_path, dtype=np.float32)
    net = m8.R8K2Net(seed=seed).float().eval()
    net.load_flat_params(flat)
    torch.save(net.state_dict(), pt_path)


def flat_to_pt_tstd(bin_path: Path, pt_path: Path, seed: int):
    flat = np.fromfile(bin_path, dtype=np.float32)
    net = mt.TStdEqNet(seed=seed).float().eval()
    net.load_flat_params(flat)
    torch.save(net.state_dict(), pt_path)


def run_r8k2_job(kind: str, seed: int, gpu_id: str, r3_ref: float, warmup_steps: int, stage2_steps: int):
    """Train R8-K2-Full or R8-K2-RandEMA completely from scratch (Stage 1 -> Stage 2)."""
    is_rand = (kind == "randema")
    arm1 = "r8k2_randema_warmup" if is_rand else "r8k2_warmup"
    arm2 = "r8k2_randema_full" if is_rand else "r8k2_full"
    tag = f"r8k2_{'randema' if is_rand else 'full'}_seed{seed}"
    out_pt = WORKDIR / f"model_r8k2_{'randema' if is_rand else 'full'}_s{warmup_steps + stage2_steps}_seed{seed}.pt"
    log_s1 = WORKDIR / f"train_log_{tag}_s1.json"
    log_s2 = WORKDIR / f"train_log_{tag}_s2.json"

    if out_pt.exists() and log_s1.exists() and log_s2.exists():
        print(f"[GPU {gpu_id}] SKIP already done: {out_pt.name}", flush=True)
        return {"job": tag, "gpu": gpu_id, "skipped": True}

    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tr084_{tag}_"))
    try:
        net0 = m8.R8K2Net(seed=seed).float().eval()
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        w1_bin = tmp_dir / "w_s1.bin"
        s2_init_bin = tmp_dir / "s2_init.bin"
        w2_bin = tmp_dir / "w_s2.bin"
        net0.flatten_params().tofile(init_bin)
        net0.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        if is_rand:
            env["R8_HAZARD_BIN"] = str(HAZARD_BIN)
            env["R8_RAND_SEED"] = str(seed)

        print(f"[GPU {gpu_id}] START {tag} Stage 1 ({arm1}, {warmup_steps} steps)", flush=True)
        subprocess.run([
            str(BIN_R8K2), "--train", arm1,
            str(init_bin), str(pe_bin), str(ROOT_068 / "ranked" / "train_main"),
            str(warmup_steps), str(seed), f"{r3_ref:.10f}",
            str(w1_bin), str(log_s1), f"{m8.LAMBDA_RATIO:.6f}",
        ], env=env, check=True)

        # Load Stage 1 weights, freshly initialize stopper for Stage 2
        net1 = m8.R8K2Net(seed=seed).float().eval()
        net1.load_flat_params(np.fromfile(w1_bin, dtype=np.float32))
        net1.reinit_stopper(seed=seed)
        net1.flatten_params().tofile(s2_init_bin)

        print(f"[GPU {gpu_id}] START {tag} Stage 2 ({arm2}, {stage2_steps} steps @ {m8.TARGET_BUDGET:.2f}B)", flush=True)
        subprocess.run([
            str(BIN_R8K2), "--train", arm2,
            str(s2_init_bin), str(pe_bin), str(ROOT_068 / "ranked" / "train_main"),
            str(stage2_steps), str(seed), f"{r3_ref:.10f}",
            str(w2_bin), str(log_s2), f"{m8.LAMBDA_RATIO:.6f}",
        ], env=env, check=True)

        flat_to_pt_r8k2(w2_bin, out_pt, seed=seed)
        dt = time.time() - t0
        print(f"[GPU {gpu_id}] DONE  {tag} -> {out_pt.name} ({out_pt.stat().st_size:,} B, {dt:.1f}s)", flush=True)
        return {"job": tag, "gpu": gpu_id, "elapsed_s": dt}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_tstd_job(seed: int, gpu_id: str, steps: int, match_steps: int | None = None):
    """Train T_std_eq from scratch. If match_steps is provided (> steps), saves both steps and match_steps."""
    total_steps = match_steps if (match_steps is not None and match_steps > steps) else steps
    tag = f"tstd_eq_seed{seed}"
    pt_8192 = WORKDIR / f"model_tstd_eq_s{steps}_seed{seed}.pt"
    pt_match = WORKDIR / f"model_tstd_eq_match_s{total_steps}_seed{seed}.pt" if total_steps > steps else None
    log_path = WORKDIR / f"train_log_{tag}.json"

    if pt_8192.exists() and (pt_match is None or pt_match.exists()) and log_path.exists():
        print(f"[GPU {gpu_id}] SKIP already done: {pt_8192.name}", flush=True)
        return {"job": tag, "gpu": gpu_id, "skipped": True}

    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tr084_{tag}_"))
    try:
        net0 = mt.TStdEqNet(seed=seed).float().eval()
        init_bin = tmp_dir / "init.bin"
        pe_bin = tmp_dir / "pe.bin"
        w_final = tmp_dir / "w_final.bin"
        w_mid = tmp_dir / "w_8192.bin"
        net0.flatten_params().tofile(init_bin)
        net0.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id

        cmd = [
            str(BIN_TSTD), "--train",
            str(init_bin), str(pe_bin), str(ROOT_068 / "ranked" / "train_main"),
            str(total_steps), str(seed),
            str(w_final), str(log_path),
        ]
        if total_steps > steps:
            cmd.extend([str(steps), str(w_mid)])

        print(f"[GPU {gpu_id}] START {tag} ({total_steps} steps" + (f", saving mid {steps}" if total_steps > steps else "") + ")", flush=True)
        subprocess.run(cmd, env=env, check=True)

        if total_steps > steps:
            flat_to_pt_tstd(w_mid, pt_8192, seed=seed)
            flat_to_pt_tstd(w_final, pt_match, seed=seed)
        else:
            flat_to_pt_tstd(w_final, pt_8192, seed=seed)

        dt = time.time() - t0
        print(f"[GPU {gpu_id}] DONE  {tag} ({dt:.1f}s)", flush=True)
        return {"job": tag, "gpu": gpu_id, "elapsed_s": dt}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_gpu_stream(gpu_id: str, jobs: list[tuple], r3_ref: float, warmup_steps: int, stage2_steps: int, match_steps: int):
    results = []
    for kind, seed in jobs:
        if kind in ("full", "randema"):
            results.append(run_r8k2_job(kind, seed, gpu_id, r3_ref, warmup_steps, stage2_steps))
        elif kind == "tstd_match":
            results.append(run_tstd_job(seed, gpu_id, warmup_steps + stage2_steps, match_steps=match_steps))
        elif kind == "tstd":
            results.append(run_tstd_job(seed, gpu_id, warmup_steps + stage2_steps, match_steps=None))
        else:
            raise ValueError(f"Unknown job kind: {kind}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup-steps", type=int, default=4096)
    ap.add_argument("--stage2-steps", type=int, default=4096)
    args = ap.parse_args()

    flops_info = m8.compute_train_flops_summary(args.warmup_steps, args.stage2_steps)
    match_steps = flops_info["tstd_match_train_flops_steps"]
    _, train_offsets = m8.read(ROOT_068 / "ranked", "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[TRAIN-084] r3_ref={r3_ref:,.2f}, T_std_eq match_train_flops_steps={match_steps}", flush=True)

    gpu0_jobs = [
        ("full", 67),
        ("tstd", 68),
        ("full", 69),
        ("randema", 67),
        ("randema", 69),
    ]
    gpu1_jobs = [
        ("tstd_match", 67),
        ("full", 68),
        ("randema", 68),
        ("tstd", 69),
    ]

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_gpu_stream, "0", gpu0_jobs, r3_ref, args.warmup_steps, args.stage2_steps, match_steps)
        f1 = ex.submit(run_gpu_stream, "1", gpu1_jobs, r3_ref, args.warmup_steps, args.stage2_steps, match_steps)
        r0 = f0.result()
        r1 = f1.result()

    wall = time.time() - t0
    manifest = {
        "wall_time_s": wall,
        "r3_ref": r3_ref,
        "train_flops_info": flops_info,
        "gpu0_stream": r0,
        "gpu1_stream": r1,
    }
    (WORKDIR / "train_manifest_084.json").write_text(json.dumps(manifest, indent=2))
    print(f"[TRAIN-084] ALL 9 MODELS FINISHED in {wall:.1f}s ({wall/60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
