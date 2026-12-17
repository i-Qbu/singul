#!/usr/bin/env python3
"""086 Parallel Training on 2x Tesla P40 (GPU 0: en_wiki, GPU 1: py_code; 0.00 CCU; sealed_test untouched).
Reuses 084 verified C++20/CUDA binaries (train_r8k2_084, train_tstd_084) and models without modification.

Per domain (seed 67):
  Wave 1 (parallel GPU0=en_wiki, GPU1=py_code):
    - R8-K2-Full (Stage 1 4096 + Stage 2 4096 @ 0.85B = 8192 updates) -> saved permanently in WORKDIR
    - Build domain-specific empirical elapsed-length hazard table strictly from train_main ONLY
  Wave 2 (parallel GPU0=en_wiki, GPU1=py_code):
    - R8-K2-RandEMA (from scratch with domain hazard table + EMA + coop = 8192 updates) -> /tmp/r8k2_086_models
  Wave 3 (parallel GPU0=en_wiki, GPU1=py_code):
    - T_std_eq (8,192 updates + exact train-FLOPs-matched 9,734 updates) -> /tmp/r8k2_086_models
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

DIR_084 = Path(__file__).resolve().parent.parent / "084"
WORKDIR = Path(__file__).resolve().parent
TMP_DATA_DIR = Path("/tmp/r8k2_086_data")
TMP_MODEL_DIR = Path("/tmp/r8k2_086_models")

BIN_R8K2 = DIR_084 / "train_r8k2_084"
BIN_TSTD = DIR_084 / "train_tstd_084"

sys.path.insert(0, str(DIR_084))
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


def build_domain_hazard(domain: str, full_pt: Path, seed: int, gpu_id: str) -> dict:
    """Build causal empirical elapsed-length hazard table strictly from domain train_main."""
    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"haz086_{domain}_"))
    try:
        net = m8.R8K2Net(seed=seed).float().eval()
        net.load_state_dict(torch.load(full_pt, weights_only=True, map_location="cpu"), strict=True)
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        cls_bin = tmp_dir / "train_main_cls.u8"
        net.flatten_params().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        data_dir = TMP_DATA_DIR / domain
        subprocess.run([
            str(BIN_R8K2), "--dump-cls", "r8k2_full", str(w_bin), str(pe_bin),
            str(data_dir / "train_main"), str(cls_bin),
        ], env=env, check=True)

        cls = np.fromfile(cls_bin, dtype=np.uint8)
        _, offsets_t = m8.read(data_dir, "train_main")
        offsets = offsets_t.numpy()
        assert len(cls) == int(offsets[-1])

        cnt_c = np.zeros(512, dtype=np.int64)
        hit_c = np.zeros(512, dtype=np.int64)
        cnt_f = np.zeros(512, dtype=np.int64)
        hit_f = np.zeros(512, dtype=np.int64)

        for d in range(len(offsets) - 1):
            s0, s1 = int(offsets[d]), int(offsets[d + 1])
            for c0 in range(s0, s1, 512):
                c1 = min(s1, c0 + 512)
                fl = 0
                cl = 0
                for t in range(c0, c1):
                    fl = min(fl + 1, 512)
                    cl = min(cl + 1, 512)
                    v = int(cls[t])
                    cnt_c[cl - 1] += 1
                    if v == 2:
                        hit_c[cl - 1] += 1
                        fl = 0
                        cl = 0
                    else:
                        cnt_f[fl - 1] += 1
                        if v == 1:
                            hit_f[fl - 1] += 1
                            fl = 0

        base_c = float(hit_c.sum() / cnt_c.sum())
        base_f = float(hit_f.sum() / cnt_f.sum())
        prior = 20.0
        h_coarse = ((hit_c + prior * base_c) / (cnt_c + prior)).astype(np.float32)
        h_fine_nc = ((hit_f + prior * base_f) / (cnt_f + prior)).astype(np.float32)

        out_bin = WORKDIR / "data" / domain / "rand_hazard_train_main.bin"
        np.concatenate([h_coarse, h_fine_nc]).tofile(out_bin)
        meta = {
            "domain": domain,
            "source_split": "train_main",
            "n_tokens": int(len(cls)),
            "n_docs": int(len(offsets) - 1),
            "empirical_fine_rate": float((cls >= 1).mean()),
            "empirical_coarse_rate": float((cls == 2).mean()),
            "empirical_fine_only_rate": float((cls == 1).mean()),
            "base_coarse_hazard": base_c,
            "base_fine_nc_hazard": base_f,
            "laplace_prior": prior,
            "elapsed_s": round(time.time() - t0, 2),
        }
        (WORKDIR / "data" / domain / "rand_hazard_meta.json").write_text(json.dumps(meta, indent=2))
        print(
            f"[GPU {gpu_id}][{domain}] HAZARD built ({len(cls):,} tok): "
            f"fine={meta['empirical_fine_rate']*100:.2f}%, coarse={meta['empirical_coarse_rate']*100:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
        return meta
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_r8k2_job(domain: str, kind: str, seed: int, gpu_id: str, r3_ref: float, warmup_steps: int, stage2_steps: int):
    is_rand = (kind == "randema")
    arm1 = "r8k2_randema_warmup" if is_rand else "r8k2_warmup"
    arm2 = "r8k2_randema_full" if is_rand else "r8k2_full"
    tag = f"{domain}_r8k2_{'randema' if is_rand else 'full'}_seed{seed}"
    out_pt = (TMP_MODEL_DIR if is_rand else WORKDIR) / f"model_{domain}_r8k2_{'randema' if is_rand else 'full'}_s{warmup_steps + stage2_steps}_seed{seed}.pt"
    log_s1 = WORKDIR / f"train_log_{tag}_s1.json"
    log_s2 = WORKDIR / f"train_log_{tag}_s2.json"

    if out_pt.exists() and log_s1.exists() and log_s2.exists():
        print(f"[GPU {gpu_id}] SKIP already done: {out_pt.name}", flush=True)
        return {"job": tag, "gpu": gpu_id, "skipped": True, "pt_path": str(out_pt)}

    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tr086_{tag}_"))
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
            haz_bin = WORKDIR / "data" / domain / "rand_hazard_train_main.bin"
            assert haz_bin.exists(), f"Missing hazard bin: {haz_bin}"
            env["R8_HAZARD_BIN"] = str(haz_bin)
            env["R8_RAND_SEED"] = str(seed)

        train_prefix = str(TMP_DATA_DIR / domain / "train_main")
        print(f"[GPU {gpu_id}] START {tag} Stage 1 ({arm1}, {warmup_steps} steps)", flush=True)
        subprocess.run([
            str(BIN_R8K2), "--train", arm1,
            str(init_bin), str(pe_bin), train_prefix,
            str(warmup_steps), str(seed), f"{r3_ref:.10f}",
            str(w1_bin), str(log_s1), f"{m8.LAMBDA_RATIO:.6f}",
        ], env=env, check=True)

        net1 = m8.R8K2Net(seed=seed).float().eval()
        net1.load_flat_params(np.fromfile(w1_bin, dtype=np.float32))
        net1.reinit_stopper(seed=seed)
        net1.flatten_params().tofile(s2_init_bin)

        print(f"[GPU {gpu_id}] START {tag} Stage 2 ({arm2}, {stage2_steps} steps @ {m8.TARGET_BUDGET:.2f}B)", flush=True)
        subprocess.run([
            str(BIN_R8K2), "--train", arm2,
            str(s2_init_bin), str(pe_bin), train_prefix,
            str(stage2_steps), str(seed), f"{r3_ref:.10f}",
            str(w2_bin), str(log_s2), f"{m8.LAMBDA_RATIO:.6f}",
        ], env=env, check=True)

        out_pt.parent.mkdir(parents=True, exist_ok=True)
        flat_to_pt_r8k2(w2_bin, out_pt, seed=seed)
        dt = time.time() - t0
        print(f"[GPU {gpu_id}] DONE  {tag} -> {out_pt.name} ({out_pt.stat().st_size:,} B, {dt:.1f}s)", flush=True)
        return {"job": tag, "gpu": gpu_id, "elapsed_s": round(dt, 2), "pt_path": str(out_pt)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_tstd_job(domain: str, seed: int, gpu_id: str, steps: int, match_steps: int):
    tag = f"{domain}_tstd_eq_seed{seed}"
    pt_8192 = TMP_MODEL_DIR / f"model_{domain}_tstd_eq_s{steps}_seed{seed}.pt"
    pt_match = TMP_MODEL_DIR / f"model_{domain}_tstd_eq_match_s{match_steps}_seed{seed}.pt"
    log_path = WORKDIR / f"train_log_{tag}.json"

    if pt_8192.exists() and pt_match.exists() and log_path.exists():
        print(f"[GPU {gpu_id}] SKIP already done: {pt_8192.name}", flush=True)
        return {"job": tag, "gpu": gpu_id, "skipped": True, "pt_8192": str(pt_8192), "pt_match": str(pt_match)}

    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"tr086_{tag}_"))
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
        train_prefix = str(TMP_DATA_DIR / domain / "train_main")

        cmd = [
            str(BIN_TSTD), "--train",
            str(init_bin), str(pe_bin), train_prefix,
            str(match_steps), str(seed),
            str(w_final), str(log_path),
            str(steps), str(w_mid),
        ]
        print(f"[GPU {gpu_id}] START {tag} ({match_steps} steps, saving mid {steps})", flush=True)
        subprocess.run(cmd, env=env, check=True)

        TMP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        flat_to_pt_tstd(w_mid, pt_8192, seed=seed)
        flat_to_pt_tstd(w_final, pt_match, seed=seed)

        dt = time.time() - t0
        print(f"[GPU {gpu_id}] DONE  {tag} ({dt:.1f}s)", flush=True)
        return {"job": tag, "gpu": gpu_id, "elapsed_s": round(dt, 2), "pt_8192": str(pt_8192), "pt_match": str(pt_match)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_domain_pipeline(domain: str, gpu_id: str, seed: int, warmup_steps: int, stage2_steps: int, match_steps: int):
    _, train_offsets = m8.read(TMP_DATA_DIR / domain, "train_main")
    r3_ref = m8.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[GPU {gpu_id}][{domain}] r3_ref={r3_ref:,.2f}, match_steps={match_steps}", flush=True)

    # 1. R8-K2-Full
    res_full = run_r8k2_job(domain, "full", seed, gpu_id, r3_ref, warmup_steps, stage2_steps)
    # 2. Build domain empirical hazard strictly from train_main
    haz_meta = build_domain_hazard(domain, Path(res_full["pt_path"]), seed, gpu_id)
    # 3. R8-K2-RandEMA
    res_rand = run_r8k2_job(domain, "randema", seed, gpu_id, r3_ref, warmup_steps, stage2_steps)
    # 4. T_std_eq (8,192 + 9,734)
    res_tstd = run_tstd_job(domain, seed, gpu_id, warmup_steps + stage2_steps, match_steps)

    return {
        "domain": domain,
        "gpu": gpu_id,
        "r3_ref": r3_ref,
        "full": res_full,
        "hazard": haz_meta,
        "randema": res_rand,
        "tstd": res_tstd,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=67)
    ap.add_argument("--warmup-steps", type=int, default=4096)
    ap.add_argument("--stage2-steps", type=int, default=4096)
    args = ap.parse_args()

    flops_info = m8.compute_train_flops_summary(args.warmup_steps, args.stage2_steps)
    match_steps = flops_info["tstd_match_train_flops_steps"]
    print(f"[TRAIN-086] Starting 2-domain parallel pipeline (GPU0=en_wiki, GPU1=py_code), match_steps={match_steps}", flush=True)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_en = ex.submit(run_domain_pipeline, "en_wiki", "0", args.seed, args.warmup_steps, args.stage2_steps, match_steps)
        f_py = ex.submit(run_domain_pipeline, "py_code", "1", args.seed, args.warmup_steps, args.stage2_steps, match_steps)
        r_en = f_en.result()
        r_py = f_py.result()

    wall = time.time() - t0
    manifest = {
        "wall_time_s": round(wall, 2),
        "seed": args.seed,
        "warmup_steps": args.warmup_steps,
        "stage2_steps": args.stage2_steps,
        "train_flops_info": flops_info,
        "en_wiki": r_en,
        "py_code": r_py,
    }
    (WORKDIR / "train_manifest_086.json").write_text(json.dumps(manifest, indent=2))
    print(f"[TRAIN-086] ALL 6 MODELS FINISHED in {wall:.1f}s ({wall/60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
