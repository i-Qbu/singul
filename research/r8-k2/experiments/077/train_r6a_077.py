#!/usr/bin/env python3
"""Train R6a (4,096 updates, 16,777,216 tokens, seed=67, d=256, K=4) on Tesla P40 (CUDA_VISIBLE_DEVICES=1, 0.00 CCU).
Supports default R6a run and optional R6a-fix modes (rate/long/bias) per Consultation 072 §2.5.
"""
import argparse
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
sys.path.insert(0, str(WORKDIR))
import model_r6a_077 as m77  # noqa: E402

SEED = 67
STEPS = 4096


def flat_to_pt(bin_path: Path, pt_path: Path):
    flat = np.fromfile(bin_path, dtype=np.float32)
    assert len(flat) == m77.TOTAL_PARAMS_R6A, f"Bad param count: {len(flat)}"
    net = m77.R6a(seed=SEED).float().eval()
    net.load_flat_params_np(flat)
    torch.save(net.state_dict(), pt_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--w-rate", type=float, default=0.01)
    ap.add_argument("--w-len", type=float, default=0.01)
    ap.add_argument("--eps-floor", type=float, default=0.01)
    ap.add_argument("--long-focus", type=int, default=0)
    ap.add_argument("--tag", type=str, default="r6a")
    args = ap.parse_args()

    tmp_dir = Path(tempfile.mkdtemp(prefix="r6a_077_train_"))
    try:
        net0 = m77.R6a(seed=args.seed).float().train()
        init_bin = tmp_dir / "init_params.bin"
        pe_bin = tmp_dir / "pe.bin"
        net0.flat_params_np().tofile(init_bin)
        net0.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        out_w_bin = tmp_dir / f"w_{args.tag}.bin"
        out_log = WORKDIR / f"train_log_{args.tag}.json"
        out_pt = WORKDIR / f"model_{args.tag}_s{args.steps}_seed{args.seed}.pt"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        print(
            f"========== Training {args.tag} ({args.steps} steps, seed={args.seed}, "
            f"w_rate={args.w_rate}, w_len={args.w_len}, eps_floor={args.eps_floor}, long_focus={args.long_focus}) "
            f"on P40 GPU 1 ==========",
            flush=True,
        )
        subprocess.run([
            str(WORKDIR / "train_r6a_077"),
            "--train-r6a",
            str(init_bin),
            str(pe_bin),
            str(ROOT_068 / "ranked" / "train_main"),
            str(args.steps),
            str(args.seed),
            str(out_w_bin),
            str(out_log),
            str(args.w_rate),
            str(args.w_len),
            str(args.eps_floor),
            str(args.long_focus),
            str(tmp_dir),
        ], env=env, check=True)
        flat_to_pt(out_w_bin, out_pt)
        out_w_bin.unlink(missing_ok=True)
        print(f"[SAVED] {out_pt} ({out_pt.stat().st_size:,} bytes)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
