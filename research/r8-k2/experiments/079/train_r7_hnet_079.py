#!/usr/bin/env python3
"""Train R7-HNet (4,096 updates, 16,777,216 tokens, seed=67, d=256, K=4) on Tesla P40 GPU 0 (CUDA_VISIBLE_DEVICES=0, 0.00 CCU)."""
import argparse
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
import model_r7_hnet_079 as m79  # noqa: E402

SEED = 67
STEPS = 4096


def flat_to_pt(bin_path: Path, pt_path: Path):
    flat = np.fromfile(bin_path, dtype=np.float32)
    assert len(flat) == m79.TOTAL_PARAMS_R7, f"Bad param count: {len(flat)}"
    net = m79.R7HNet(seed=SEED).float().eval()
    net.load_flat_params_np(flat)
    torch.save(net.state_dict(), pt_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--lambda-ratio", type=float, default=0.05)
    ap.add_argument("--tag", type=str, default="r7_hnet")
    args = ap.parse_args()

    tmp_dir = Path(tempfile.mkdtemp(prefix="r7_hnet_079_train_"))
    try:
        net0 = m79.R7HNet(seed=args.seed).float().train()
        init_bin = tmp_dir / "init_params.bin"
        pe_bin = tmp_dir / "pe.bin"
        net0.flat_params_np().tofile(init_bin)
        net0.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        out_w_bin = tmp_dir / f"w_{args.tag}.bin"
        out_log = WORKDIR / f"train_log_{args.tag}.json"
        out_pt = WORKDIR / f"model_{args.tag}_s{args.steps}_seed{args.seed}.pt"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        print(
            f"========== Training {args.tag} ({args.steps} steps, seed={args.seed}, "
            f"lambda_ratio={args.lambda_ratio}) on P40 GPU 0 ==========",
            flush=True,
        )
        subprocess.run([
            str(WORKDIR / "train_r7_hnet_079"),
            "--train-r7",
            str(init_bin),
            str(pe_bin),
            str(ROOT_068 / "ranked" / "train_main"),
            str(args.steps),
            str(args.seed),
            str(out_w_bin),
            str(out_log),
            str(args.lambda_ratio),
        ], env=env, check=True)
        flat_to_pt(out_w_bin, out_pt)
        out_w_bin.unlink(missing_ok=True)
        print(f"[SAVED] {out_pt} ({out_pt.stat().st_size:,} bytes)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
