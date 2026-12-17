#!/usr/bin/env python3
"""Train R5-HierRand (4,096 updates, 16,777,216 tokens, seed=67, identical init & hyperparams to R5-HierParent)
on Tesla P40 (CUDA_VISIBLE_DEVICES=1, 0.00 CCU).
Saves compact PyTorch checkpoint model_r5_hierrand_s4096_seed67.pt (~14 MB) and train_log_hierrand.json.
"""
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
import model_r5_076 as m76  # noqa: E402

SEED = 67
STEPS = 4096


def flat_to_pt(bin_path: Path, pt_path: Path):
    flat = np.fromfile(bin_path, dtype=np.float32)
    assert len(flat) == m76.TOTAL_PARAMS, f"Bad param count: {len(flat)}"
    torch.manual_seed(SEED)
    net = m76.R3().float().eval()
    off = 0
    with torch.no_grad():
        for p in net.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)))
            off += n
    assert off == m76.TOTAL_PARAMS
    torch.save(net.state_dict(), pt_path)


def main():
    rt_bin = WORKDIR / "rand_templates_train_main.bin"
    assert rt_bin.exists(), f"Missing {rt_bin}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="r5_076_train_"))
    try:
        torch.manual_seed(SEED)
        net0 = m76.R3().float().train()
        init_bin = tmp_dir / "init_params_seed67.bin"
        pe_bin = tmp_dir / "pe.bin"
        flat0 = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net0.parameters()])
        flat0.tofile(init_bin)
        net0.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        out_w_bin = tmp_dir / "w_hierrand.bin"
        out_log = WORKDIR / "train_log_hierrand.json"
        out_pt = WORKDIR / f"model_r5_hierrand_s{STEPS}_seed{SEED}.pt"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        print(f"========== Training R5-HierRand ({STEPS} steps, seed={SEED}) on P40 GPU 1 ==========", flush=True)
        subprocess.run([
            str(WORKDIR / "train_r5_076"),
            "--train",
            "hierrand",
            str(rt_bin),
            str(init_bin),
            str(pe_bin),
            str(ROOT_068 / "ranked" / "train_main"),
            str(STEPS),
            str(SEED),
            str(out_w_bin),
            str(out_log),
        ], env=env, check=True)
        flat_to_pt(out_w_bin, out_pt)
        out_w_bin.unlink(missing_ok=True)
        print(f"[SAVED] {out_pt} ({out_pt.stat().st_size:,} bytes)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
