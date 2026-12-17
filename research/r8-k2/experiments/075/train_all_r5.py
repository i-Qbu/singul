#!/usr/bin/env python3
"""Train all 3 R5 Stage 1 arms (R5-FlatSep, R5-HierCount, R5-HierParent) on Tesla P40 (GPU 1).
Identical init weights (seed=67), 4,096 updates (16,777,216 tokens), lr=3e-4, wd=0.01, clip=1.0.
Converts trained weights to compact PyTorch .pt checkpoints and removes temporary .bin files.
"""
import os
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path
import numpy as np
import torch

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKDIR))
import model_r5  # noqa: E402

SEED = 67
STEPS = 4096


def flat_to_pt(bin_path: Path, pt_path: Path):
    flat = np.fromfile(bin_path, dtype=np.float32)
    assert len(flat) == model_r5.TOTAL_PARAMS, f"Bad param count: {len(flat)}"
    torch.manual_seed(SEED)
    net = model_r5.R3().float().eval()
    off = 0
    with torch.no_grad():
        for p in net.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)))
            off += n
    assert off == model_r5.TOTAL_PARAMS
    torch.save(net.state_dict(), pt_path)


def main():
    modes = sys.argv[1:] if len(sys.argv) > 1 else list(model_r5.VALID_MODES)
    tmp_dir = Path(tempfile.mkdtemp(prefix="r5_train_"))
    try:
        vb = model_r5.load_vocab_bytes()
        vocab_bin = model_r5.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        torch.manual_seed(SEED)
        net0 = model_r5.R3().float().train()
        init_bin = tmp_dir / "init_params_seed67.bin"
        pe_bin = tmp_dir / "pe.bin"
        flat0 = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net0.parameters()])
        flat0.tofile(init_bin)
        net0.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"

        for mode in modes:
            assert mode in model_r5.VALID_MODES
            out_w_bin = tmp_dir / f"w_{mode}.bin"
            out_log = WORKDIR / f"train_log_{mode}.json"
            out_pt = WORKDIR / f"model_r5_{mode}_s{STEPS}_seed{SEED}.pt"
            print(f"\n========== Training R5-{mode} ({STEPS} steps, seed={SEED}) ==========", flush=True)
            subprocess.run([
                str(WORKDIR / "train_r5_p40"),
                "--train",
                mode,
                str(vocab_bin),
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
