#!/usr/bin/env python3
"""Train all 4 R6b 2x2 arms (r6b_base, r6b_requery, r6b_coop, r6b_full) on Tesla P40 (GPU 1, 0.00 CCU).
All 4 arms branch from the identical 4,096-update R5-HierParent checkpoint (seed=67) and run
4,096 additional updates (total 8,192 updates, identical data order on train_main).
Saves compact PyTorch .pt checkpoints and removes temporary .bin files.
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
DIR_075 = Path(__file__).resolve().parent.parent / "075"
WORKDIR = Path(__file__).resolve().parent
CKPT_R5 = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"
BIN_R6B = WORKDIR / "train_r6b_p40"

sys.path.insert(0, str(WORKDIR))
import model_r6b as m6b  # noqa: E402

SEED = 67
ADD_STEPS = 4096
TOTAL_STEPS = 8192
ALL_ARMS = ("r6b_base", "r6b_requery", "r6b_coop", "r6b_full")


def flat_to_pt(bin_path: Path, pt_path: Path):
    flat = np.fromfile(bin_path, dtype=np.float32)
    net = m6b.R6bNet().float().eval()
    net.load_flat_params(flat)
    torch.save(net.state_dict(), pt_path)


def main():
    arms = sys.argv[1:] if len(sys.argv) > 1 else list(ALL_ARMS)
    _, train_offsets = m6b.read(ROOT_068 / "ranked", "train_main")
    r3_ref_flops = m6b.compute_train_r3_f2_mean_flops(train_offsets.numpy())
    print(f"[TRAIN-R6B] Shared start ckpt: {CKPT_R5}", flush=True)
    print(f"[TRAIN-R6B] train_main R3 fixed-2 mean FLOPs/pos = {r3_ref_flops:,.2f}", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="r6b_train_"))
    try:
        vb = m6b.load_vocab_bytes()
        vocab_bin = m6b.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        net0 = m6b.R6bNet().float().eval()
        net0.load_from_r5_checkpoint(CKPT_R5, seed=SEED)
        init_bin = tmp_dir / "init_r6b_s4096_seed67.bin"
        pe_bin = tmp_dir / "pe.bin"
        net0.flatten_params().tofile(init_bin)
        net0.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"

        for arm in arms:
            assert arm in m6b.ARM_SPECS
            out_w_bin = tmp_dir / f"w_{arm}.bin"
            out_log = WORKDIR / f"train_log_{arm}.json"
            out_pt = WORKDIR / f"model_{arm}_s{TOTAL_STEPS}_seed{SEED}.pt"
            print(f"\n========== Training {m6b.ARM_SPECS[arm]['label']} (+{ADD_STEPS} -> {TOTAL_STEPS} steps, seed={SEED}) ==========", flush=True)
            subprocess.run([
                str(BIN_R6B), "--train", arm, str(vocab_bin), str(init_bin), str(pe_bin),
                str(ROOT_068 / "ranked" / "train_main"),
                str(ADD_STEPS), str(SEED), f"{r3_ref_flops:.10f}",
                str(out_w_bin), str(out_log),
            ], env=env, check=True)
            flat_to_pt(out_w_bin, out_pt)
            out_w_bin.unlink(missing_ok=True)
            print(f"[SAVED] {out_pt} ({out_pt.stat().st_size:,} bytes)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
