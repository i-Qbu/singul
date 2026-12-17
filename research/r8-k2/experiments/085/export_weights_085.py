#!/usr/bin/env python3
"""Export 084 seed 67 checkpoints to aligned FP32 binary files for engine_gate3_085."""
import os
import sys
from pathlib import Path
import numpy as np
import torch

DIR_084 = Path(__file__).resolve().parent.parent / "084"
WORKDIR = Path(__file__).resolve().parent
if str(DIR_084) not in sys.path:
    sys.path.insert(0, str(DIR_084))


def np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32, copy=False).ravel()


def export_tstd(pt_path: Path, out_path: Path):
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    parts = [np32(sd["pe"]), np32(sd["emb.weight"])]
    for l in range(16):
        p = f"blocks.{l}."
        parts.append(np32(sd[p + "ln.weight"]))
        parts.append(np32(sd[p + "ln.bias"]))
        w_qkv = torch.cat([sd[p + "q.weight"], sd[p + "k.weight"], sd[p + "v.weight"]], dim=0)
        parts.append(np32(w_qkv))
        parts.append(np32(sd[p + "o.weight"]))
        parts.append(np32(sd[p + "ff.0.weight"]))
        parts.append(np32(sd[p + "ff.0.bias"]))
        parts.append(np32(sd[p + "ff.1.weight"]))
        parts.append(np32(sd[p + "ff.3.weight"]))
    parts.append(np32(sd["out.weight"]))
    parts.append(np32(sd["out.bias"]))
    flat = np.concatenate(parts)
    flat.tofile(out_path)
    print(f"[EXPORT] {out_path.name}: {len(flat)} floats ({out_path.stat().st_size / 1e6:.2f} MB)")


def export_r8k2(pt_path: Path, out_path: Path):
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    parts = [
        np32(sd["base.pe"]),
        np32(sd["base.step_emb"]),
        np32(sd["base.emb.weight"]),
    ]
    # Bottom 1 layer
    p = "base.bottom.0."
    parts.append(np32(sd[p + "ln.weight"]))
    parts.append(np32(sd[p + "ln.bias"]))
    parts.append(np32(torch.cat([sd[p + "q.weight"], sd[p + "k.weight"], sd[p + "v.weight"]], dim=0)))
    parts.append(np32(sd[p + "o.weight"]))
    parts.append(np32(sd[p + "ff.0.weight"]))
    parts.append(np32(sd[p + "ff.0.bias"]))
    parts.append(np32(sd[p + "ff.1.weight"]))
    parts.append(np32(sd[p + "ff.3.weight"]))
    # Shared 2 layers
    for u in range(2):
        p = f"base.shared.{u}."
        parts.append(np32(sd[p + "ln.weight"]))
        parts.append(np32(sd[p + "ln.bias"]))
        parts.append(np32(sd[p + "q.weight"]))
        parts.append(np32(torch.cat([sd[p + "k.weight"], sd[p + "v.weight"]], dim=0)))
        parts.append(np32(sd[p + "o.weight"]))
        parts.append(np32(sd[p + "ff.0.weight"]))
        parts.append(np32(sd[p + "ff.0.bias"]))
        parts.append(np32(sd[p + "ff.1.weight"]))
        ff2 = sd[p + "ff.3.weight"]  # [256, 2048]
        parts.append(np32(ff2[:, :512].contiguous()))
        parts.append(np32(ff2))
    parts.append(np32(sd["base.out.weight"]))
    parts.append(np32(sd["base.out.bias"]))
    # Boundary head
    parts.append(np32(sd["bhead.ln.weight"]))
    parts.append(np32(sd["bhead.ln.bias"]))
    parts.append(np32(sd["bhead.wq1.weight"]))
    parts.append(np32(sd["bhead.wk1.weight"]))
    parts.append(np32(sd["bhead.wq2.weight"]))
    parts.append(np32(sd["bhead.wk2.weight"]))
    parts.append(np32(sd["bhead.w1"]))
    parts.append(np32(sd["bhead.w2"]))
    parts.append(np32(sd["bhead.alpha"]))
    parts.append(np32(sd["bhead.beta"]))
    # Stopper
    parts.append(np32(sd["stop_fc1.weight"]))
    parts.append(np32(sd["stop_fc1.bias"]))
    parts.append(np32(sd["stop_fc2.weight"]))
    parts.append(np32(sd["stop_fc2.bias"]))

    flat = np.concatenate(parts)
    flat.tofile(out_path)
    print(f"[EXPORT] {out_path.name}: {len(flat)} floats ({out_path.stat().st_size / 1e6:.2f} MB)")


def main():
    out_dir = Path(os.environ.get("GATE3_WEIGHT_DIR", str(WORKDIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    export_tstd(DIR_084 / "model_tstd_eq_match_s9734_seed67.pt", out_dir / "tstd_s67.bin")
    export_r8k2(DIR_084 / "model_r8k2_full_s8192_seed67.pt", out_dir / "r8k2_s67.bin")


if __name__ == "__main__":
    main()
