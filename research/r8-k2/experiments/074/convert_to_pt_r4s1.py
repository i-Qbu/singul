#!/usr/bin/env python3
"""Convert flat float32 CUDA trained weights to PyTorch R3/R4-stage1 state_dict (.pt)."""
import sys
from pathlib import Path
import numpy as np
import torch

WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKDIR))
import model_r4s1  # noqa: E402


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <weights.bin> <out.pt>", file=sys.stderr)
        sys.exit(1)
    bin_path = Path(sys.argv[1])
    out_pt = Path(sys.argv[2])

    flat = np.fromfile(bin_path, dtype=np.float32)
    net = model_r4s1.R3().float()
    expected = sum(p.numel() for p in net.parameters())
    assert flat.size == expected, f"Expected {expected} floats, got {flat.size}"

    off = 0
    with torch.no_grad():
        for p in net.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)))
            off += n
    assert off == expected

    torch.save(net.state_dict(), out_pt)
    print(f"[CONVERT-R4S1] Saved {out_pt} ({out_pt.stat().st_size} bytes, {expected} params)")


if __name__ == "__main__":
    main()
