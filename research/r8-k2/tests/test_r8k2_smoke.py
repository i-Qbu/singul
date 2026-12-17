#!/usr/bin/env python3
"""CPU smoke test for R8-K2-Full and T_std_eq standalone imports and forward pass."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
EXP_084 = ROOT / "experiments" / "084"
if str(EXP_084) not in sys.path:
    sys.path.insert(0, str(EXP_084))

import model_r8k2_084 as m8  # noqa: E402
import model_tstd_084 as mt  # noqa: E402


def test_r8k2_full_cpu_smoke() -> None:
    net = m8.R8K2Net(seed=67).cpu().eval()
    total_params = sum(p.numel() for p in net.parameters())
    assert total_params == 4_511_046, f"Expected 4,511,046 params, got {total_params}"

    x = torch.arange(1, 9, dtype=torch.long).unsqueeze(0)  # [1, 8]
    seg = torch.zeros_like(x)
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        out = m8.forward_r8k2_sequential(net, x, seg, pos, use_coop=True)
        logits = out[0] if isinstance(out, tuple) else out

    assert tuple(logits.shape) == (1, 8, 2, 4096), f"Unexpected logits shape: {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "R8-K2-Full logits contain non-finite values"


def test_tstd_eq_cpu_smoke() -> None:
    net = mt.TStdEqNet(seed=67).cpu().eval()
    total_params = sum(p.numel() for p in net.parameters())
    assert total_params == 4_506_912, f"Expected 4,506,912 params, got {total_params}"

    x = torch.arange(1, 9, dtype=torch.long).unsqueeze(0)  # [1, 8]
    seg = torch.zeros_like(x)
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        logits = net(x, seg, pos)

    assert tuple(logits.shape) == (1, 8, 4096), f"Unexpected logits shape: {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "T_std_eq logits contain non-finite values"


if __name__ == "__main__":
    test_r8k2_full_cpu_smoke()
    test_tstd_eq_cpu_smoke()
    print("[PASS] test_r8k2_smoke: R8-K2-Full (4,511,046 params, [1, 8, 2, 4096]) & T_std_eq (4,506,912 params, [1, 8, 4096])")
