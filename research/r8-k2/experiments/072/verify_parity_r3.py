#!/usr/bin/env python3
"""Numerical parity gate + Causality gate + Variable-depth KV carry-over streaming check:
PyTorch CPU FP32 (model_r3.py) vs CUDA+cuBLAS (train_r3_p40).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKDIR))
import model_r3  # noqa: E402

SEED = 67
TOL = 1e-4


def flatten_params(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def flatten_grads(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.grad.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


@torch.no_grad()
def verify_causality_and_stream(net: model_r3.R3, data):
    """1. Strict future-masking causality check (bit-exact invariance for t < cut when t >= cut is altered).
    2. Variable-depth KV carry-over batched forward_var_depth vs single-token StreamR3 parity.
    """
    net.eval()
    x, _, seg, pos = model_r3.batch(*data, 0, 1, 32)
    cut = 16

    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 137) % (model_r3.V - 1) + 1

    # Standard 4-exit forward causality
    logits_orig, h1_orig, _ = net(x, seg, pos, inspect=True)
    logits_mut, h1_mut, _ = net(x_mut, seg, pos, inspect=True)
    causal_logits_diff = float((logits_orig[:, :cut] - logits_mut[:, :cut]).abs().max())
    causal_h1_diff = float((h1_orig[:, :cut] - h1_mut[:, :cut]).abs().max())

    # Variable-depth KV carry-over causality
    pattern = [1, 4, 2, 3]
    depths = torch.tensor([[pattern[t % 4] for t in range(32)]], dtype=torch.long)
    vd_orig = net.forward_var_depth(x, seg, pos, depths)
    vd_mut = net.forward_var_depth(x_mut, seg, pos, depths)
    causal_vd_diff = float((vd_orig[:, :cut] - vd_mut[:, :cut]).abs().max())

    # Variable-depth batched vs StreamR3 parity (on single document segment)
    # Use a 32-token slice guaranteed inside a single article (doc 0)
    seg0 = torch.zeros_like(seg)
    pos0 = torch.arange(32, dtype=torch.long).unsqueeze(0)
    vd_doc0 = net.forward_var_depth(x, seg0, pos0, depths)[0]  # (32, V)
    stream = model_r3.StreamR3(net)
    stream_outs = []
    for t_idx in range(32):
        d = pattern[t_idx % 4]
        out_t, _, _ = stream.step(int(x[0, t_idx]), lambda _sh, dd=d: dd)
        stream_outs.append(out_t)
    stream_logits = torch.stack(stream_outs, dim=0)
    vd_vs_stream_diff = float((vd_doc0 - stream_logits).abs().max())

    net.train()
    passed = (
        causal_logits_diff == 0.0
        and causal_h1_diff == 0.0
        and causal_vd_diff == 0.0
        and vd_vs_stream_diff < 1e-5
    )
    return {
        "cut": cut,
        "causal_4exit_logits_max_diff": causal_logits_diff,
        "causal_h1_max_diff": causal_h1_diff,
        "causal_var_depth_max_diff": causal_vd_diff,
        "var_depth_vs_stream_max_diff": vd_vs_stream_diff,
        "pass": bool(passed),
    }


def main():
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    net = model_r3.R3().float().train()
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params == model_r3.TOTAL_PARAMS_R3, f"Expected {model_r3.TOTAL_PARAMS_R3}, got {n_params}"

    data = model_r3.read(ROOT_068 / "ranked", "train_main")
    causal_check = verify_causality_and_stream(net, data)
    print("[CAUSALITY-STREAM]", json.dumps(causal_check), flush=True)
    if not causal_check["pass"]:
        raise RuntimeError(f"Causality/stream check FAILED: {causal_check}")

    init_params = flatten_params(net)
    pe = net.pe.detach().cpu().numpy().astype(np.float32)
    init_path = WORKDIR / "init_params_r3_seed67.bin"
    pe_path = WORKDIR / "pe.bin"
    init_params.tofile(init_path)
    pe.tofile(pe_path)

    tmp_dir = WORKDIR / "parity_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    cmd = [
        str(WORKDIR / "train_r3_p40"),
        "--parity",
        str(init_path),
        str(pe_path),
        str(ROOT_068 / "ranked" / "train_main"),
        str(tmp_dir),
    ]
    print("[PARITY-R3] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)

    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    pt_exit_losses_s1 = []
    pt_step_losses = []
    pt_logits_s1 = None
    pt_grads_s1 = None

    for step in range(1, 4):
        x, y, seg, pos = model_r3.batch(*data, (step - 1) * 4096, 8, 512)
        opt.zero_grad(set_to_none=True)
        scores = net(x, seg, pos)
        if step == 1:
            pt_logits_s1 = scores.reshape(4096, 4, 4096)[:64].permute(1, 0, 2).detach().numpy().astype(np.float32)
            for k in range(4):
                ek = F.cross_entropy(scores[:, :, k, :].reshape(-1, 4096), y.reshape(-1))
                pt_exit_losses_s1.append(float(ek.detach()))
        obj = model_r3.loss(scores, y)
        pt_step_losses.append(float(obj.detach()))
        obj.backward()
        if step == 1:
            pt_grads_s1 = flatten_grads(net)
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        opt.step()
        print(f"[PT-R3] step {step} wloss={pt_step_losses[-1]:.8f} gnorm={gn:.6f}", flush=True)

    pt_params_s3 = flatten_params(net)

    cuda_meta = json.loads((tmp_dir / "cuda_parity.json").read_text())
    cuda_logits_s1 = np.fromfile(tmp_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, 64, 4096)
    cuda_grads_s1 = np.fromfile(tmp_dir / "cuda_grads_s1.bin", dtype=np.float32)
    cuda_params_s3 = np.fromfile(tmp_dir / "cuda_params_s3.bin", dtype=np.float32)

    exit_loss_diff = np.abs(np.array(pt_exit_losses_s1) - np.array(cuda_meta["exit_losses_s1"]))
    step_loss_diff = np.abs(np.array(pt_step_losses) - np.array(cuda_meta["step_losses"]))
    logits_diff = np.abs(pt_logits_s1 - cuda_logits_s1)
    grads_diff = np.abs(pt_grads_s1 - cuda_grads_s1)
    params_diff = np.abs(pt_params_s3 - cuda_params_s3)

    per_param = []
    step_emb_err = None
    off = 0
    for name, p in net.named_parameters():
        n = p.numel()
        g_max = float(grads_diff[off:off + n].max())
        w_max = float(params_diff[off:off + n].max())
        per_param.append((g_max, w_max, name))
        if name == "step_emb":
            step_emb_err = {"grad_max_err": g_max, "param_s3_max_err": w_max}
        off += n
    per_param.sort(reverse=True)

    report = {
        "seed": SEED,
        "params": n_params,
        "exit_weights": list(model_r3.EXIT_WEIGHTS),
        "tol": TOL,
        "causality_and_stream": causal_check,
        "pt_exit_losses_s1": pt_exit_losses_s1,
        "cuda_exit_losses_s1": cuda_meta["exit_losses_s1"],
        "max_abs_err_exit_loss_s1": float(exit_loss_diff.max()),
        "pt_step_losses": pt_step_losses,
        "cuda_step_losses": cuda_meta["step_losses"],
        "max_abs_err_step_loss_1to3": float(step_loss_diff.max()),
        "max_abs_err_logits_s1": float(logits_diff.max()),
        "max_abs_err_grads_s1": float(grads_diff.max()),
        "max_abs_err_params_s3": float(params_diff.max()),
        "step_emb_err": step_emb_err,
        "top5_grad_err_params": [{"name": n, "grad_max_err": g, "param_s3_max_err": w} for g, w, n in per_param[:5]],
        "pass": bool(
            causal_check["pass"]
            and exit_loss_diff.max() < TOL
            and step_loss_diff.max() < TOL
            and logits_diff.max() < TOL
            and grads_diff.max() < TOL
            and params_diff.max() < TOL
        ),
    }

    (WORKDIR / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(tmp_dir)

    print(json.dumps(report, indent=2))
    if not report["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
