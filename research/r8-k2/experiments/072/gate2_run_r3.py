#!/usr/bin/env python3
"""Formal Gate 2 evaluation (Consultation 072):
Selector D vs C (MoR) vs D_nodiff vs S_phys vs H vs Fixed Mix on frozen R3
(1 bottom + 2 shared true self-attention recursion x 1..4 + step_emb, exit_w=[0.10,0.15,0.25,0.50])
+ Full-dev (320 articles, 262,299 positions) TRUE CAUSAL VARIABLE-DEPTH KV CARRY-OVER verification.
Strict rules: 0 CCU, never touch sealed_test, clean up >100MB temp caches.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
MODEL_PT = WORKDIR / "model_r3_s4096_seed67.pt"
EXTRACT_BIN = WORKDIR / "extract_r3_p40"
TMP_CACHE = Path("/tmp/singul_gate2_r3_072_cache")

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r3  # noqa: E402

D_MODEL = model_r3.D
V_VOCAB = model_r3.V
H_MLP = 64
PARITY_TOL = 1e-4
SEED = 72


def cost_exact(lengths: np.ndarray, in_dim: int, hidden: int, needs_p1: bool) -> np.ndarray:
    return model_r3.cost_r3(lengths, in_dim=in_dim, hidden=hidden, needs_p1=needs_p1)


def export_model_bins(net: nn.Module, out_dir: Path):
    w_bin = out_dir / "r3_weights.bin"
    pe_bin = out_dir / "r3_pe.bin"
    flat_w = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])
    flat_w.tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_extract(w_bin: Path, pe_bin: Path, split_name: str, out_dir: Path):
    assert split_name in ("train_sel", "dev"), f"Forbidden split: {split_name}"
    out_pfx = out_dir / split_name
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    cmd = [
        str(EXTRACT_BIN),
        str(w_bin),
        str(pe_bin),
        str(ROOT_068 / "ranked" / split_name),
        str(out_pfx),
    ]
    print(f"[EXTRACT-R3] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    return out_pfx


def run_var_depth_eval(w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, out_dir: Path, tag: str) -> np.ndarray:
    """Run true causal variable-depth KV carry-over inference on full dev (320 articles) on P40."""
    depths_1idx = (depths_0idx.astype(np.uint8) + 1)
    assert depths_1idx.min() >= 1 and depths_1idx.max() <= 4
    d_bin = out_dir / f"depths_{tag}.u8"
    out_bin = out_dir / f"vd_losses_{tag}.f64"
    depths_1idx.tofile(d_bin)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    cmd = [
        str(EXTRACT_BIN),
        "--eval-var-depth",
        str(w_bin),
        str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(d_bin),
        str(out_bin),
    ]
    subprocess.run(cmd, env=env, check=True)
    losses = np.fromfile(out_bin, dtype=np.float64)
    assert len(losses) == len(depths_0idx)
    return losses


@torch.no_grad()
def verify_var_depth_parity(net: model_r3.R3, depths_0idx: np.ndarray, cuda_vd_losses: np.ndarray, n_docs: int = 10):
    """Verify CUDA --eval-var-depth against PyTorch model_r3.R3.forward_var_depth on first n_docs dev articles."""
    data, offsets = model_r3.read(ROOT_068 / "ranked", "dev")
    max_err = 0.0
    cursor = 0
    for doc in range(n_docs):
        start, end = int(offsets[doc]), int(offsets[doc + 1])
        for i in range(start, end, 512):
            width = min(512, end - i)
            x, y, s, pos = model_r3.batch(data, offsets, i, 1, width)
            d_chunk = torch.from_numpy(depths_0idx[cursor:cursor + width].astype(np.int64) + 1).unsqueeze(0)
            logits = net.forward_var_depth(x, s, pos, d_chunk)[0]  # (width, V)
            logp = logits.log_softmax(-1)
            pt_bits = (-logp.gather(1, y.reshape(width, 1)).squeeze(-1) / math.log(2)).double().numpy()
            err = float(np.abs(pt_bits - cuda_vd_losses[cursor:cursor + width]).max())
            max_err = max(max_err, err)
            cursor += width
    return {
        "n_docs_checked": n_docs,
        "positions_checked": cursor,
        "max_abs_err_bits": max_err,
        "pass": bool(max_err < PARITY_TOL),
    }


def load_extracted(out_pfx: Path, n_tok: int):
    h1 = np.fromfile(str(out_pfx) + "_h1.f16", dtype=np.float16).reshape(n_tok, D_MODEL)
    scalars = np.fromfile(str(out_pfx) + "_scalars.f32", dtype=np.float32).reshape(n_tok, 5)
    losses = np.fromfile(str(out_pfx) + "_losses.f64", dtype=np.float64).reshape(n_tok, 4)
    ent = np.fromfile(str(out_pfx) + "_ent.f64", dtype=np.float64)
    lens = np.fromfile(str(out_pfx) + "_lens.i32", dtype=np.int32)
    return h1, scalars, losses, ent, lens


@torch.no_grad()
def verify_extract_parity(net: model_r3.R3, split_name: str, extracted, n_docs: int = 10):
    """Verify CUDA extracted features & 4-exit losses against PyTorch model_r3.py."""
    assert split_name in ("train_sel", "dev")
    h1_f16, scalars, losses, ent, lens = extracted
    data, offsets = model_r3.read(ROOT_068 / "ranked", split_name)

    max_err = {
        "loss_bits": 0.0,
        "entropy_bits": 0.0,
        "max_p1": 0.0,
        "margin_p1": 0.0,
        "log1p_t": 0.0,
        "delta1": 0.0,
        "h1_vs_pt_f16": 0.0,
        "h1_vs_pt_f32": 0.0,
    }
    cursor = 0
    for doc in range(n_docs):
        start, end = int(offsets[doc]), int(offsets[doc + 1])
        for i in range(start, end, 512):
            width = min(512, end - i)
            x, y, s, pos = model_r3.batch(data, offsets, i, 1, width)
            scores_b, h1_b, h0_b = net(x, s, pos, inspect=True)
            scores = scores_b[0]
            h1_pt = h1_b[0]
            h0_pt = h0_b[0]

            logp = scores.log_softmax(-1)
            pt_loss = (-logp.gather(2, y.reshape(width, 1, 1).expand(-1, 4, 1)).squeeze(-1) / math.log(2)).double().numpy()
            p1 = logp[:, 0].exp()
            pt_ent = (-(p1 * logp[:, 0]).sum(-1) / math.log(2)).double().numpy()
            top2 = torch.topk(p1, 2, dim=-1).values
            pt_maxp = top2[:, 0].numpy()
            pt_margin = (top2[:, 0] - top2[:, 1]).numpy()
            pt_logt = np.log(1.0 + np.arange(1, width + 1, dtype=np.float32))
            pt_delta1 = (torch.linalg.norm(h1_pt - h0_pt, dim=-1) / (torch.linalg.norm(h1_pt, dim=-1) + 1e-6)).numpy()

            sl = slice(cursor, cursor + width)
            max_err["loss_bits"] = max(max_err["loss_bits"], float(np.abs(pt_loss - losses[sl]).max()))
            max_err["entropy_bits"] = max(max_err["entropy_bits"], float(np.abs(pt_ent - ent[sl]).max()))
            max_err["max_p1"] = max(max_err["max_p1"], float(np.abs(pt_maxp - scalars[sl, 1]).max()))
            max_err["margin_p1"] = max(max_err["margin_p1"], float(np.abs(pt_margin - scalars[sl, 2]).max()))
            max_err["log1p_t"] = max(max_err["log1p_t"], float(np.abs(pt_logt - scalars[sl, 3]).max()))
            max_err["delta1"] = max(max_err["delta1"], float(np.abs(pt_delta1 - scalars[sl, 4]).max()))

            h1_pt_np = h1_pt.numpy()
            h1_pt_f16 = h1_pt_np.astype(np.float16).astype(np.float32)
            h1_cu_f32 = h1_f16[sl].astype(np.float32)
            max_err["h1_vs_pt_f16"] = max(max_err["h1_vs_pt_f16"], float(np.abs(h1_pt_f16 - h1_cu_f32).max()))
            max_err["h1_vs_pt_f32"] = max(max_err["h1_vs_pt_f32"], float(np.abs(h1_pt_np - h1_cu_f32).max()))
            cursor += width

    passed = (
        max_err["loss_bits"] < PARITY_TOL
        and max_err["entropy_bits"] < PARITY_TOL
        and max_err["max_p1"] < PARITY_TOL
        and max_err["margin_p1"] < PARITY_TOL
        and max_err["log1p_t"] < PARITY_TOL
        and max_err["delta1"] < PARITY_TOL
    )
    return {
        "split": split_name,
        "n_docs_checked": n_docs,
        "positions_checked": cursor,
        "max_abs_err": max_err,
        "pass": bool(passed),
    }


def build_doc_and_prev(split_name: str):
    data_t, offsets_t = model_r3.read(ROOT_068 / "ranked", split_name)
    data_np = data_t.numpy()
    off_np = offsets_t.numpy()
    n_tok = len(data_np)
    doc_ids = np.empty(n_tok, dtype=np.int64)
    prev_tok = np.empty(n_tok, dtype=np.int64)
    for d_idx in range(len(off_np) - 1):
        s0, s1 = int(off_np[d_idx]), int(off_np[d_idx + 1])
        doc_ids[s0:s1] = d_idx
        prev_tok[s0] = 0
        if s1 > s0 + 1:
            prev_tok[s0 + 1:s1] = data_np[s0:s1 - 1]
    return doc_ids, prev_tok, off_np, data_np


class SelectorMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = H_MLP):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mu) / self.sd)

    def predict_gains(self, x: torch.Tensor) -> torch.Tensor:
        v = self.forward(x)
        return v - v[:, :1]


def build_feature_matrix(h1_f16: np.ndarray, scalars: np.ndarray, kind: str) -> np.ndarray:
    if kind == "H":
        return scalars[:, 0:1].astype(np.float32)
    if kind == "S_phys":
        return np.stack([scalars[:, 4], scalars[:, 0]], axis=1).astype(np.float32)
    if kind == "S_delta1":
        return scalars[:, 4:5].astype(np.float32)
    if kind == "h1_nolog":
        out = np.empty((len(h1_f16), D_MODEL + 2), dtype=np.float32)
        out[:, :D_MODEL] = h1_f16
        out[:, D_MODEL] = scalars[:, 3]
        out[:, D_MODEL + 1] = scalars[:, 4]
        return out
    if kind == "full":
        out = np.empty((len(h1_f16), D_MODEL + 5), dtype=np.float32)
        out[:, :D_MODEL] = h1_f16
        out[:, D_MODEL:] = scalars
        return out
    raise ValueError(kind)


def train_selector(
    arm_name: str,
    x_np: np.ndarray,
    gains_np: np.ndarray,
    costs_mflops_np: np.ndarray,
    pairs_np: np.ndarray | None,
    mor_price_ref: float,
    epochs: int = 8,
    batch_size: int = 4096,
    lr: float = 3e-3,
    seed: int = SEED,
):
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    n, in_dim = x_np.shape

    mlp = SelectorMLP(in_dim, H_MLP)
    x_t = torch.from_numpy(x_np)
    g_t = torch.from_numpy(gains_np)
    c_t = torch.from_numpy(costs_mflops_np)
    dc_t = c_t - c_t[:, :1]

    with torch.no_grad():
        mu = x_t.mean(0)
        sd = x_t.std(0).clamp_min(1e-5)
        mlp.mu.copy_(mu)
        mlp.sd.copy_(sd)

    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, n // batch_size)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    t0 = time.time()
    step = 0
    last_loss = 0.0
    c_penalties = torch.tensor(
        [0.0, 0.5 * mor_price_ref, mor_price_ref, 2.0 * mor_price_ref], dtype=torch.float32
    )

    if pairs_np is not None:
        pi_all = pairs_np[:, 0]
        pj_all = pairs_np[:, 1]
        n_pairs = len(pairs_np)
    else:
        pi_all = pj_all = None
        n_pairs = 0

    for ep in range(epochs):
        perm = np_rng.permutation(n)
        for b in range(steps_per_epoch):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            xb = x_t[idx]
            gb = g_t[idx]

            v = mlp(xb)
            if arm_name == "C":
                pen = c_penalties[step % len(c_penalties)]
                dcb = dc_t[idx]
                q = torch.softmax(v, dim=1)
                loss = (q * (-gb + pen * dcb)).sum(dim=1).mean()
            elif arm_name == "C_fixed2":
                dcb = dc_t[idx]
                q = torch.softmax(v, dim=1)
                loss = (q * (-gb + mor_price_ref * dcb)).sum(dim=1).mean()
            else:
                pred = v - v[:, :1]
                err = pred - gb
                loss = err[:, 1:].square().mean()
                if arm_name in ("D", "D_full"):
                    p_idx = np_rng.integers(0, n_pairs, size=batch_size)
                    i_idx = pi_all[p_idx]
                    j_idx = pj_all[p_idx]
                    vi = mlp.predict_gains(x_t[i_idx])
                    vj = mlp.predict_gains(x_t[j_idx])
                    diff_err = (vi - vj) - (g_t[i_idx] - g_t[j_idx])
                    loss = loss + diff_err[:, 1:].square().mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            last_loss = float(loss.detach())
            step += 1

    elapsed = time.time() - t0
    print(f"[TRAIN-SEL] {arm_name:10s} in_dim={in_dim:3d} steps={step} final_loss={last_loss:.6f} ({elapsed:.1f}s)", flush=True)
    mlp.eval()
    return mlp, {
        "in_dim": in_dim,
        "hidden": H_MLP,
        "epochs": epochs,
        "steps": step,
        "final_loss": last_loss,
        "train_sec": elapsed,
        "mor_price_ref": mor_price_ref,
    }


@torch.no_grad()
def infer_gains(mlp: SelectorMLP, x_np: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    n = len(x_np)
    out = np.empty((n, 4), dtype=np.float64)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(x_np[s:e])
        out[s:e] = mlp.predict_gains(xb).numpy().astype(np.float64)
    return out


def compute_article_stats_pos(pos_bits: np.ndarray, offsets: np.ndarray, byte_lens: np.ndarray):
    n_docs = len(offsets) - 1
    art_bits = np.empty(n_docs, dtype=np.float64)
    art_bytes = np.empty(n_docs, dtype=np.float64)
    for d in range(n_docs):
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        art_bits[d] = pos_bits[s0:s1].sum()
        art_bytes[d] = byte_lens[s0:s1].sum()
    return art_bits, art_bytes


def compute_article_stats(losses: np.ndarray, depths: np.ndarray, offsets: np.ndarray, byte_lens: np.ndarray):
    rows = np.arange(len(losses))
    return compute_article_stats_pos(losses[rows, depths], offsets, byte_lens)


def compute_article_stats_fixed(losses: np.ndarray, fixed_tuple, offsets: np.ndarray, byte_lens: np.ndarray):
    _, k1, k2, w = fixed_tuple
    pos_bits = (1.0 - w) * losses[:, k1 - 1] + w * losses[:, k2 - 1]
    return compute_article_stats_pos(pos_bits, offsets, byte_lens)


def cluster_bootstrap_ci(
    art_bits_ref: np.ndarray,
    art_bits_cmp: np.ndarray,
    art_bytes: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261215,
):
    rng = np.random.default_rng(seed)
    n_docs = len(art_bytes)
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    b_ref = art_bits_ref[idx].sum(axis=1)
    b_cmp = art_bits_cmp[idx].sum(axis=1)
    tot_b = art_bytes[idx].sum(axis=1)
    diff_bpb = (b_cmp - b_ref) / tot_b
    point = float((art_bits_cmp.sum() - art_bits_ref.sum()) / art_bytes.sum())
    lo, hi = np.percentile(diff_bpb, [2.5, 97.5])
    rel_pct = 100.0 * (b_cmp - b_ref) / b_cmp
    r_lo, r_hi = np.percentile(rel_pct, [2.5, 97.5])
    return {
        "diff_bpb_point": point,
        "diff_bpb_ci95": [float(lo), float(hi)],
        "rel_pct_point": float(100.0 * (art_bits_cmp.sum() - art_bits_ref.sum()) / art_bits_cmp.sum()),
        "rel_pct_ci95": [float(r_lo), float(r_hi)],
        "significant_win": bool(lo > 0.0),
        "significant_loss": bool(hi < 0.0),
        "crosses_zero": bool(lo <= 0.0 <= hi),
    }


def evaluate_all(
    net: model_r3.R3,
    w_bin: Path,
    pe_bin: Path,
    tmp_dir: Path,
    dev_extracted,
    arm_preds: dict,
    arm_meta: dict,
    dev_doc_ids: np.ndarray,
    dev_prev_tok: np.ndarray,
    dev_offsets: np.ndarray,
    dev_tokens: np.ndarray,
    tok: Tokenizer,
    nb: int,
):
    _, dev_scalars, dev_losses, dev_ent, dev_lens = dev_extracted
    n_tok = len(dev_losses)
    rows = np.arange(n_tok)
    true_gains = dev_losses[:, :1] - dev_losses

    seq = gates.raw_bytes(tok)
    byte_lens = np.array([len(seq[v]) for v in dev_tokens], dtype=np.float64)
    assert int(byte_lens.sum()) == nb, f"Byte count mismatch: {int(byte_lens.sum())} != {nb}"
    classes = np.array([0 if not b else 1 if b[0] < 128 else 2 if b[0] < 192 else 3 for b in seq])

    edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
    bins = np.searchsorted(edges, dev_ent)
    pairs = gates.match(dev_ent, dev_lens, dev_doc_ids, classes[dev_prev_tok], edges)
    pair_bins = bins[pairs[:, 0]]

    c_fixed = cost_exact(dev_lens, 0, 0, False)
    budgets = {}
    saved_depths = {}
    art_bits_fixed_map = {}
    art_bytes_ref = None

    for k_b in (1.5, 2.0, 2.5):
        b_key = f"{k_b:.1f}"
        budget_flops = float((c_fixed[:, 0] + (k_b - 1.0) * (c_fixed[:, 1] - c_fixed[:, 0])).sum())
        fixed_tup = gates.mix(dev_losses, c_fixed, budget_flops)
        fixed_bits = float(fixed_tup[0])
        fixed_bpb = fixed_bits / nb
        lower_bits, oracle_price = gates.bound(dev_losses, c_fixed, budget_flops)
        lower_bpb = lower_bits / nb
        oracle_room_pct = 100.0 * (1.0 - lower_bits / fixed_bits)
        oracle_depths = np.argmin(dev_losses + oracle_price * c_fixed, axis=1)

        arm_results = {}
        art_bits_map = {}
        art_bits_fixed, art_bytes = compute_article_stats_fixed(dev_losses, fixed_tup, dev_offsets, byte_lens)
        art_bits_map["fixed"] = art_bits_fixed
        art_bits_fixed_map[b_key] = art_bits_fixed
        art_bytes_ref = art_bytes
        saved_depths[b_key] = {"oracle": oracle_depths}

        for arm_name, g_hat in arm_preds.items():
            meta = arm_meta[arm_name]
            ca = cost_exact(dev_lens, meta["in_dim"], meta["hidden"], meta["needs_p1"])
            price, depths, actual_flops = gates.choose(g_hat, ca, budget_flops, equalize=True)
            saved_depths[b_key][arm_name] = depths
            bits = float(dev_losses[rows, depths].sum())
            bpb = bits / nb
            ppl = float(2.0 ** (bits / n_tok))
            rel_imp_pct = 100.0 * (1.0 - bpb / fixed_bpb)
            recovery_pct = 100.0 * (fixed_bpb - bpb) / (fixed_bpb - lower_bpb)
            counts = np.bincount(depths, minlength=4)
            ratios = (counts / n_tok).tolist()
            flops_ratio = float(actual_flops / budget_flops)
            matched = bool(abs(flops_ratio - 1.0) <= 0.01)

            swap_bits = float(gates.paired(dev_losses, depths, pairs))
            changed_pairs = int((depths[pairs[:, 0]] != depths[pairs[:, 1]]).sum())
            band_swaps = []
            for b in range(10):
                bp = pairs[pair_bins == b]
                bs = float(gates.paired(dev_losses, depths, bp)) if len(bp) > 0 else 0.0
                bc = int((depths[bp[:, 0]] != depths[bp[:, 1]]).sum()) if len(bp) > 0 else 0
                band_swaps.append({"band": b + 1, "swap_bits": bs, "changed_pairs": bc, "positive": bool(bs > 0.0)})

            art_bits, _ = compute_article_stats(dev_losses, depths, dev_offsets, byte_lens)
            art_bits_map[arm_name] = art_bits

            arm_results[arm_name] = {
                "bpb": bpb,
                "ppl": ppl,
                "rel_improvement_vs_fixed_pct": rel_imp_pct,
                "oracle_recovery_pct": recovery_pct,
                "depth_counts": counts.tolist(),
                "depth_ratios": ratios,
                "price": float(price),
                "actual_flops": float(actual_flops),
                "flops_ratio": flops_ratio,
                "budget_matched_1pct": matched,
                "swap_bits": swap_bits,
                "swap_bpb": float(swap_bits / nb),
                "changed_pairs": changed_pairs,
                "positive_bands": int(sum(1 for x in band_swaps if x["positive"])),
                "band_swaps": band_swaps,
            }

        boot_ci = {}
        for cmp_name in ("fixed", "C", "C_fixed2", "H_mlp", "H_mono_pos", "H_mono_neg", "H_mlp_free", "S_phys", "S_delta1", "D_nodiff", "D_full", "D_full_free"):
            if cmp_name in art_bits_map:
                boot_ci[f"D_vs_{cmp_name}"] = cluster_bootstrap_ci(
                    art_bits_map["D"], art_bits_map[cmp_name], art_bytes, n_boot=1000
                )

        budgets[b_key] = {
            "budget_flops": budget_flops,
            "fixed_mix": {
                "bpb": fixed_bpb,
                "ppl": float(2.0 ** (fixed_bits / n_tok)),
                "mix_spec": list(fixed_tup),
            },
            "oracle": {
                "bpb": lower_bpb,
                "room_pct": oracle_room_pct,
                "depth_counts": np.bincount(oracle_depths, minlength=4).tolist(),
                "swap_bits": float(gates.paired(dev_losses, oracle_depths, pairs)),
            },
            "arms": arm_results,
            "bootstrap_ci95_D_vs": boot_ci,
        }

    # --- TRUE CAUSAL VARIABLE-DEPTH KV CARRY-OVER EVALUATION ON FULL DEV (320 ARTICLES) ---
    kv_carryover = {}
    vd_parity_checked = None
    eval_plan = [
        ("2.0", "D"),
        ("2.0", "D_nodiff"),
        ("2.0", "D_full"),
        ("2.0", "C"),
        ("2.0", "H_mlp"),
        ("2.0", "oracle"),
        ("1.5", "D"),
        ("1.5", "D_nodiff"),
        ("2.5", "D"),
        ("2.5", "D_nodiff"),
    ]
    for b_key, arm_name in eval_plan:
        depths = saved_depths[b_key][arm_name]
        tag = f"{b_key.replace('.', '_')}_{arm_name}"
        vd_losses = run_var_depth_eval(w_bin, pe_bin, depths, tmp_dir, tag)
        if vd_parity_checked is None and b_key == "2.0" and arm_name == "D":
            vd_parity_checked = verify_var_depth_parity(net, depths, vd_losses, n_docs=10)
            print("[PARITY-R3] var_depth KV carry-over:", json.dumps(vd_parity_checked), flush=True)
            if not vd_parity_checked["pass"]:
                raise RuntimeError(f"var_depth parity FAILED: {vd_parity_checked}")

        vd_bits = float(vd_losses.sum())
        vd_bpb = vd_bits / nb
        vd_ppl = float(2.0 ** (vd_bits / n_tok))
        fixed_bpb = budgets[b_key]["fixed_mix"]["bpb"]
        if arm_name == "oracle":
            indep_bpb = budgets[b_key]["oracle"]["bpb"]
        else:
            indep_bpb = budgets[b_key]["arms"][arm_name]["bpb"]
        delta_bpb = vd_bpb - indep_bpb
        vd_rel_vs_fixed = 100.0 * (1.0 - vd_bpb / fixed_bpb)
        art_bits_vd, _ = compute_article_stats_pos(vd_losses, dev_offsets, byte_lens)
        ci_vs_fixed = cluster_bootstrap_ci(art_bits_vd, art_bits_fixed_map[b_key], art_bytes_ref, n_boot=1000)

        kv_carryover.setdefault(b_key, {})[arm_name] = {
            "indep_bpb": indep_bpb,
            "carryover_bpb": vd_bpb,
            "carryover_ppl": vd_ppl,
            "delta_bpb_carryover_minus_indep": delta_bpb,
            "delta_pct_vs_indep": 100.0 * delta_bpb / indep_bpb,
            "carryover_rel_vs_fixed_pct": vd_rel_vs_fixed,
            "bootstrap_ci95_vs_fixed": ci_vs_fixed,
        }

    diagnostics = {}
    pi, pj = pairs[:, 0], pairs[:, 1]
    for arm_name, g_hat in arm_preds.items():
        if arm_name.startswith("H_mono"):
            continue
        per_k = {}
        for k in (1, 2, 3):
            yt = true_gains[:, k]
            yp = g_hat[:, k]
            corr = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
            mse = float(np.mean((yt - yp) ** 2))
            var = float(np.var(yt))
            r2 = float(1.0 - mse / var) if var > 0 else 0.0
            dt = yt[pi] - yt[pj]
            dp = yp[pi] - yp[pj]
            p_corr = float(np.corrcoef(dt, dp)[0, 1]) if np.std(dp) > 1e-12 else 0.0
            p_acc = float(np.mean((dt * dp) > 0))
            per_k[f"g{k+1}"] = {
                "pearson_r": corr,
                "r2": r2,
                "rmse_bits": float(math.sqrt(mse)),
                "pair_diff_r": p_corr,
                "pair_sign_acc": p_acc,
            }
        diagnostics[arm_name] = per_k

    b2 = budgets["2.0"]
    d2 = b2["arms"]["D"]
    c_best_name = "C" if b2["arms"]["C"]["bpb"] <= b2["arms"]["C_fixed2"]["bpb"] else "C_fixed2"
    h_best_name = min(("H_mlp", "H_mono_pos", "H_mono_neg"), key=lambda nm: b2["arms"][nm]["bpb"])
    ci_fixed = b2["bootstrap_ci95_D_vs"]["D_vs_fixed"]
    ci_c = b2["bootstrap_ci95_D_vs"][f"D_vs_{c_best_name}"]
    ci_h = b2["bootstrap_ci95_D_vs"][f"D_vs_{h_best_name}"]

    beats_all_sig = bool(ci_fixed["significant_win"] and ci_c["significant_win"] and ci_h["significant_win"])
    swap_pos = bool(d2["swap_bits"] > 0.0)
    if beats_all_sig and swap_pos and d2["rel_improvement_vs_fixed_pct"] >= 1.0:
        verdict = "GATE2_FULL_PASS"
    elif beats_all_sig and swap_pos:
        verdict = "GATE2_PARTIAL_SIGNAL"
    else:
        verdict = "GATE2_NO_WIN"

    return {
        "verdict": verdict,
        "model": "R3 (1 bottom + 2 shared true self-attn recursion x 1..4 + step_emb, exit_w=[0.10,0.15,0.25,0.50])",
        "strongest_C_at_2_0": c_best_name,
        "strongest_H_at_2_0": h_best_name,
        "dev_tokens": n_tok,
        "dev_bytes": nb,
        "dev_articles": int(len(dev_offsets) - 1),
        "dev_pairs_same_H": int(len(pairs)),
        "budgets": budgets,
        "kv_carryover_full_dev": kv_carryover,
        "parity_var_depth_kv_carryover": vd_parity_checked,
        "prediction_diagnostics": diagnostics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "replay"], default="full")
    args = parser.parse_args()

    torch.set_num_threads(8)
    summary = json.loads((ROOT_068 / "ranked" / "summary.json").read_text())
    n_train = int(summary["splits"]["train_sel"]["tokens"])
    n_dev = int(summary["splits"]["dev"]["tokens"])
    nb_dev = int(summary["splits"]["dev"]["bytes"])

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    seq = gates.raw_bytes(tok)
    classes = np.array([0 if not b else 1 if b[0] < 128 else 2 if b[0] < 192 else 3 for b in seq])

    if TMP_CACHE.exists():
        shutil.rmtree(TMP_CACHE)
    TMP_CACHE.mkdir(parents=True)

    try:
        net = model_r3.R3().float().eval()
        net.load_state_dict(torch.load(MODEL_PT, weights_only=True, map_location="cpu"))
        w_bin, pe_bin = export_model_bins(net, TMP_CACHE)

        dev_pfx = run_extract(w_bin, pe_bin, "dev", TMP_CACHE)
        dev_ext = load_extracted(dev_pfx, n_dev)
        parity_dev = verify_extract_parity(net, "dev", dev_ext, n_docs=10)
        print("[PARITY-R3] dev:", json.dumps(parity_dev), flush=True)
        if not parity_dev["pass"]:
            raise RuntimeError(f"Dev parity FAILED: {parity_dev}")

        ckpt_path = WORKDIR / "selectors_r3_072.pt"
        train_meta = {}
        parity_train = None

        arm_configs = {
            "H_mlp":       {"feat": "H",        "in_dim": 1,           "hidden": H_MLP, "needs_p1": True},
            "H_mlp_free":  {"feat": "H",        "in_dim": 1,           "hidden": H_MLP, "needs_p1": False},
            "H_mono_pos":  {"feat": "H",        "in_dim": 1,           "hidden": 0,     "needs_p1": True},
            "H_mono_neg":  {"feat": "H",        "in_dim": 1,           "hidden": 0,     "needs_p1": True},
            "S_phys":      {"feat": "S_phys",   "in_dim": 2,           "hidden": H_MLP, "needs_p1": True},
            "S_delta1":    {"feat": "S_delta1", "in_dim": 1,           "hidden": H_MLP, "needs_p1": False},
            "C":           {"feat": "h1_nolog", "in_dim": D_MODEL + 2, "hidden": H_MLP, "needs_p1": False},
            "C_fixed2":    {"feat": "h1_nolog", "in_dim": D_MODEL + 2, "hidden": H_MLP, "needs_p1": False},
            "D_nodiff":    {"feat": "h1_nolog", "in_dim": D_MODEL + 2, "hidden": H_MLP, "needs_p1": False},
            "D":           {"feat": "h1_nolog", "in_dim": D_MODEL + 2, "hidden": H_MLP, "needs_p1": False},
            "D_full":      {"feat": "full",     "in_dim": D_MODEL + 5, "hidden": H_MLP, "needs_p1": True},
            "D_full_free": {"feat": "full",     "in_dim": D_MODEL + 5, "hidden": H_MLP, "needs_p1": False},
        }

        learned_arms = ("H_mlp", "S_phys", "S_delta1", "C", "C_fixed2", "D_nodiff", "D", "D_full")
        models = {}

        if args.mode == "full":
            tr_pfx = run_extract(w_bin, pe_bin, "train_sel", TMP_CACHE)
            tr_ext = load_extracted(tr_pfx, n_train)
            parity_train = verify_extract_parity(net, "train_sel", tr_ext, n_docs=5)
            print("[PARITY-R3] train_sel:", json.dumps(parity_train), flush=True)
            if not parity_train["pass"]:
                raise RuntimeError(f"train_sel parity FAILED: {parity_train}")

            tr_h1, tr_scalars, tr_losses, tr_ent, tr_lens = tr_ext
            tr_gains = (tr_losses[:, :1] - tr_losses).astype(np.float32)

            c_tr_fixed = cost_exact(tr_lens, 0, 0, False)
            tr_budget2 = float((c_tr_fixed[:, 0] + 1.0 * (c_tr_fixed[:, 1] - c_tr_fixed[:, 0])).sum())
            _, tr_oracle_price_per_flop = gates.bound(tr_losses, c_tr_fixed, tr_budget2)
            mor_price_ref = float(tr_oracle_price_per_flop * 1e6)
            print(f"[CALIB] train_sel 2.0x oracle price = {mor_price_ref:.6f} bits/MFLOP", flush=True)

            tr_doc_ids, tr_prev_tok, _, _ = build_doc_and_prev("train_sel")
            edges_tr = np.quantile(tr_ent, np.arange(1, 10) / 10.0)
            pairs_tr = gates.match(tr_ent, tr_lens, tr_doc_ids, classes[tr_prev_tok], edges_tr)
            print(f"[PAIRS] train_sel same-H matched pairs: {len(pairs_tr)}", flush=True)

            feat_cache = {}
            for arm_name in learned_arms:
                cfg = arm_configs[arm_name]
                fk = cfg["feat"]
                if fk not in feat_cache:
                    feat_cache[fk] = build_feature_matrix(tr_h1, tr_scalars, fk)
                c_mflops = (cost_exact(tr_lens, cfg["in_dim"], cfg["hidden"], cfg["needs_p1"]) / 1e6).astype(np.float32)
                mlp, meta = train_selector(
                    arm_name,
                    feat_cache[fk],
                    tr_gains,
                    c_mflops,
                    pairs_tr if arm_name in ("D", "D_full") else None,
                    mor_price_ref=mor_price_ref,
                    epochs=8,
                    batch_size=4096,
                    lr=3e-3,
                    seed=SEED,
                )
                models[arm_name] = mlp
                train_meta[arm_name] = meta
            feat_cache.clear()

            save_bundle = {
                "models": {k: m.state_dict() for k, m in models.items()},
                "train_meta": train_meta,
                "train_sel_pairs": int(len(pairs_tr)),
                "parity_train": parity_train,
                "mor_price_ref": mor_price_ref,
            }
            torch.save(save_bundle, ckpt_path)
            print(f"[SAVE] Saved selector weights to {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)", flush=True)
        else:
            bundle = torch.load(ckpt_path, weights_only=False, map_location="cpu")
            train_meta = bundle["train_meta"]
            parity_train = bundle["parity_train"]
            for arm_name in learned_arms:
                cfg = arm_configs[arm_name]
                m = SelectorMLP(cfg["in_dim"], cfg["hidden"])
                m.load_state_dict(bundle["models"][arm_name])
                m.eval()
                models[arm_name] = m

        dev_h1, dev_scalars, _, _, _ = dev_ext
        dev_feat_cache = {}
        arm_preds = {}
        for arm_name, cfg in arm_configs.items():
            fk = cfg["feat"]
            if fk not in dev_feat_cache:
                dev_feat_cache[fk] = build_feature_matrix(dev_h1, dev_scalars, fk)
            if arm_name == "H_mono_pos":
                h_col = dev_scalars[:, 0].astype(np.float64)
                k_step = np.arange(4, dtype=np.float64)[None, :]
                arm_preds[arm_name] = h_col[:, None] * k_step
            elif arm_name == "H_mono_neg":
                h_col = dev_scalars[:, 0].astype(np.float64)
                k_step = np.arange(4, dtype=np.float64)[None, :]
                arm_preds[arm_name] = -h_col[:, None] * k_step
            elif arm_name == "H_mlp_free":
                arm_preds[arm_name] = arm_preds["H_mlp"]
            elif arm_name == "D_full_free":
                arm_preds[arm_name] = arm_preds["D_full"]
            else:
                arm_preds[arm_name] = infer_gains(models[arm_name], dev_feat_cache[fk])

        dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens = build_doc_and_prev("dev")
        report = evaluate_all(
            net, w_bin, pe_bin, TMP_CACHE,
            dev_ext, arm_preds, arm_configs,
            dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, tok, nb_dev
        )
        report["parity_dev"] = parity_dev
        report["parity_train_sel"] = parity_train
        report["train_meta"] = train_meta

        out_json = WORKDIR / "gate2_report.json"
        if args.mode == "replay":
            if not out_json.exists():
                raise RuntimeError("Replay mode requires existing gate2_report.json")
            saved = json.loads(out_json.read_text())
            assert saved["verdict"] == report["verdict"], f"Verdict mismatch: {saved['verdict']} vs {report['verdict']}"
            max_bpb_diff = 0.0
            for bk in ("1.5", "2.0", "2.5"):
                for arm_name in report["budgets"][bk]["arms"]:
                    d = abs(saved["budgets"][bk]["arms"][arm_name]["bpb"] - report["budgets"][bk]["arms"][arm_name]["bpb"])
                    max_bpb_diff = max(max_bpb_diff, d)
            max_kv_diff = 0.0
            for bk, arms_dict in report["kv_carryover_full_dev"].items():
                for arm_name, val in arms_dict.items():
                    d = abs(saved["kv_carryover_full_dev"][bk][arm_name]["carryover_bpb"] - val["carryover_bpb"])
                    max_kv_diff = max(max_kv_diff, d)
            print(f"[REPLAY-R3] Verdict={report['verdict']} max_bpb_diff={max_bpb_diff:.3e} max_kv_diff={max_kv_diff:.3e}", flush=True)
            assert max_bpb_diff < 1e-9 and max_kv_diff < 1e-9, f"Replay drift detected: {max_bpb_diff}, {max_kv_diff}"
            print("[REPLAY-R3] EXACT MATCH VERIFIED (exit 0)", flush=True)
        else:
            out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(f"\n=== GATE 2 (R3) VERDICT: {report['verdict']} ===", flush=True)
            for bk in ("1.5", "2.0", "2.5"):
                b = report["budgets"][bk]
                print(f"\n[Budget {bk}x] fixed={b['fixed_mix']['bpb']:.6f} oracle={b['oracle']['bpb']:.6f} (room={b['oracle']['room_pct']:.4f}%)", flush=True)
                for nm in ("H_mlp", "H_mono_pos", "H_mono_neg", "H_mlp_free", "S_phys", "S_delta1", "C", "C_fixed2", "D_nodiff", "D", "D_full", "D_full_free"):
                    r = b["arms"][nm]
                    print(
                        f"  {nm:11s}: bpb={r['bpb']:.6f} rel={r['rel_improvement_vs_fixed_pct']:+.4f}% "
                        f"rec={r['oracle_recovery_pct']:+6.2f}% flops={r['flops_ratio']:.4f} "
                        f"swap={r['swap_bits']:+8.1f}b ({r['positive_bands']}/10) "
                        f"d={[round(x, 3) for x in r['depth_ratios']]}",
                        flush=True,
                    )
            print("\n[Main 2.0x Bootstrap 95% CI (D vs comparator, positive = D wins)]", flush=True)
            for k, v in report["budgets"]["2.0"]["bootstrap_ci95_D_vs"].items():
                print(
                    f"  {k:16s}: diff={v['diff_bpb_point']:+.6f} CI=[{v['diff_bpb_ci95'][0]:+.6f}, {v['diff_bpb_ci95'][1]:+.6f}] "
                    f"rel={v['rel_pct_point']:+.4f}% sig_win={v['significant_win']}",
                    flush=True,
                )
            print("\n[Full-Dev True Causal Variable-Depth KV Carry-Over Verification (320 articles)]", flush=True)
            for bk, arms_dict in report["kv_carryover_full_dev"].items():
                for arm_name, v in arms_dict.items():
                    ci = v["bootstrap_ci95_vs_fixed"]
                    print(
                        f"  [{bk}x] {arm_name:8s}: indep={v['indep_bpb']:.6f} -> carryover={v['carryover_bpb']:.6f} "
                        f"(delta={v['delta_bpb_carryover_minus_indep']:+.6f} bpb / {v['delta_pct_vs_indep']:+.4f}%) "
                        f"rel_vs_fixed={v['carryover_rel_vs_fixed_pct']:+.4f}% sig_win_vs_fixed={ci['significant_win']}",
                        flush=True,
                    )
    finally:
        if TMP_CACHE.exists():
            shutil.rmtree(TMP_CACHE)
            print(f"[CLEANUP] Removed temporary cache {TMP_CACHE}", flush=True)


if __name__ == "__main__":
    main()
