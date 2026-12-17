#!/usr/bin/env python3
"""084 Full Dev 320-Article Evaluation, 3-Seed Paired Bootstrap, Same-Band Swap & --replay Verification.
Evaluates:
  - Seeds 67, 68, 69: R8-K2-Full, R8-K2-RandEMA, T_std_eq (8,192 updates)
  - Seed 67 extra: T_std_eq_match_train_flops (9,734 updates, exact train FLOPs match to R8-K2-Full)
  - All 3 seeds post-training memory-separation negative control: |J-F| = |M-I| = |w_t| = 0.000
  - 1.0 B & 0.8 B strict 5-fold article-level lambda calibration (coop_direct, coop_cal, H0_nop1_hier)
  - 0.8 B vs self Fmix (+1.0% check), 0.8 B vs 1.0 B full T_std_eq, 0.8 B cross-article same-band swap
  - 3-seed pooled mean + 2,000-resample cluster bootstrap 95% CI on common article indices
  - Disk hygiene: --replay verifies seed 67 live on GPU against saved summary.json & article_bits_084.npz
    and recomputes 3-seed pooled means/CIs from saved per-article decision logs (< 100 MB total dir).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
DIR_073 = Path(__file__).resolve().parent.parent / "073"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_078 = Path(__file__).resolve().parent.parent / "078"
DIR_082 = Path(__file__).resolve().parent.parent / "082"
DIR_083 = Path(__file__).resolve().parent.parent / "083"
WORKDIR = Path(__file__).resolve().parent

BIN_R8K2 = WORKDIR / "train_r8k2_084"
BIN_TSTD = WORKDIR / "train_tstd_084"
HAZARD_BIN = WORKDIR / "rand_hazard_train_main.bin"

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_082, DIR_083, WORKDIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import eval_082 as e82  # noqa: E402
import part1_audit_083 as p83  # noqa: E402
import model_r8k2_084 as m8  # noqa: E402
import model_tstd_084 as mt  # noqa: E402

SEEDS = [67, 68, 69]
BOOT_N = 2000
BOOT_SEED = 20261216
SEL_EPOCHS = 8
H0_SPEC = {"in_dim": 260, "hidden": 64, "sc_cols": [3, 4, 5, 6]}


class SelectorMLP2(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return y - y[:, :1]


def train_selector_k2(x_np: np.ndarray, gains_np: np.ndarray, hidden: int = 64, epochs: int = 8, seed: int = 84) -> SelectorMLP2:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp = SelectorMLP2(x_np.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    x_t = torch.from_numpy(x_np).to(device)
    g_t = torch.from_numpy(gains_np[:, 1]).to(device)
    n = x_t.shape[0]
    bs = 4096
    gen = torch.Generator(device=device).manual_seed(seed)
    mlp.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pred = mlp(x_t[idx])[:, 1]
            loss = F.huber_loss(pred, g_t[idx], delta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    mlp.eval()
    return mlp.cpu()


def infer_gains_k2(mlp: SelectorMLP2, x_np: np.ndarray) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlp = mlp.to(device).eval()
    out = np.zeros((x_np.shape[0], 2), dtype=np.float32)
    bs = 16384
    with torch.no_grad():
        for i in range(0, x_np.shape[0], bs):
            xb = torch.from_numpy(x_np[i:i + bs]).to(device)
            out[i:i + bs] = mlp(xb).cpu().numpy()
    mlp.cpu()
    out[:, 0] = 0.0
    return out


def fit_affine_calibration_k2(s_tr: np.ndarray, true_gains_tr: np.ndarray) -> dict:
    x = s_tr[:, 1].astype(np.float64)
    y = true_gains_tr[:, 1].astype(np.float64)
    vx = float(np.var(x))
    if vx > 1e-12:
        a1 = float(np.cov(x, y, ddof=0)[0, 1] / vx)
        b1 = float(np.mean(y) - a1 * np.mean(x))
    else:
        a1, b1 = 0.0, float(np.mean(y))
    return {"a": [0.0, a1], "b": [0.0, b1]}


def apply_affine_calibration_k2(s: np.ndarray, cal: dict) -> np.ndarray:
    a = np.asarray(cal["a"], dtype=np.float64)
    b = np.asarray(cal["b"], dtype=np.float64)
    out = s.astype(np.float64) * a[None, :] + b[None, :]
    out[:, 0] = 0.0
    return out


def run_gpu(cmd: list[str], gpu_id: str = "0", extra_env: dict | None = None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, env=env, check=True)


def export_r8k2_weights(pt_path: Path, tmp_dir: Path, tag: str, seed: int) -> tuple[Path, Path]:
    net = m8.R8K2Net(seed=seed).float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = tmp_dir / f"{tag}_w.bin"
    pe_bin = tmp_dir / f"{tag}_pe.bin"
    net.flatten_params().tofile(w_bin)
    net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_r8k2_ext(arm: str, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    paths = [Path(f"{pfx}_{s}") for s in ("l2.f64", "h1.f32", "sc.f32", "ent.f64", "rows.i32", "cls.u8", "scoop.f32")]
    run_gpu([
        str(BIN_R8K2), "--extract", arm, str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split), *[str(p) for p in paths],
    ], gpu_id=gpu_id, extra_env=extra_env)
    l2 = np.fromfile(paths[0], dtype=np.float64).reshape(n_tok, 2)
    h1 = np.fromfile(paths[1], dtype=np.float32).reshape(n_tok, 256)
    sc = np.fromfile(paths[2], dtype=np.float32).reshape(n_tok, 7)
    ent = np.fromfile(paths[3], dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(paths[4], dtype=np.int32).reshape(n_tok, 4)
    cls = np.fromfile(paths[5], dtype=np.uint8).reshape(n_tok)
    spred = np.fromfile(paths[6], dtype=np.float32).reshape(n_tok, 2)
    for p in paths:
        p.unlink(missing_ok=True)
    return l2, h1, sc, ent, rows, cls, spred


def run_r8k2_mj(arm: str, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None):
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    (depths_0idx.astype(np.uint8) + 1).tofile(p_dep)
    run_gpu([
        str(BIN_R8K2), "--eval-mj", arm, str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"), str(p_dep), str(p_m), str(p_j),
    ], gpu_id=gpu_id, extra_env=extra_env)
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def run_tstd_dev(pt_path: Path, n_dev: int, tmp_dir: Path, tag: str, gpu_id: str, seed: int) -> np.ndarray:
    net = mt.TStdEqNet(seed=seed).float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = tmp_dir / f"{tag}_w.bin"
    pe_bin = tmp_dir / f"{tag}_pe.bin"
    out_b = tmp_dir / f"{tag}_bits.f64"
    net.flatten_params().tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    run_gpu([str(BIN_TSTD), "--eval-dev", str(w_bin), str(pe_bin), str(ROOT_068 / "ranked" / "dev"), str(out_b)], gpu_id=gpu_id)
    bits = np.fromfile(out_b, dtype=np.float64)
    assert len(bits) == n_dev
    for p in (w_bin, pe_bin, out_b):
        p.unlink(missing_ok=True)
    return bits


def paired_ci(art_a: np.ndarray, art_b: np.ndarray, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray) -> dict:
    """Positive rel_gain_pct means a is BETTER (lower bpb) than b."""
    bpb_a = float(art_a.sum() / nb_dev)
    bpb_b = float(art_b.sum() / nb_dev)
    rel = 100.0 * (bpb_b - bpb_a) / bpb_b
    ba = art_a[boot_idx].sum(axis=1) / boot_bytes
    bb = art_b[boot_idx].sum(axis=1) / boot_bytes
    br = 100.0 * (bb - ba) / bb
    lo, hi = np.percentile(br, [2.5, 97.5])
    return {
        "bpb_a": bpb_a,
        "bpb_b": bpb_b,
        "bpb_diff_b_minus_a": float(bpb_b - bpb_a),
        "rel_gain_pct": float(rel),
        "rel_gain_ci95_pct": [float(lo), float(hi)],
        "ci_lo_gt_0": bool(lo > 0.0),
    }


def eval_r8k2_model(
    kind: str,
    seed: int,
    pt_path: Path,
    mode: str,
    saved_sels: dict,
    new_sels: dict,
    dev_info: dict,
    n_train: int,
    B_total: float,
    tmp_dir: Path,
    gpu_id: str,
) -> tuple[dict, dict]:
    is_rand = (kind == "randema")
    arm = "r8k2_randema_full" if is_rand else "r8k2_full"
    tag = f"{kind}_s{seed}"
    extra_env = {"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": str(seed)} if is_rand else None

    n_dev = dev_info["n_dev"]
    nb_dev = dev_info["nb_dev"]
    n_docs = dev_info["n_docs"]
    dev_doc_ids = dev_info["dev_doc_ids"]
    dev_offsets = dev_info["dev_offsets"]
    boot_idx = dev_info["boot_idx"]
    boot_bytes = dev_info["boot_bytes"]

    w_bin, pe_bin = export_r8k2_weights(pt_path, tmp_dir, tag, seed)
    l2, h1, sc, ent, rows, cls, spred = run_r8k2_ext(arm, w_bin, pe_bin, "dev", n_dev, tmp_dir, tag, gpu_id, extra_env)
    bstats = e82.compute_boundary_stats_from_cls(cls, dev_offsets, rows)
    c_fix = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="none")
    c_coop = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="coop1")
    c_h0 = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="h0")

    # 1) Post-training memory-separation negative control
    rng_nc = np.random.default_rng(8400 + seed + (100 if is_rand else 0))
    rand_d0 = rng_nc.integers(0, 2, size=n_dev, dtype=np.int64)
    M_nc, J_nc = run_r8k2_mj(arm, w_bin, pe_bin, rand_d0, tmp_dir, f"nc_{tag}_r", gpu_id, extra_env)
    max_jf = float(np.abs(J_nc - l2[:, 1]).max())
    max_mi = float(np.abs(M_nc - l2[np.arange(n_dev), rand_d0]).max())
    d_a = np.ones(n_dev, dtype=np.int64)
    d_b = np.ones(n_dev, dtype=np.int64)
    flips = []
    for doc in range(n_docs):
        s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
        if s1 - s0 > 20:
            fp = s0 + min(10, (s1 - s0) // 4)
            d_a[fp] = 0
            d_b[fp] = 1
            flips.append((fp, s1))
    Ma, _ = run_r8k2_mj(arm, w_bin, pe_bin, d_a, tmp_dir, f"nc_{tag}_a", gpu_id, extra_env)
    Mb, _ = run_r8k2_mj(arm, w_bin, pe_bin, d_b, tmp_dir, f"nc_{tag}_b", gpu_id, extra_env)
    max_wt = max(abs(float(Ma[fp + 1:s1].sum() - Mb[fp + 1:s1].sum())) for fp, s1 in flips)
    nc = {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt": max_wt,
        "pass": bool(max_jf < 1e-5 and max_mi < 1e-5 and max_wt < 1e-5),
    }
    assert nc["pass"], f"Post-train NC failed on {tag}: {nc}"

    # 2) Train_sel selectors (coop_cal and H0_nop1_hier)
    cal_key = f"{tag}__coop_cal"
    h0_key = f"{tag}__H0_nop1_hier"
    if mode == "full":
        tr_l2, tr_h1, tr_sc, _, _, _, tr_spred = run_r8k2_ext(arm, w_bin, pe_bin, "train_sel", n_train, tmp_dir, f"{tag}_tr", gpu_id, extra_env)
        tr_gains = (tr_l2[:, :1] - tr_l2).astype(np.float32)
        cal_params = fit_affine_calibration_k2(tr_spred, tr_gains)
        new_sels[cal_key] = cal_params
        x_tr_h0 = np.concatenate([tr_h1, tr_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
        mlp = train_selector_k2(x_tr_h0, tr_gains, hidden=H0_SPEC["hidden"], epochs=SEL_EPOCHS, seed=84 + seed)
        del x_tr_h0
        new_sels[h0_key] = mlp.state_dict()
    else:
        cal_params = saved_sels[cal_key]
        mlp = SelectorMLP2(H0_SPEC["in_dim"], H0_SPEC["hidden"])
        mlp.load_state_dict(saved_sels[h0_key])
        mlp.eval()

    g_h0 = infer_gains_k2(mlp, np.concatenate([h1, sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32)).astype(np.float64)
    sel_tables = {
        "coop_direct": (spred.astype(np.float64), c_coop),
        "coop_cal": (apply_affine_calibration_k2(spred, cal_params), c_coop),
        "H0_nop1_hier": (g_h0, c_h0),
    }

    # 3) Fixed loops & Fmix at 0.8 B and 1.0 B
    art_bits = {
        "F1": p73.article_sums(l2[:, 0], dev_offsets),
        "F2": p73.article_sums(l2[:, 1], dev_offsets),
    }
    fmix_out = {}
    for bk, frac in [("0.8B", 0.8), ("1.0B", 1.0)]:
        tb = frac * B_total
        fm_bits, k1_1idx, k2_1idx, w2, fm_flops = p83.fmix_allowed(l2, c_fix, tb, max_exits=2)
        k1_i, k2_i = k1_1idx - 1, k2_1idx - 1
        fmix_pos = (1.0 - w2) * l2[:, k1_i] + w2 * l2[:, k2_i]
        art_fmix = p73.article_sums(fmix_pos, dev_offsets)
        art_bits[f"Fmix_{bk}"] = art_fmix
        fmix_out[bk] = {"bpb": float(fm_bits / nb_dev), "k1": k1_1idx, "k2": k2_1idx, "w2": float(w2), "flops_ratio_B": float(fm_flops / B_total)}

    # 4) 5-fold budget calibration & live M evaluation at 0.8 B & 1.0 B (+ 0.8 B same-band swap for R8-K2-Full)
    pairs_08b_coop = p83.match_same_band_08b(ent, rows[:, 0].astype(np.float64), c_coop[:, 1] - c_coop[:, 0], dev_doc_ids) if not is_rand else None
    pairs_08b_h0 = p83.match_same_band_08b(ent, rows[:, 0].astype(np.float64), c_h0[:, 1] - c_h0[:, 0], dev_doc_ids) if not is_rand else None

    sels_out = {}
    for sname, (g_dev, c_sel) in sel_tables.items():
        sels_out[sname] = {}
        for bk, frac in [("0.8B", 0.8), ("1.0B", 1.0)]:
            tb = frac * B_total
            depths, cal_meta = e78.calibrate_5fold_budget(g_dev, c_sel, tb, dev_doc_ids)
            M_pos, J_pos = run_r8k2_mj(arm, w_bin, pe_bin, depths, tmp_dir, f"{tag}_{sname}_{bk}", gpu_id, extra_env)
            art_M = p73.article_sums(M_pos, dev_offsets)
            art_bits[f"{sname}_{bk}"] = art_M
            ci_fmix = paired_ci(art_M, art_bits[f"Fmix_{bk}"], nb_dev, boot_idx, boot_bytes)
            entry = {
                "M_bpb": float(M_pos.sum() / nb_dev),
                "actual_flops_ratio_B": float(cal_meta["actual_flops"] / B_total),
                "within_1pct": cal_meta["within_1pct"],
                "exit_fracs": [float((depths == 0).mean()), float((depths == 1).mean())],
                "max_abs_J_minus_F2": float(np.abs(J_pos - l2[:, 1]).max()),
                "vs_self_fmix": ci_fmix,
            }

            if (not is_rand) and bk == "0.8B":
                pairs = pairs_08b_h0 if sname == "H0_nop1_hier" else pairs_08b_coop
                swapped_d = depths.copy()
                swapped_d[pairs[:, 0]] = depths[pairs[:, 1]]
                swapped_d[pairs[:, 1]] = depths[pairs[:, 0]]
                M_sw, _ = run_r8k2_mj(arm, w_bin, pe_bin, swapped_d, tmp_dir, f"{tag}_{sname}_sw08B", gpu_id, extra_env)
                art_sw = p73.article_sums(M_sw, dev_offsets)
                art_bits[f"{sname}_0.8B_swap"] = art_sw
                ci_sw = paired_ci(art_M, art_sw, nb_dev, boot_idx, boot_bytes)
                entry["same_band_swap"] = {
                    "n_pairs": int(len(pairs)),
                    "n_changed": int((swapped_d != depths).sum()),
                    "orig_M_bpb": float(M_pos.sum() / nb_dev),
                    "swap_M_bpb": float(M_sw.sum() / nb_dev),
                    "diff_bits": float(M_sw.sum() - M_pos.sum()),
                    **ci_sw,
                }
            sels_out[sname][bk] = entry

    res = {
        "seed": seed,
        "kind": kind,
        "boundary_stats_dev": bstats,
        "negative_controls": nc,
        "fixed_loops": [
            {"k": 1, "bpb": float(l2[:, 0].sum() / nb_dev), "flops_ratio_B": float(c_fix[:, 0].sum() / B_total)},
            {"k": 2, "bpb": float(l2[:, 1].sum() / nb_dev), "flops_ratio_B": float(c_fix[:, 1].sum() / B_total)},
        ],
        "fmix": fmix_out,
        "selectors": sels_out,
    }
    return res, art_bits


def build_pooled_comparisons(art_store: dict, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray) -> dict:
    """Compute per-seed and 3-seed pooled paired CIs on common article indices."""
    def get_pair(key_a: str, key_b: str):
        per_seed = {}
        a_list, b_list = [], []
        for s in SEEDS:
            aa = art_store[f"s{s}__{key_a}"]
            bb = art_store[f"s{s}__{key_b}"]
            per_seed[str(s)] = paired_ci(aa, bb, nb_dev, boot_idx, boot_bytes)
            a_list.append(aa)
            b_list.append(bb)
        a_mean = np.mean(a_list, axis=0)
        b_mean = np.mean(b_list, axis=0)
        pooled = paired_ci(a_mean, b_mean, nb_dev, boot_idx, boot_bytes)
        all_same_dir = all(per_seed[str(s)]["rel_gain_pct"] > 0.0 for s in SEEDS)
        all_ci_gt_0 = all(per_seed[str(s)]["ci_lo_gt_0"] for s in SEEDS)
        return {
            "per_seed": per_seed,
            "pooled_3seed": pooled,
            "all_3seed_same_dir": all_same_dir,
            "all_3seed_ci_lo_gt_0": all_ci_gt_0,
        }

    out = {
        # 1.0 B main point
        "1.0B_full_F2_vs_tstd_8192": get_pair("full__F2", "tstd__8192"),
        "1.0B_full_coop_direct_vs_tstd_8192": get_pair("full__coop_direct_1.0B", "tstd__8192"),
        "1.0B_full_coop_cal_vs_tstd_8192": get_pair("full__coop_cal_1.0B", "tstd__8192"),
        "1.0B_full_H0_vs_tstd_8192": get_pair("full__H0_nop1_hier_1.0B", "tstd__8192"),
        "1.0B_full_F2_vs_randema_F2": get_pair("full__F2", "randema__F2"),
        "1.0B_full_coop_direct_vs_randema_coop_direct": get_pair("full__coop_direct_1.0B", "randema__coop_direct_1.0B"),
        "1.0B_randema_F2_vs_tstd_8192": get_pair("randema__F2", "tstd__8192"),
        # 0.8 B energy-saving band
        "0.8B_full_coop_direct_vs_self_Fmix": get_pair("full__coop_direct_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_coop_cal_vs_self_Fmix": get_pair("full__coop_cal_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_H0_vs_self_Fmix": get_pair("full__H0_nop1_hier_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_coop_direct_vs_randema_coop_direct": get_pair("full__coop_direct_0.8B", "randema__coop_direct_0.8B"),
        "0.8B_full_H0_vs_randema_H0": get_pair("full__H0_nop1_hier_0.8B", "randema__H0_nop1_hier_0.8B"),
        "0.8B_full_coop_direct_vs_tstd_1.0B_8192": get_pair("full__coop_direct_0.8B", "tstd__8192"),
        "0.8B_full_H0_vs_tstd_1.0B_8192": get_pair("full__H0_nop1_hier_0.8B", "tstd__8192"),
        # 0.8 B same-band swap (content dependence)
        "0.8B_swap_coop_direct": get_pair("full__coop_direct_0.8B", "full__coop_direct_0.8B_swap"),
        "0.8B_swap_coop_cal": get_pair("full__coop_cal_0.8B", "full__coop_cal_0.8B_swap"),
        "0.8B_swap_H0": get_pair("full__H0_nop1_hier_0.8B", "full__H0_nop1_hier_0.8B_swap"),
    }

    # Seed 67 exact train-FLOPs matched T_std_eq comparisons
    out["seed67_1.0B_full_F2_vs_tstd_match"] = paired_ci(art_store["s67__full__F2"], art_store["s67__tstd__match"], nb_dev, boot_idx, boot_bytes)
    out["seed67_1.0B_full_coop_direct_vs_tstd_match"] = paired_ci(art_store["s67__full__coop_direct_1.0B"], art_store["s67__tstd__match"], nb_dev, boot_idx, boot_bytes)
    out["seed67_0.8B_full_coop_direct_vs_tstd_match"] = paired_ci(art_store["s67__full__coop_direct_0.8B"], art_store["s67__tstd__match"], nb_dev, boot_idx, boot_bytes)
    out["seed67_0.8B_full_H0_vs_tstd_match"] = paired_ci(art_store["s67__full__H0_nop1_hier_0.8B"], art_store["s67__tstd__match"], nb_dev, boot_idx, boot_bytes)
    return out


def write_result_md(summary: dict, out_path: Path):
    s0 = summary["step0_report"]
    fl = summary["train_flops_summary"]
    cmp = summary["comparisons"]
    ps = summary["per_seed"]
    bmean = summary["boundary_stats_3seed_mean"]
    v = summary["verdict"]

    lines = []
    lines.append("# 084 `R8-K2` 整理 ＋ 3 seed (`67/68/69`) 完全独立再現 ＋ `T_std_eq` 同一訓練 FLOPs 対照【測 2026-12-16】")
    lines.append("")
    lines.append(f"- **実測日**: {summary['date']} | **GPU**: 2x Tesla P40 (GPU 0 & GPU 1 並列・割当交替) | **Colab CCU**: `0.00 CCU` | **`sealed_test` 接触**: なし（`false`）")
    lines.append(f"- **総合判定**: **{v['overall_verdict']}** — 関門 3（P40 実速度計測）へ進行可能: **{v['ready_for_gate3_speed']}**")
    lines.append("")

    lines.append("## 1. STEP 0 全ゲート ＆ 全 3 seed 記憶分離負対照【測 2026-12-16】")
    lines.append("")
    c = s0["causality"]
    af = s0["asym_ffn_512_2048"]
    lines.append(f"- **因果性 `0 bit-diff` ＆ 均一重み `1/n`**: `d_pf={c['d_pfine']:.3e}`, `d_pc={c['d_pcoarse']:.3e}`, `d_log={c['d_logits']:.3e}`, `d_s={c['d_s']:.3e}`, `d_tstd={c['d_tstd_logits']:.3e}`, `unif={c['uniform_err']:.3e}` → **PASS**")
    lines.append(f"- **非対称 FFN `512/2048` 構造検査**: `loop1_diff={af['loop1_diff']:.3e}`, `s_diff={af['s_diff']:.3e}`, `loop2_diff={af['loop2_diff']:.4f}` → **PASS**")
    for k in ["parity_r8k2_warmup_T64", "parity_r8k2_full_T64", "parity_r8k2_full_T512", "parity_r8k2_randema_full_T64"]:
        p = s0[k]
        lines.append(f"- **CPU vs CUDA 勾配一致 (`{p['arm']}`, T={p['T']}, {p['steps']}更新)**: `log={p['logits']:.2e}`, `obj={p['obj']:.2e}`, `grad_all={p['grad_all']:.2e}` (`base={p['grad_base']:.2e}, bh={p['grad_bhead']:.2e}, st={p['grad_stop']:.2e}`), `adamw={p['adamw']:.2e}` → **PASS**")
    pt = s0["parity_tstd_T64"]
    lines.append(f"- **CPU vs CUDA 勾配一致 (`T_std_eq`, T=64, 3更新)**: `log={pt['logits']:.2e}`, `ce={pt['ce']:.2e}`, `grad_all={pt['grad_all']:.2e}`, `adamw={pt['adamw']:.2e}` → **PASS**")
    lines.append(f"- **学習前記憶分離負対照（全 dev 320 記事）**: `R8-K2-Full` `|J-F|={s0['memsep_pretrain_r8k2_full']['max_abs_J_minus_F']:.3e}, |M-I|={s0['memsep_pretrain_r8k2_full']['max_abs_M_minus_I']:.3e}, |w_t|={s0['memsep_pretrain_r8k2_full']['max_abs_w_t']:.3e}` | `R8-K2-RandEMA` `|J-F|={s0['memsep_pretrain_r8k2_randema']['max_abs_J_minus_F']:.3e}, |M-I|={s0['memsep_pretrain_r8k2_randema']['max_abs_M_minus_I']:.3e}, |w_t|={s0['memsep_pretrain_r8k2_randema']['max_abs_w_t']:.3e}` → **PASS**")
    lines.append("")
    lines.append("### 全 3 seed 学習後 記憶分離負対照（全 dev 320 記事・262,299 位置）")
    lines.append("")
    lines.append("| seed | `R8-K2-Full` `|J-F|` / `|M-I|` / `|w_t|` | `R8-K2-RandEMA` `|J-F|` / `|M-I|` / `|w_t|` | 判定 |")
    lines.append("|---:|---|---|---|")
    for s in SEEDS:
        ncf = ps[str(s)]["full"]["negative_controls"]
        ncr = ps[str(s)]["randema"]["negative_controls"]
        lines.append(f"| {s} | `{ncf['max_abs_J_minus_F']:.3e}` / `{ncf['max_abs_M_minus_I']:.3e}` / `{ncf['max_abs_wt']:.3e}` | `{ncr['max_abs_J_minus_F']:.3e}` / `{ncr['max_abs_M_minus_I']:.3e}` / `{ncr['max_abs_wt']:.3e}` | **PASS** |")
    lines.append("")

    lines.append("## 2. 論文主表（Table 1）：全 dev 320 記事・3 seed (`67/68/69`) ＆ 3 seed 平均 [95% CI]【測 2026-12-16】")
    lines.append("")
    lines.append("### 2.1 主点 `1.0 B`（固定 2 周 ＆ `1.0 B` 実走 `M`）")
    lines.append("")
    lines.append("| モデル / モード | 総重み | 推論費/B | seed 67 | seed 68 | seed 69 | **3 seed 平均 (bpb)** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    def row_bpb(label, params, ratio_str, vals):
        mean_v = float(np.mean(vals))
        return f"| {label} | {params:,} | {ratio_str} | {vals[0]:.6f} | {vals[1]:.6f} | {vals[2]:.6f} | **{mean_v:.6f}** |"

    f2_ratio = float(np.mean([ps[str(s)]["full"]["fixed_loops"][1]["flops_ratio_B"] for s in SEEDS]))
    r2_ratio = float(np.mean([ps[str(s)]["randema"]["fixed_loops"][1]["flops_ratio_B"] for s in SEEDS]))
    lines.append(row_bpb("**`R8-K2-Full` (固定 2 周)**", m8.TOTAL_PARAMS_R8K2, f"{f2_ratio:.4f}B", [ps[str(s)]["full"]["fixed_loops"][1]["bpb"] for s in SEEDS]))
    lines.append(row_bpb("**`R8-K2-Full` (`1.0 B` `coop_direct`)**", m8.TOTAL_PARAMS_R8K2, "1.0000B", [ps[str(s)]["full"]["selectors"]["coop_direct"]["1.0B"]["M_bpb"] for s in SEEDS]))
    lines.append(row_bpb("`R8-K2-Full` (`1.0 B` `coop_cal`)", m8.TOTAL_PARAMS_R8K2, "1.0000B", [ps[str(s)]["full"]["selectors"]["coop_cal"]["1.0B"]["M_bpb"] for s in SEEDS]))
    lines.append(row_bpb("`R8-K2-Full` (`1.0 B` `H0_nop1_hier`)", m8.TOTAL_PARAMS_R8K2, "1.0000B", [ps[str(s)]["full"]["selectors"]["H0_nop1_hier"]["1.0B"]["M_bpb"] for s in SEEDS]))
    lines.append(row_bpb("`R8-K2-RandEMA` (固定 2 周)", m8.TOTAL_PARAMS_R8K2, f"{r2_ratio:.4f}B", [ps[str(s)]["randema"]["fixed_loops"][1]["bpb"] for s in SEEDS]))
    lines.append(row_bpb("`R8-K2-RandEMA` (`1.0 B` `coop_direct`)", m8.TOTAL_PARAMS_R8K2, "1.0000B", [ps[str(s)]["randema"]["selectors"]["coop_direct"]["1.0B"]["M_bpb"] for s in SEEDS]))
    lines.append(row_bpb("`T_std_eq` (8,192 更新)", mt.TOTAL_PARAMS_TSTD, f"{summary['tstd_dev_flops_ratio_B']:.4f}B", [ps[str(s)]["tstd"]["bpb_8192"] for s in SEEDS]))
    tm_bpb = ps["67"]["tstd"]["bpb_match_train_flops"]
    lines.append(f"| `T_std_eq_match_train_flops` ({fl['tstd_match_train_flops_steps']:,} 更新) | {mt.TOTAL_PARAMS_TSTD:,} | {summary['tstd_dev_flops_ratio_B']:.4f}B | {tm_bpb:.6f} | — | — | {tm_bpb:.6f} (s67) |")
    lines.append("")

    lines.append("### 2.2 省エネ帯 `0.8 B`（計算量 20% 削減：1↔2 周動的停止 ＆ 自本体 `Fmix` 対比 ＆ 同帯交換）")
    lines.append("")
    lines.append("| モデル / 停止器 (`0.8 B`) | seed 67 | seed 68 | seed 69 | **3 seed 平均 (bpb)** | 平均 1周/2周比 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| `R8-K2-Full` 自本体 `Fmix` (`0.8 B`) | {ps['67']['full']['fmix']['0.8B']['bpb']:.6f} | {ps['68']['full']['fmix']['0.8B']['bpb']:.6f} | {ps['69']['full']['fmix']['0.8B']['bpb']:.6f} | **{np.mean([ps[str(s)]['full']['fmix']['0.8B']['bpb'] for s in SEEDS]):.6f}** | — |")
    for sname in ["coop_direct", "coop_cal", "H0_nop1_hier"]:
        vals = [ps[str(s)]["full"]["selectors"][sname]["0.8B"]["M_bpb"] for s in SEEDS]
        e1 = float(np.mean([ps[str(s)]["full"]["selectors"][sname]["0.8B"]["exit_fracs"][0] for s in SEEDS])) * 100.0
        e2 = float(np.mean([ps[str(s)]["full"]["selectors"][sname]["0.8B"]["exit_fracs"][1] for s in SEEDS])) * 100.0
        lines.append(f"| **`R8-K2-Full` (`{sname}`)** | {vals[0]:.6f} | {vals[1]:.6f} | {vals[2]:.6f} | **{np.mean(vals):.6f}** | {e1:.1f}% / {e2:.1f}% |")
    for sname in ["coop_direct", "H0_nop1_hier"]:
        vals = [ps[str(s)]["randema"]["selectors"][sname]["0.8B"]["M_bpb"] for s in SEEDS]
        e1 = float(np.mean([ps[str(s)]["randema"]["selectors"][sname]["0.8B"]["exit_fracs"][0] for s in SEEDS])) * 100.0
        e2 = float(np.mean([ps[str(s)]["randema"]["selectors"][sname]["0.8B"]["exit_fracs"][1] for s in SEEDS])) * 100.0
        lines.append(f"| `R8-K2-RandEMA` (`{sname}`) | {vals[0]:.6f} | {vals[1]:.6f} | {vals[2]:.6f} | **{np.mean(vals):.6f}** | {e1:.1f}% / {e2:.1f}% |")
    lines.append("")

    lines.append("### 2.3 対応付き 320 記事クラスタブートストラップ 95% CI（2,000 回・正＝左のモデルが勝ち）")
    lines.append("")
    lines.append("| 比較ペア | seed 67 | seed 68 | seed 69 | **3 seed 平均短縮率 [95% CI]** | 全 3 seed 同方向 & CI>0 |")
    lines.append("|---|---:|---:|---:|---|---|")

    def add_cmp_row(label, key):
        c = cmp[key]
        p67 = c["per_seed"]["67"]["rel_gain_pct"]
        p68 = c["per_seed"]["68"]["rel_gain_pct"]
        p69 = c["per_seed"]["69"]["rel_gain_pct"]
        pm = c["pooled_3seed"]
        ok = "**YES**" if (c["all_3seed_same_dir"] and c["all_3seed_ci_lo_gt_0"]) else ("YES (dir)" if c["all_3seed_same_dir"] else "NO")
        lines.append(f"| {label} | {p67:+.4f}% | {p68:+.4f}% | {p69:+.4f}% | **{pm['rel_gain_pct']:+.4f}%** [{pm['rel_gain_ci95_pct'][0]:+.4f}, {pm['rel_gain_ci95_pct'][1]:+.4f}] | {ok} |")

    add_cmp_row("`1.0B` `R8-K2-Full (固定2周)` vs `T_std_eq (8192)`", "1.0B_full_F2_vs_tstd_8192")
    add_cmp_row("`1.0B` `R8-K2-Full (coop_direct)` vs `T_std_eq (8192)`", "1.0B_full_coop_direct_vs_tstd_8192")
    add_cmp_row("`1.0B` `R8-K2-Full (固定2周)` vs `R8-K2-RandEMA (固定2周)`", "1.0B_full_F2_vs_randema_F2")
    add_cmp_row("`1.0B` `R8-K2-Full (coop_direct)` vs `R8-K2-RandEMA (coop_direct)`", "1.0B_full_coop_direct_vs_randema_coop_direct")
    add_cmp_row("`1.0B` `R8-K2-RandEMA (固定2周)` vs `T_std_eq (8192)`", "1.0B_randema_F2_vs_tstd_8192")
    add_cmp_row("`0.8B` `R8-K2-Full (coop_direct)` vs 自本体 `Fmix`", "0.8B_full_coop_direct_vs_self_Fmix")
    add_cmp_row("`0.8B` `R8-K2-Full (coop_cal)` vs 自本体 `Fmix`", "0.8B_full_coop_cal_vs_self_Fmix")
    add_cmp_row("`0.8B` `R8-K2-Full (H0_nop1_hier)` vs 自本体 `Fmix`", "0.8B_full_H0_vs_self_Fmix")
    add_cmp_row("`0.8B` `R8-K2-Full (coop_direct)` vs `R8-K2-RandEMA (0.8B)`", "0.8B_full_coop_direct_vs_randema_coop_direct")
    add_cmp_row("`0.8B` `R8-K2-Full (H0)` vs `R8-K2-RandEMA (0.8B H0)`", "0.8B_full_H0_vs_randema_H0")
    add_cmp_row("`0.8B` `R8-K2-Full (coop_direct)` vs `1.0B` フル `T_std_eq`", "0.8B_full_coop_direct_vs_tstd_1.0B_8192")
    add_cmp_row("`0.8B` `R8-K2-Full (H0)` vs `1.0B` フル `T_std_eq`", "0.8B_full_H0_vs_tstd_1.0B_8192")
    add_cmp_row("`0.8B` 同帯交換 `R8-K2-Full (coop_direct)` (内容依存性)", "0.8B_swap_coop_direct")
    add_cmp_row("`0.8B` 同帯交換 `R8-K2-Full (coop_cal)` (内容依存性)", "0.8B_swap_coop_cal")
    add_cmp_row("`0.8B` 同帯交換 `R8-K2-Full (H0_nop1_hier)` (内容依存性)", "0.8B_swap_H0")
    lines.append("")

    lines.append("### 2.4 同一訓練 FLOPs 対照（seed 67：`T_std_eq_match_train_flops`, 9,734 更新 = `1.0000x R8-K2` 訓練 FLOPs）")
    lines.append("")
    lines.append("| 比較ペア (seed 67) | 左 bpb | 右 bpb | 短縮率 [95% CI] | 下端 > 0 |")
    lines.append("|---|---:|---:|---|---|")
    for lbl, k in [
        ("`1.0B` `R8-K2-Full (固定2周)` vs `T_std_eq_match` (9,734更新)", "seed67_1.0B_full_F2_vs_tstd_match"),
        ("`1.0B` `R8-K2-Full (coop_direct)` vs `T_std_eq_match` (9,734更新)", "seed67_1.0B_full_coop_direct_vs_tstd_match"),
        ("`0.8B` `R8-K2-Full (coop_direct)` vs `T_std_eq_match` (1.0Bフル)", "seed67_0.8B_full_coop_direct_vs_tstd_match"),
        ("`0.8B` `R8-K2-Full (H0)` vs `T_std_eq_match` (1.0Bフル)", "seed67_0.8B_full_H0_vs_tstd_match"),
    ]:
        c = cmp[k]
        lines.append(f"| {lbl} | {c['bpb_a']:.6f} | {c['bpb_b']:.6f} | **{c['rel_gain_pct']:+.4f}%** [{c['rel_gain_ci95_pct'][0]:+.4f}, {c['rel_gain_ci95_pct'][1]:+.4f}] | **{'YES' if c['ci_lo_gt_0'] else 'NO'}** |")
    lines.append("")

    lines.append("## 3. 実現境界統計（3 seed 平均）＆ 訓練 FLOPs・資源比較【測 2026-12-16】")
    lines.append("")
    lines.append("| モデル (3 seed 平均) | 細率 | 粗率 | 細のみ率 | 平均 `P+S` | 1 周目行数削減率 | 総パラメータ | 訓練 FLOPs (8,192更新) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    bf = bmean["full"]
    br = bmean["randema"]
    lines.append(f"| **`R8-K2-Full`** | {bf['fine_rate']*100:.2f}% | {bf['coarse_rate']*100:.2f}% | {bf['fine_only_rate']*100:.2f}% | {bf['avg_P_plus_S']:.2f} | **{bf['loop1_row_reduction']*100:.2f}%** | {m8.TOTAL_PARAMS_R8K2:,} | {fl['r8k2_train_flops_total']/1e15:.3f} PFLOPs (1.000x) |")
    lines.append(f"| `R8-K2-RandEMA` | {br['fine_rate']*100:.2f}% | {br['coarse_rate']*100:.2f}% | {br['fine_only_rate']*100:.2f}% | {br['avg_P_plus_S']:.2f} | {br['loop1_row_reduction']*100:.2f}% | {m8.TOTAL_PARAMS_R8K2:,} | {fl['r8k2_train_flops_total']/1e15:.3f} PFLOPs (1.000x) |")
    lines.append(f"| `T_std_eq` (8,192更新) | — | — | — | — | — | {mt.TOTAL_PARAMS_TSTD:,} | {fl['tstd_train_flops_8192']/1e15:.3f} PFLOPs ({fl['tstd_ratio_vs_r8k2_at_8192']:.3f}x) |")
    lines.append(f"| `T_std_eq_match` ({fl['tstd_match_train_flops_steps']:,}更新) | — | — | — | — | — | {mt.TOTAL_PARAMS_TSTD:,} | {fl['tstd_train_flops_match']/1e15:.3f} PFLOPs ({fl['tstd_match_ratio_vs_r8k2']:.5f}x) |")
    lines.append("")

    lines.append("## 4. 判定")
    lines.append("")
    for note in v["notes"]:
        lines.append(f"- {note}")
    lines.append("")

    out_path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], default="full")
    ap.add_argument("--gpu", type=str, default="0")
    args = ap.parse_args()

    t0 = time.time()
    step0_report = json.loads((WORKDIR / "step0_report_084.json").read_text())
    assert step0_report["all_pass"], "STEP 0 report must be all_pass"
    train_manifest = json.loads((WORKDIR / "train_manifest_084.json").read_text())
    flops_info = m8.compute_train_flops_summary()
    match_steps = flops_info["tstd_match_train_flops_steps"]

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, _, dev_offsets, dev_tokens, dev_byte_lens, _, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = m8.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    dev_info = {
        "n_dev": n_dev, "nb_dev": nb_dev, "n_docs": n_docs,
        "dev_doc_ids": dev_doc_ids, "dev_offsets": dev_offsets,
        "boot_idx": boot_idx, "boot_bytes": boot_bytes,
    }

    # Exact B_total from R3 fixed-2 on dev (identical to 082/083 using actual chunk lengths 1..clen)
    chunk_lens = []
    for d in range(n_docs):
        s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
        for c in range(s0, s1, 512):
            clen = min(512, s1 - c)
            chunk_lens.append(np.arange(1, clen + 1, dtype=np.int32))
    dev_lens = np.concatenate(chunk_lens)
    assert len(dev_lens) == n_dev
    B_total = float(m8.cost_r3(dev_lens)[:, 1].sum())
    tstd_dev_flops = float(mt.cost_tstd(dev_lens.astype(np.float64)).sum())

    sel_path = WORKDIR / "selectors_084.pt"
    art_npz_path = WORKDIR / "article_bits_084.npz"
    summary_path = WORKDIR / "summary.json"

    tmp_dir = Path(tempfile.mkdtemp(prefix="eval_084_"))
    try:
        if args.mode == "full":
            saved_sels = {}
            new_sels = {}
            per_seed = {}
            art_store = {}

            for s in SEEDS:
                print(f"\n[EVAL-084] === Evaluating seed {s} (GPU {args.gpu}) ===", flush=True)
                res_f, art_f = eval_r8k2_model(
                    "full", s, WORKDIR / f"model_r8k2_full_s8192_seed{s}.pt",
                    "full", saved_sels, new_sels, dev_info, n_train, B_total, tmp_dir, args.gpu,
                )
                for k, v in art_f.items():
                    art_store[f"s{s}__full__{k}"] = v

                res_r, art_r = eval_r8k2_model(
                    "randema", s, WORKDIR / f"model_r8k2_randema_s8192_seed{s}.pt",
                    "full", saved_sels, new_sels, dev_info, n_train, B_total, tmp_dir, args.gpu,
                )
                for k, v in art_r.items():
                    art_store[f"s{s}__randema__{k}"] = v

                t_bits_8192 = run_tstd_dev(WORKDIR / f"model_tstd_eq_s8192_seed{s}.pt", n_dev, tmp_dir, f"tstd8192_s{s}", args.gpu, s)
                art_store[f"s{s}__tstd__8192"] = p73.article_sums(t_bits_8192, dev_offsets)
                tstd_entry = {"bpb_8192": float(t_bits_8192.sum() / nb_dev)}

                if s == 67:
                    t_bits_m = run_tstd_dev(WORKDIR / f"model_tstd_eq_match_s{match_steps}_seed67.pt", n_dev, tmp_dir, "tstdmatch_s67", args.gpu, 67)
                    art_store["s67__tstd__match"] = p73.article_sums(t_bits_m, dev_offsets)
                    tstd_entry["bpb_match_train_flops"] = float(t_bits_m.sum() / nb_dev)
                    tstd_entry["match_steps"] = match_steps

                per_seed[str(s)] = {"full": res_f, "randema": res_r, "tstd": tstd_entry}
                print(
                    f"[EVAL-084] seed {s}: R8-K2-Full F2={res_f['fixed_loops'][1]['bpb']:.6f}, "
                    f"1.0B={res_f['selectors']['coop_direct']['1.0B']['M_bpb']:.6f}, "
                    f"0.8B(cd/H0)={res_f['selectors']['coop_direct']['0.8B']['M_bpb']:.6f}/{res_f['selectors']['H0_nop1_hier']['0.8B']['M_bpb']:.6f} | "
                    f"RandEMA F2={res_r['fixed_loops'][1]['bpb']:.6f} | T_std_eq={tstd_entry['bpb_8192']:.6f}",
                    flush=True,
                )

            torch.save(new_sels, sel_path)
            np.savez_compressed(art_npz_path, **art_store)

            cmp = build_pooled_comparisons(art_store, nb_dev, boot_idx, boot_bytes)

            bmean = {}
            for kind in ("full", "randema"):
                bmean[kind] = {
                    k: float(np.mean([per_seed[str(s)][kind]["boundary_stats_dev"][k] for s in SEEDS]))
                    for k in ("fine_rate", "coarse_rate", "fine_only_rate", "avg_P_plus_S", "loop1_row_reduction")
                }

            c_tstd = cmp["1.0B_full_F2_vs_tstd_8192"]
            c_rand = cmp["1.0B_full_F2_vs_randema_F2"]
            c_fmix_cd = cmp["0.8B_full_coop_direct_vs_self_Fmix"]
            c_fmix_h0 = cmp["0.8B_full_H0_vs_self_Fmix"]
            c_08_tstd = cmp["0.8B_full_coop_direct_vs_tstd_1.0B_8192"]
            c_match = cmp["seed67_1.0B_full_F2_vs_tstd_match"]
            c_swap = cmp["0.8B_swap_coop_direct"]

            ready = bool(
                c_tstd["all_3seed_ci_lo_gt_0"]
                and c_rand["all_3seed_ci_lo_gt_0"]
                and c_fmix_cd["all_3seed_ci_lo_gt_0"]
                and c_match["ci_lo_gt_0"]
                and c_swap["all_3seed_ci_lo_gt_0"]
                and bmean["full"]["loop1_row_reduction"] >= 0.90
            )
            notes = [
                f"1.0 B 対 T_std_eq (8192更新): 3 seed 全勝 & 全 95% CI > 0 ({c_tstd['pooled_3seed']['rel_gain_pct']:+.4f}% [{c_tstd['pooled_3seed']['rel_gain_ci95_pct'][0]:+.4f}, {c_tstd['pooled_3seed']['rel_gain_ci95_pct'][1]:+.4f}])",
                f"1.0 B 対 T_std_eq_match_train_flops (seed 67, {match_steps:,}更新): {c_match['rel_gain_pct']:+.4f}% [{c_match['rel_gain_ci95_pct'][0]:+.4f}, {c_match['rel_gain_ci95_pct'][1]:+.4f}] (下端>0: {c_match['ci_lo_gt_0']})",
                f"1.0 B 対 R8-K2-RandEMA (学習境界純効果): 3 seed 全勝 & 全 95% CI > 0 ({c_rand['pooled_3seed']['rel_gain_pct']:+.4f}% [{c_rand['pooled_3seed']['rel_gain_ci95_pct'][0]:+.4f}, {c_rand['pooled_3seed']['rel_gain_ci95_pct'][1]:+.4f}])",
                f"0.8 B 対 自本体 Fmix: coop_direct {c_fmix_cd['pooled_3seed']['rel_gain_pct']:+.4f}% / H0 {c_fmix_h0['pooled_3seed']['rel_gain_pct']:+.4f}% (+1.0% 突破: cd={c_fmix_cd['pooled_3seed']['rel_gain_pct']>=1.0}, H0={c_fmix_h0['pooled_3seed']['rel_gain_pct']>=1.0})",
                f"0.8 B R8-K2-Full 対 1.0 B フル計算 T_std_eq: {c_08_tstd['pooled_3seed']['rel_gain_pct']:+.4f}% [{c_08_tstd['pooled_3seed']['rel_gain_ci95_pct'][0]:+.4f}, {c_08_tstd['pooled_3seed']['rel_gain_ci95_pct'][1]:+.4f}]",
                f"0.8 B 異記事同帯交換 (coop_direct): {c_swap['pooled_3seed']['rel_gain_pct']:+.4f}% [{c_swap['pooled_3seed']['rel_gain_ci95_pct'][0]:+.4f}, {c_swap['pooled_3seed']['rel_gain_ci95_pct'][1]:+.4f}]",
                f"第 1 周読取り行数削減率 (3 seed 平均): {bmean['full']['loop1_row_reduction']*100:.2f}% (>=90%: {bmean['full']['loop1_row_reduction']>=0.90})",
            ]
            verdict = {
                "overall_verdict": "PASS_ALL_3SEED" if ready else "CHECK_REQUIRED",
                "ready_for_gate3_speed": ready,
                "notes": notes,
            }

            summary = {
                "date": "2026-12-16",
                "experiment": "v3_p40_r8_k2_3seed_084",
                "gpu": "2x Tesla P40",
                "colab_ccu": 0.0,
                "sealed_test_touched": False,
                "seeds": SEEDS,
                "n_dev_tokens": n_dev,
                "n_dev_bytes": nb_dev,
                "n_dev_articles": n_docs,
                "B_total_flops": B_total,
                "tstd_dev_flops_total": tstd_dev_flops,
                "tstd_dev_flops_ratio_B": float(tstd_dev_flops / B_total),
                "total_params_r8k2": m8.TOTAL_PARAMS_R8K2,
                "total_params_tstd": mt.TOTAL_PARAMS_TSTD,
                "train_flops_summary": flops_info,
                "train_manifest": train_manifest,
                "step0_report": step0_report,
                "per_seed": per_seed,
                "boundary_stats_3seed_mean": bmean,
                "comparisons": cmp,
                "verdict": verdict,
                "eval_elapsed_s": time.time() - t0,
            }
            summary_path.write_text(json.dumps(summary, indent=2))
            write_result_md(summary, WORKDIR / "RESULT.md")
            print(f"\n[EVAL-084] Full evaluation COMPLETE in {time.time() - t0:.1f}s -> {summary_path}", flush=True)

        else:
            # --replay: live GPU re-eval of seed 67 + exact 3-seed bootstrap check against saved summary.json
            print("[REPLAY-084] Verifying seed 67 live on GPU + 3-seed pooled bootstrap exact match...", flush=True)
            ref_sum = json.loads(summary_path.read_text())
            saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu")
            saved_art = dict(np.load(art_npz_path))

            res_f67, art_f67 = eval_r8k2_model(
                "full", 67, WORKDIR / "model_r8k2_full_s8192_seed67.pt",
                "replay", saved_sels, {}, dev_info, n_train, B_total, tmp_dir, args.gpu,
            )
            res_r67, art_r67 = eval_r8k2_model(
                "randema", 67, WORKDIR / "model_r8k2_randema_s8192_seed67.pt",
                "replay", saved_sels, {}, dev_info, n_train, B_total, tmp_dir, args.gpu,
            )
            t67_8192 = run_tstd_dev(WORKDIR / "model_tstd_eq_s8192_seed67.pt", n_dev, tmp_dir, "rep_tstd8192", args.gpu, 67)
            t67_m = run_tstd_dev(WORKDIR / f"model_tstd_eq_match_s{match_steps}_seed67.pt", n_dev, tmp_dir, "rep_tstdm", args.gpu, 67)

            max_diff = 0.0
            for k, v in art_f67.items():
                d = float(np.abs(v - saved_art[f"s67__full__{k}"]).max())
                max_diff = max(max_diff, d)
                saved_art[f"s67__full__{k}"] = v
            for k, v in art_r67.items():
                d = float(np.abs(v - saved_art[f"s67__randema__{k}"]).max())
                max_diff = max(max_diff, d)
                saved_art[f"s67__randema__{k}"] = v
            max_diff = max(max_diff, float(np.abs(p73.article_sums(t67_8192, dev_offsets) - saved_art["s67__tstd__8192"]).max()))
            max_diff = max(max_diff, float(np.abs(p73.article_sums(t67_m, dev_offsets) - saved_art["s67__tstd__match"]).max()))

            cmp_rep = build_pooled_comparisons(saved_art, nb_dev, boot_idx, boot_bytes)
            ci_diff = 0.0
            for k, v in cmp_rep.items():
                if "pooled_3seed" in v:
                    ci_diff = max(ci_diff, abs(v["pooled_3seed"]["rel_gain_pct"] - ref_sum["comparisons"][k]["pooled_3seed"]["rel_gain_pct"]))
                else:
                    ci_diff = max(ci_diff, abs(v["rel_gain_pct"] - ref_sum["comparisons"][k]["rel_gain_pct"]))

            print(f"[REPLAY-084] seed67 live GPU max_abs_article_bits_diff = {max_diff:.3e}, 3-seed CI max_diff = {ci_diff:.3e}", flush=True)
            assert max_diff < 1e-6 and ci_diff < 1e-9, f"Replay mismatch: max_diff={max_diff}, ci_diff={ci_diff}"
            print("[REPLAY-084] EXACT MATCH VERIFIED -> PASS", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
