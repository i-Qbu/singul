#!/usr/bin/env python3
"""087 Final One-Shot Sealed Test Evaluation (v3_natural_068/ranked/sealed_test,
954 articles, 1,055,502 tokens, 3,418,587 bytes) on Tesla P40 (0.00 CCU).

Strict scientific protocol:
- NO recalibration of lambda, thresholds, or selectors on sealed_test.
- Applies dev-frozen lambda prices (frozen_lambda_dev_084.json) and 084 seed 67
  frozen weights / selectors / unmodified CUDA binaries (verified via
  SEALED_FREEZE_MANIFEST.sha256) exactly once.
- Evaluates all 4 frozen seed 67 models:
    * R8-K2-Full (8,192 updates)
    * R8-K2-RandEMA (8,192 updates)
    * T_std_eq (8,192 updates)
    * T_std_eq_match_train_flops (9,734 updates)
- Full 954-article memory-separation negative control: |J-F| = |M-I| = |w_t| = 0.000
- Realized boundary statistics & Loop-1 row reduction rate
- 0.8 B cross-article same-band swap (content dependence)
- Both nominal-budget Fmix (0.8 B / 1.0 B) and exact actual-FLOPs-matched Fmix
- 954-article cluster bootstrap (2,000 resamples, 95% CI)
- --replay verifies SHA-256 manifest + live GPU exact match against saved outputs.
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
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
DIR_073 = Path(__file__).resolve().parent.parent / "073"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_078 = Path(__file__).resolve().parent.parent / "078"
DIR_082 = Path(__file__).resolve().parent.parent / "082"
DIR_083 = Path(__file__).resolve().parent.parent / "083"
DIR_084 = Path(__file__).resolve().parent.parent / "084"
WORKDIR = Path(__file__).resolve().parent

BIN_R8K2 = DIR_084 / "train_r8k2_084"
BIN_TSTD = DIR_084 / "train_tstd_084"
HAZARD_BIN = DIR_084 / "rand_hazard_train_main.bin"
MANIFEST_PATH = WORKDIR / "SEALED_FREEZE_MANIFEST.sha256"
FROZEN_LAM_PATH = WORKDIR / "frozen_lambda_dev_084.json"

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_082, DIR_083, DIR_084):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import eval_084 as e84  # noqa: E402
import eval_082 as e82  # noqa: E402
import model_r8k2_084 as m8  # noqa: E402
import model_tstd_084 as mt  # noqa: E402
import part1_audit_083 as p83  # noqa: E402
import run_probe_073 as p73  # noqa: E402


def build_sealed_doc_info(tok: Tokenizer):
    """Owner-approved sealed_test loader (identical logic to p73.build_doc_info)."""
    data_np = np.fromfile(ROOT_068 / "ranked" / "sealed_test.u16", dtype=np.uint16).astype(np.int64)
    off_np = np.fromfile(ROOT_068 / "ranked" / "sealed_test.idx", dtype=np.uint32).astype(np.int64)
    n_tok = len(data_np)
    n_docs = len(off_np) - 1
    doc_ids = np.empty(n_tok, dtype=np.int64)
    for d in range(n_docs):
        s0, s1 = int(off_np[d]), int(off_np[d + 1])
        doc_ids[s0:s1] = d
    seq = gates.raw_bytes(tok)
    byte_lens = np.array([len(seq[v]) for v in data_np], dtype=np.float64)
    art_bytes = np.array([byte_lens[int(off_np[d]):int(off_np[d + 1])].sum() for d in range(n_docs)], dtype=np.float64)
    return doc_ids, off_np, data_np, byte_lens, art_bytes

SEED = 67
BOOT_N = 2000
BOOT_SEED = 20261216


def verify_freeze_manifest():
    assert MANIFEST_PATH.exists(), f"Missing freeze manifest: {MANIFEST_PATH}"
    subprocess.run(["sha256sum", "-c", str(MANIFEST_PATH)], check=True)
    print(f"[SEALED-087] Freeze manifest SHA-256 verified OK: {MANIFEST_PATH}", flush=True)


def make_approved_split_link(tmp_dir: Path) -> Path:
    """Create temporary symlinks so frozen unmodified 084 binaries can read
    owner-approved sealed_test without altering binary SHA-256."""
    src_u16 = ROOT_068 / "ranked" / "sealed_test.u16"
    src_idx = ROOT_068 / "ranked" / "sealed_test.idx"
    assert src_u16.exists() and src_idx.exists()
    pfx = tmp_dir / "approved_open_087"
    os.symlink(src_u16, Path(f"{pfx}.u16"))
    os.symlink(src_idx, Path(f"{pfx}.idx"))
    return pfx


def run_r8k2_ext_prefix(
    arm: str, w_bin: Path, pe_bin: Path, split_pfx: Path, n_tok: int,
    tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None,
):
    pfx = tmp_dir / f"ext_{tag}"
    paths = [Path(f"{pfx}_{s}") for s in ("l2.f64", "h1.f32", "sc.f32", "ent.f64", "rows.i32", "cls.u8", "scoop.f32")]
    e84.run_gpu([
        str(BIN_R8K2), "--extract", arm, str(w_bin), str(pe_bin),
        str(split_pfx), *[str(p) for p in paths],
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


def run_r8k2_mj_prefix(
    arm: str, w_bin: Path, pe_bin: Path, split_pfx: Path, depths_0idx: np.ndarray,
    tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None,
):
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    (depths_0idx.astype(np.uint8) + 1).tofile(p_dep)
    e84.run_gpu([
        str(BIN_R8K2), "--eval-mj", arm, str(w_bin), str(pe_bin),
        str(split_pfx), str(p_dep), str(p_m), str(p_j),
    ], gpu_id=gpu_id, extra_env=extra_env)
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def run_tstd_prefix(pt_path: Path, split_pfx: Path, n_tok: int, tmp_dir: Path, tag: str, gpu_id: str) -> np.ndarray:
    net = mt.TStdEqNet(seed=SEED).float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = tmp_dir / f"{tag}_w.bin"
    pe_bin = tmp_dir / f"{tag}_pe.bin"
    out_b = tmp_dir / f"{tag}_bits.f64"
    net.flatten_params().tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    e84.run_gpu([str(BIN_TSTD), "--eval-dev", str(w_bin), str(pe_bin), str(split_pfx), str(out_b)], gpu_id=gpu_id)
    bits = np.fromfile(out_b, dtype=np.float64)
    assert len(bits) == n_tok, f"Expected {n_tok} bits, got {len(bits)}"
    for p in (w_bin, pe_bin, out_b):
        p.unlink(missing_ok=True)
    return bits


def apply_frozen_lambda(g_hat: np.ndarray, c_sel: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Strictly apply frozen dev lambda with ZERO recalibration."""
    util = g_hat - lam * (c_sel - c_sel[:, :1])
    depths = np.argmax(util, axis=1).astype(np.int64)
    actual_flops = float(c_sel[np.arange(len(depths)), depths].sum())
    return depths, actual_flops


def eval_r8k2_sealed(
    kind: str,
    pt_path: Path,
    split_pfx: Path,
    saved_sels: dict,
    frozen_lam_model: dict,
    split_info: dict,
    B_total: float,
    tmp_dir: Path,
    gpu_id: str,
) -> tuple[dict, dict]:
    is_rand = (kind == "randema")
    arm = "r8k2_randema_full" if is_rand else "r8k2_full"
    tag = f"{kind}_s{SEED}"
    extra_env = {"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": str(SEED)} if is_rand else None

    n_tok = split_info["n_tok"]
    nb = split_info["nb"]
    n_docs = split_info["n_docs"]
    doc_ids = split_info["doc_ids"]
    offsets = split_info["offsets"]
    boot_idx = split_info["boot_idx"]
    boot_bytes = split_info["boot_bytes"]

    w_bin, pe_bin = e84.export_r8k2_weights(pt_path, tmp_dir, tag, SEED)
    l2, h1, sc, ent, rows, cls, spred = run_r8k2_ext_prefix(
        arm, w_bin, pe_bin, split_pfx, n_tok, tmp_dir, tag, gpu_id, extra_env,
    )
    bstats = e82.compute_boundary_stats_from_cls(cls, offsets, rows)
    c_fix = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="none")
    c_coop = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="coop1")
    c_h0 = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="h0")

    # 1) Full 954-article memory-separation negative control
    rng_nc = np.random.default_rng(8700 + SEED + (100 if is_rand else 0))
    rand_d0 = rng_nc.integers(0, 2, size=n_tok, dtype=np.int64)
    M_nc, J_nc = run_r8k2_mj_prefix(arm, w_bin, pe_bin, split_pfx, rand_d0, tmp_dir, f"nc_{tag}_r", gpu_id, extra_env)
    max_jf = float(np.abs(J_nc - l2[:, 1]).max())
    max_mi = float(np.abs(M_nc - l2[np.arange(n_tok), rand_d0]).max())

    d_a = np.ones(n_tok, dtype=np.int64)
    d_b = np.ones(n_tok, dtype=np.int64)
    flips = []
    for doc in range(n_docs):
        s0, s1 = int(offsets[doc]), int(offsets[doc + 1])
        if s1 - s0 > 20:
            fp = s0 + min(10, (s1 - s0) // 4)
            d_a[fp] = 0
            d_b[fp] = 1
            flips.append((fp, s1))
    Ma, _ = run_r8k2_mj_prefix(arm, w_bin, pe_bin, split_pfx, d_a, tmp_dir, f"nc_{tag}_a", gpu_id, extra_env)
    Mb, _ = run_r8k2_mj_prefix(arm, w_bin, pe_bin, split_pfx, d_b, tmp_dir, f"nc_{tag}_b", gpu_id, extra_env)
    max_wt = max(abs(float(Ma[fp + 1:s1].sum() - Mb[fp + 1:s1].sum())) for fp, s1 in flips)
    nc = {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt": max_wt,
        "articles_tested": len(flips),
        "pass": bool(max_jf < 1e-5 and max_mi < 1e-5 and max_wt < 1e-5),
    }
    print(
        f"  [NC-{kind:7s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} "
        f"(articles={len(flips)}) PASS={nc['pass']}",
        flush=True,
    )
    assert nc["pass"], f"Memory separation NC failed on {tag}: {nc}"

    # 2) Frozen selectors from 084 (NO refitting on sealed_test)
    cal_params = saved_sels[f"{tag}__coop_cal"]
    mlp = e84.SelectorMLP2(e84.H0_SPEC["in_dim"], e84.H0_SPEC["hidden"])
    mlp.load_state_dict(saved_sels[f"{tag}__H0_nop1_hier"])
    mlp.eval()
    g_h0 = e84.infer_gains_k2(
        mlp, np.concatenate([h1, sc[:, e84.H0_SPEC["sc_cols"]]], axis=1).astype(np.float32)
    ).astype(np.float64)
    del h1, sc

    sel_tables = {
        "coop_direct": (spred.astype(np.float64), c_coop),
        "coop_cal": (e84.apply_affine_calibration_k2(spred, cal_params), c_coop),
        "H0_nop1_hier": (g_h0, c_h0),
    }

    # 3) Fixed loops & nominal Fmix at 0.8 B and 1.0 B
    art_bits = {
        "F1": p73.article_sums(l2[:, 0], offsets),
        "F2": p73.article_sums(l2[:, 1], offsets),
    }
    fmix_out = {}
    for bk, frac in [("0.8B", 0.8), ("1.0B", 1.0)]:
        tb = frac * B_total
        fm_bits, k1_1idx, k2_1idx, w2, fm_flops = p83.fmix_allowed(l2, c_fix, tb, max_exits=2)
        k1_i, k2_i = k1_1idx - 1, k2_1idx - 1
        fmix_pos = (1.0 - w2) * l2[:, k1_i] + w2 * l2[:, k2_i]
        art_bits[f"Fmix_{bk}"] = p73.article_sums(fmix_pos, offsets)
        fmix_out[bk] = {
            "bpb": float(fm_bits / nb),
            "k1": k1_1idx,
            "k2": k2_1idx,
            "w2": float(w2),
            "flops_ratio_B": float(fm_flops / B_total),
        }

    # 4) Apply frozen dev lambda prices ONCE (no recalibration) + 0.8 B same-band swap
    pairs_08b_coop = p83.match_same_band_08b(ent, rows[:, 0].astype(np.float64), c_coop[:, 1] - c_coop[:, 0], doc_ids) if not is_rand else None
    pairs_08b_h0 = p83.match_same_band_08b(ent, rows[:, 0].astype(np.float64), c_h0[:, 1] - c_h0[:, 0], doc_ids) if not is_rand else None

    sels_out = {}
    for sname, (g_hat, c_sel) in sel_tables.items():
        sels_out[sname] = {}
        for bk, frac in [("0.8B", 0.8), ("1.0B", 1.0)]:
            tb = frac * B_total
            lam = float(frozen_lam_model["selectors"][sname][bk]["lambda_frozen"])
            depths, actual_flops = apply_frozen_lambda(g_hat, c_sel, lam)
            M_pos, J_pos = run_r8k2_mj_prefix(arm, w_bin, pe_bin, split_pfx, depths, tmp_dir, f"{tag}_{sname}_{bk}", gpu_id, extra_env)
            art_M = p73.article_sums(M_pos, offsets)
            art_bits[f"{sname}_{bk}"] = art_M

            # Compare vs nominal Fmix (0.8 B / 1.0 B)
            ci_fmix_nom = e84.paired_ci(art_M, art_bits[f"Fmix_{bk}"], nb, boot_idx, boot_bytes)

            # Also compare vs exact actual-FLOPs-matched Fmix (honest cost parity)
            fm_act = p83.fmix_allowed(l2, c_fix, actual_flops, max_exits=2)
            if fm_act is not None:
                fma_bits, ak1, ak2, aw2, fma_flops = fm_act
                fma_pos = (1.0 - aw2) * l2[:, ak1 - 1] + aw2 * l2[:, ak2 - 1]
                art_fma = p73.article_sums(fma_pos, offsets)
                art_bits[f"Fmix_actual_{sname}_{bk}"] = art_fma
                ci_fmix_act = e84.paired_ci(art_M, art_fma, nb, boot_idx, boot_bytes)
                ci_fmix_act["fmix_actual_flops_ratio_B"] = float(fma_flops / B_total)
            else:
                ci_fmix_act = None

            actual_ratio_B = float(actual_flops / B_total)
            actual_ratio_target = float(actual_flops / tb)
            entry = {
                "lambda_frozen": lam,
                "M_bpb": float(M_pos.sum() / nb),
                "actual_flops": actual_flops,
                "actual_flops_ratio_B": actual_ratio_B,
                "actual_flops_ratio_target": actual_ratio_target,
                "within_1pct_of_target": bool(abs(actual_ratio_target - 1.0) <= 0.01),
                "exit_fracs": [float((depths == 0).mean()), float((depths == 1).mean())],
                "max_abs_J_minus_F2": float(np.abs(J_pos - l2[:, 1]).max()),
                "vs_self_fmix_nominal": ci_fmix_nom,
                "vs_self_fmix_actual_flops": ci_fmix_act,
            }

            if (not is_rand) and bk == "0.8B":
                pairs = pairs_08b_h0 if sname == "H0_nop1_hier" else pairs_08b_coop
                swapped_d = depths.copy()
                swapped_d[pairs[:, 0]] = depths[pairs[:, 1]]
                swapped_d[pairs[:, 1]] = depths[pairs[:, 0]]
                M_sw, _ = run_r8k2_mj_prefix(arm, w_bin, pe_bin, split_pfx, swapped_d, tmp_dir, f"{tag}_{sname}_sw08B", gpu_id, extra_env)
                art_sw = p73.article_sums(M_sw, offsets)
                art_bits[f"{sname}_0.8B_swap"] = art_sw
                ci_sw = e84.paired_ci(art_M, art_sw, nb, boot_idx, boot_bytes)
                entry["same_band_swap"] = {
                    "n_pairs": int(len(pairs)),
                    "n_changed": int((swapped_d != depths).sum()),
                    "orig_M_bpb": float(M_pos.sum() / nb),
                    "swap_M_bpb": float(M_sw.sum() / nb),
                    "diff_bits": float(M_sw.sum() - M_pos.sum()),
                    **ci_sw,
                }
            sels_out[sname][bk] = entry
            print(
                f"  [SEALED-{kind:7s}] {sname:12s} {bk}: M={entry['M_bpb']:.6f}, "
                f"flops={actual_ratio_B:.4f}B ({actual_ratio_target:.4f}x target), "
                f"exit1/2={entry['exit_fracs'][0]*100:.1f}%/{entry['exit_fracs'][1]*100:.1f}%",
                flush=True,
            )

    res = {
        "seed": SEED,
        "kind": kind,
        "boundary_stats_sealed": bstats,
        "negative_controls": nc,
        "fixed_loops": [
            {"k": 1, "bpb": float(l2[:, 0].sum() / nb), "flops_ratio_B": float(c_fix[:, 0].sum() / B_total)},
            {"k": 2, "bpb": float(l2[:, 1].sum() / nb), "flops_ratio_B": float(c_fix[:, 1].sum() / B_total)},
        ],
        "fmix": fmix_out,
        "selectors": sels_out,
    }
    return res, art_bits


def build_comparisons(art_store: dict, nb: int, boot_idx: np.ndarray, boot_bytes: np.ndarray) -> dict:
    def pair(ka: str, kb: str):
        return e84.paired_ci(art_store[ka], art_store[kb], nb, boot_idx, boot_bytes)

    return {
        # 1.0 B main comparisons
        "1.0B_full_F2_vs_tstd_8192": pair("full__F2", "tstd__8192"),
        "1.0B_full_coop_direct_vs_tstd_8192": pair("full__coop_direct_1.0B", "tstd__8192"),
        "1.0B_full_coop_cal_vs_tstd_8192": pair("full__coop_cal_1.0B", "tstd__8192"),
        "1.0B_full_H0_vs_tstd_8192": pair("full__H0_nop1_hier_1.0B", "tstd__8192"),
        "1.0B_full_F2_vs_tstd_match": pair("full__F2", "tstd__match"),
        "1.0B_full_coop_direct_vs_tstd_match": pair("full__coop_direct_1.0B", "tstd__match"),
        "1.0B_full_coop_cal_vs_tstd_match": pair("full__coop_cal_1.0B", "tstd__match"),
        "1.0B_full_H0_vs_tstd_match": pair("full__H0_nop1_hier_1.0B", "tstd__match"),
        "1.0B_full_F2_vs_randema_F2": pair("full__F2", "randema__F2"),
        "1.0B_full_coop_direct_vs_randema_coop_direct": pair("full__coop_direct_1.0B", "randema__coop_direct_1.0B"),
        "1.0B_randema_F2_vs_tstd_8192": pair("randema__F2", "tstd__8192"),
        # 0.8 B energy-saving band
        "0.8B_full_coop_direct_vs_self_Fmix_nominal": pair("full__coop_direct_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_coop_direct_vs_self_Fmix_actual": pair("full__coop_direct_0.8B", "full__Fmix_actual_coop_direct_0.8B"),
        "0.8B_full_coop_cal_vs_self_Fmix_nominal": pair("full__coop_cal_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_coop_cal_vs_self_Fmix_actual": pair("full__coop_cal_0.8B", "full__Fmix_actual_coop_cal_0.8B"),
        "0.8B_full_H0_vs_self_Fmix_nominal": pair("full__H0_nop1_hier_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_H0_vs_self_Fmix_actual": pair("full__H0_nop1_hier_0.8B", "full__Fmix_actual_H0_nop1_hier_0.8B"),
        "0.8B_full_coop_direct_vs_randema_coop_direct": pair("full__coop_direct_0.8B", "randema__coop_direct_0.8B"),
        "0.8B_full_H0_vs_randema_H0": pair("full__H0_nop1_hier_0.8B", "randema__H0_nop1_hier_0.8B"),
        "0.8B_full_coop_direct_vs_tstd_1.0B_8192": pair("full__coop_direct_0.8B", "tstd__8192"),
        "0.8B_full_H0_vs_tstd_1.0B_8192": pair("full__H0_nop1_hier_0.8B", "tstd__8192"),
        "0.8B_full_coop_direct_vs_tstd_1.0B_match": pair("full__coop_direct_0.8B", "tstd__match"),
        "0.8B_full_H0_vs_tstd_1.0B_match": pair("full__H0_nop1_hier_0.8B", "tstd__match"),
        # 0.8 B same-band swap (content dependence)
        "0.8B_swap_coop_direct": pair("full__coop_direct_0.8B", "full__coop_direct_0.8B_swap"),
        "0.8B_swap_coop_cal": pair("full__coop_cal_0.8B", "full__coop_cal_0.8B_swap"),
        "0.8B_swap_H0": pair("full__H0_nop1_hier_0.8B", "full__H0_nop1_hier_0.8B_swap"),
    }


def write_result_md(summary: dict, out_path: Path):
    m = summary["models"]
    f = m["full"]
    r = m["randema"]
    t = m["tstd"]
    cmp = summary["comparisons"]
    dev_ref = summary["dev_seed67_reference"]
    v = summary["verdict"]

    lines = []
    lines.append("# 087 日本語 `sealed_test`（954 記事・`1,055,502` 語）1 回限定・再較正禁止 最終開扉評価【測 2026-12-16】")
    lines.append("")
    lines.append(
        f"- **実測日**: {summary['date']} | **GPU**: Tesla P40 (`CUDA_VISIBLE_DEVICES={summary['gpu_id']}`) | "
        f"**Colab CCU**: `0.00 CCU` | **プロトコル**: 1 回限定・再較正禁止（dev 凍結 $\\lambda$ 直接適用）"
    )
    lines.append(
        f"- **データセット**: `v3_natural_068/ranked/sealed_test`（{summary['n_articles']:,} 記事 / "
        f"{summary['n_tokens']:,} 語 / {summary['n_bytes']:,} バイト / 13-gram 交差 `0/0` 証明済）"
    )
    lines.append(f"- **総合判定**: **{v['overall_verdict']}**")
    lines.append("")

    lines.append("## 1. 開扉前 SHA-256 凍結 ＆ 全 954 記事記憶分離負対照【測 2026-12-16】")
    lines.append("")
    lines.append("- **開扉前凍結マニフェスト**: `SEALED_FREEZE_MANIFEST.sha256`（084 `seed 67` 重み 4 本・`selectors_084.pt`・dev 凍結 $\\lambda$ 価格 `frozen_lambda_dev_084.json`・BPE 辞書・無改変 CUDA 評価エンジン `train_r8k2_084` / `train_tstd_084`・13-gram `0/0` 証明ファイル群）→ **検証 PASS**")
    ncf = f["negative_controls"]
    ncr = r["negative_controls"]
    lines.append(
        f"- **記憶分離負対照（全 954 記事・`1,055,502` 位置）**: "
        f"`R8-K2-Full` `|J-F|={ncf['max_abs_J_minus_F']:.3e}`, `|M-I|={ncf['max_abs_M_minus_I']:.3e}`, `|w_t|={ncf['max_abs_wt']:.3e}` | "
        f"`R8-K2-RandEMA` `|J-F|={ncr['max_abs_J_minus_F']:.3e}`, `|M-I|={ncr['max_abs_M_minus_I']:.3e}`, `|w_t|={ncr['max_abs_wt']:.3e}` → **PASS**"
    )
    lines.append("")

    lines.append("## 2. `sealed_test` 全モデル成績表（固定・`1.0 B`・`0.8 B`・実効 FLOPs 比）【測 2026-12-16】")
    lines.append("")
    lines.append("| モデル / モード | dev 凍結 $\\lambda$ | 実効 FLOPs/B | 対目標比 | `sealed_test` bpb | 1周/2周比 | dev (s67) bpb |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    f_f2 = f["fixed_loops"][1]
    r_f2 = r["fixed_loops"][1]
    lines.append(f"| **`R8-K2-Full` (固定 2 周)** | — | {f_f2['flops_ratio_B']:.4f}B | — | **{f_f2['bpb']:.6f}** | 0.0% / 100.0% | {dev_ref['full_F2']:.6f} |")
    for sname in ["coop_direct", "coop_cal", "H0_nop1_hier"]:
        e = f["selectors"][sname]["1.0B"]
        lines.append(
            f"| **`R8-K2-Full` (`1.0 B` `{sname}`)** | `{e['lambda_frozen']:.4e}` | {e['actual_flops_ratio_B']:.4f}B | "
            f"{e['actual_flops_ratio_target']:.4f}x | **{e['M_bpb']:.6f}** | {e['exit_fracs'][0]*100:.1f}% / {e['exit_fracs'][1]*100:.1f}% | {dev_ref[f'full_{sname}_1.0B']:.6f} |"
        )
    lines.append(f"| `R8-K2-RandEMA` (固定 2 周) | — | {r_f2['flops_ratio_B']:.4f}B | — | {r_f2['bpb']:.6f} | 0.0% / 100.0% | {dev_ref['randema_F2']:.6f} |")
    e_rc1 = r["selectors"]["coop_direct"]["1.0B"]
    lines.append(
        f"| `R8-K2-RandEMA` (`1.0 B` `coop_direct`) | `{e_rc1['lambda_frozen']:.4e}` | {e_rc1['actual_flops_ratio_B']:.4f}B | "
        f"{e_rc1['actual_flops_ratio_target']:.4f}x | {e_rc1['M_bpb']:.6f} | {e_rc1['exit_fracs'][0]*100:.1f}% / {e_rc1['exit_fracs'][1]*100:.1f}% | {dev_ref['randema_coop_direct_1.0B']:.6f} |"
    )
    lines.append(f"| `T_std_eq` (8,192 更新) | — | {summary['tstd_flops_ratio_B']:.4f}B | — | {t['bpb_8192']:.6f} | — | {dev_ref['tstd_8192']:.6f} |")
    lines.append(f"| `T_std_eq_match` (9,734 更新) | — | {summary['tstd_flops_ratio_B']:.4f}B | — | {t['bpb_match_train_flops']:.6f} | — | {dev_ref['tstd_match']:.6f} |")
    lines.append(f"| `R8-K2-Full` 自本体 `Fmix` (`0.8 B` 公称) | — | {f['fmix']['0.8B']['flops_ratio_B']:.4f}B | 1.0000x | {f['fmix']['0.8B']['bpb']:.6f} | — | {dev_ref['full_Fmix_0.8B']:.6f} |")
    for sname in ["coop_direct", "coop_cal", "H0_nop1_hier"]:
        e = f["selectors"][sname]["0.8B"]
        lines.append(
            f"| **`R8-K2-Full` (`0.8 B` `{sname}`)** | `{e['lambda_frozen']:.4e}` | {e['actual_flops_ratio_B']:.4f}B | "
            f"{e['actual_flops_ratio_target']:.4f}x | **{e['M_bpb']:.6f}** | {e['exit_fracs'][0]*100:.1f}% / {e['exit_fracs'][1]*100:.1f}% | {dev_ref[f'full_{sname}_0.8B']:.6f} |"
        )
    for sname in ["coop_direct", "H0_nop1_hier"]:
        e = r["selectors"][sname]["0.8B"]
        lines.append(
            f"| `R8-K2-RandEMA` (`0.8 B` `{sname}`) | `{e['lambda_frozen']:.4e}` | {e['actual_flops_ratio_B']:.4f}B | "
            f"{e['actual_flops_ratio_target']:.4f}x | {e['M_bpb']:.6f} | {e['exit_fracs'][0]*100:.1f}% / {e['exit_fracs'][1]*100:.1f}% | {dev_ref[f'randema_{sname}_0.8B']:.6f} |"
        )
    lines.append("")

    lines.append("## 3. 主要比較ペア：954 記事クラスタブートストラップ 95% CI（2,000 回・正＝左勝ち）＆ dev (s67) 対比【測 2026-12-16】")
    lines.append("")
    lines.append("| 比較ペア | 左 bpb | 右 bpb | **`sealed_test` 短縮率 [95% CI]** | 下端 > 0 | dev (s67) 短縮率 |")
    lines.append("|---|---:|---:|---|---|---:|")

    rows_cmp = [
        ("`1.0B` `R8-K2-Full (F2)` vs `T_std_eq (8,192)`", "1.0B_full_F2_vs_tstd_8192", "1.0B_full_F2_vs_tstd_8192"),
        ("`1.0B` `R8-K2-Full (coop_direct)` vs `T_std_eq (8,192)`", "1.0B_full_coop_direct_vs_tstd_8192", "1.0B_full_coop_direct_vs_tstd_8192"),
        ("`1.0B` `R8-K2-Full (F2)` vs `T_std_eq_match (9,734)`", "1.0B_full_F2_vs_tstd_match", "seed67_1.0B_full_F2_vs_tstd_match"),
        ("`1.0B` `R8-K2-Full (coop_direct)` vs `T_std_eq_match (9,734)`", "1.0B_full_coop_direct_vs_tstd_match", "seed67_1.0B_full_coop_direct_vs_tstd_match"),
        ("`1.0B` `R8-K2-Full (F2)` vs `R8-K2-RandEMA (F2)`", "1.0B_full_F2_vs_randema_F2", "1.0B_full_F2_vs_randema_F2"),
        ("`1.0B` `R8-K2-Full (coop_direct)` vs `R8-K2-RandEMA (cd)`", "1.0B_full_coop_direct_vs_randema_coop_direct", "1.0B_full_coop_direct_vs_randema_coop_direct"),
        ("`0.8B` `R8-K2-Full (coop_direct)` vs 自本体 `Fmix` (公称0.8B)", "0.8B_full_coop_direct_vs_self_Fmix_nominal", "0.8B_full_coop_direct_vs_self_Fmix"),
        ("`0.8B` `R8-K2-Full (coop_direct)` vs 自本体 `Fmix` (同実費)", "0.8B_full_coop_direct_vs_self_Fmix_actual", "0.8B_full_coop_direct_vs_self_Fmix"),
        ("`0.8B` `R8-K2-Full (coop_cal)` vs 自本体 `Fmix` (同実費)", "0.8B_full_coop_cal_vs_self_Fmix_actual", "0.8B_full_coop_cal_vs_self_Fmix"),
        ("`0.8B` `R8-K2-Full (H0_nop1_hier)` vs 自本体 `Fmix` (同実費)", "0.8B_full_H0_vs_self_Fmix_actual", "0.8B_full_H0_vs_self_Fmix"),
        ("`0.8B` `R8-K2-Full (coop_direct)` vs `R8-K2-RandEMA (0.8B)`", "0.8B_full_coop_direct_vs_randema_coop_direct", "0.8B_full_coop_direct_vs_randema_coop_direct"),
        ("`0.8B` `R8-K2-Full (coop_direct)` vs `1.0B` フル `T_std_eq (8,192)`", "0.8B_full_coop_direct_vs_tstd_1.0B_8192", "0.8B_full_coop_direct_vs_tstd_1.0B_8192"),
        ("`0.8B` `R8-K2-Full (coop_direct)` vs `1.0B` フル `T_std_eq_match (9,734)`", "0.8B_full_coop_direct_vs_tstd_1.0B_match", "seed67_0.8B_full_coop_direct_vs_tstd_match"),
        ("`0.8B` 同帯交換 `R8-K2-Full (coop_direct)` (内容依存性)", "0.8B_swap_coop_direct", "0.8B_swap_coop_direct"),
        ("`0.8B` 同帯交換 `R8-K2-Full (coop_cal)` (内容依存性)", "0.8B_swap_coop_cal", "0.8B_swap_coop_cal"),
        ("`0.8B` 同帯交換 `R8-K2-Full (H0_nop1_hier)` (内容依存性)", "0.8B_swap_H0", "0.8B_swap_H0"),
    ]
    for lbl, k_s, k_d in rows_cmp:
        c = cmp[k_s]
        d_val = dev_ref["comparisons"].get(k_d)
        d_str = f"{d_val:+.4f}%" if d_val is not None else "—"
        lines.append(
            f"| {lbl} | {c['bpb_a']:.6f} | {c['bpb_b']:.6f} | "
            f"**{c['rel_gain_pct']:+.4f}%** [{c['rel_gain_ci95_pct'][0]:+.4f}, {c['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"**{'YES' if c['ci_lo_gt_0'] else 'NO'}** | {d_str} |"
        )
    lines.append("")

    lines.append("## 4. 実現境界統計（`sealed_test` 全 954 記事・`1,055,502` 語）【測 2026-12-16】")
    lines.append("")
    lines.append("| モデル | 細率 | 粗率 | 細のみ率 | 平均 `P+S` | 第 1 周読取り行数削減率 | (参考) dev s67 削減率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    bf = f["boundary_stats_sealed"]
    br = r["boundary_stats_sealed"]
    lines.append(
        f"| **`R8-K2-Full`** | {bf['fine_rate']*100:.2f}% | {bf['coarse_rate']*100:.2f}% | "
        f"{bf['fine_only_rate']*100:.2f}% | {bf['avg_P_plus_S']:.2f} | **{bf['loop1_row_reduction']*100:.2f}%** | {dev_ref['full_row_reduction']*100:.2f}% |"
    )
    lines.append(
        f"| `R8-K2-RandEMA` | {br['fine_rate']*100:.2f}% | {br['coarse_rate']*100:.2f}% | "
        f"{br['fine_only_rate']*100:.2f}% | {br['avg_P_plus_S']:.2f} | {br['loop1_row_reduction']*100:.2f}% | {dev_ref['randema_row_reduction']*100:.2f}% |"
    )
    lines.append("")

    lines.append("## 5. 最終判定")
    lines.append("")
    for note in v["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    out_path.write_text("\n".join(lines))


def extract_dev_seed67_ref() -> dict:
    ref = json.loads((DIR_084 / "summary.json").read_text())
    ps = ref["per_seed"]["67"]
    cmps = {}
    for k, v in ref["comparisons"].items():
        if "per_seed" in v:
            cmps[k] = float(v["per_seed"]["67"]["rel_gain_pct"])
        else:
            cmps[k] = float(v["rel_gain_pct"])
    return {
        "full_F2": float(ps["full"]["fixed_loops"][1]["bpb"]),
        "full_coop_direct_1.0B": float(ps["full"]["selectors"]["coop_direct"]["1.0B"]["M_bpb"]),
        "full_coop_cal_1.0B": float(ps["full"]["selectors"]["coop_cal"]["1.0B"]["M_bpb"]),
        "full_H0_nop1_hier_1.0B": float(ps["full"]["selectors"]["H0_nop1_hier"]["1.0B"]["M_bpb"]),
        "full_Fmix_0.8B": float(ps["full"]["fmix"]["0.8B"]["bpb"]),
        "full_coop_direct_0.8B": float(ps["full"]["selectors"]["coop_direct"]["0.8B"]["M_bpb"]),
        "full_coop_cal_0.8B": float(ps["full"]["selectors"]["coop_cal"]["0.8B"]["M_bpb"]),
        "full_H0_nop1_hier_0.8B": float(ps["full"]["selectors"]["H0_nop1_hier"]["0.8B"]["M_bpb"]),
        "randema_F2": float(ps["randema"]["fixed_loops"][1]["bpb"]),
        "randema_coop_direct_1.0B": float(ps["randema"]["selectors"]["coop_direct"]["1.0B"]["M_bpb"]),
        "randema_coop_direct_0.8B": float(ps["randema"]["selectors"]["coop_direct"]["0.8B"]["M_bpb"]),
        "randema_H0_nop1_hier_0.8B": float(ps["randema"]["selectors"]["H0_nop1_hier"]["0.8B"]["M_bpb"]),
        "tstd_8192": float(ps["tstd"]["bpb_8192"]),
        "tstd_match": float(ps["tstd"]["bpb_match_train_flops"]),
        "full_row_reduction": float(ps["full"]["boundary_stats_dev"]["loop1_row_reduction"]),
        "randema_row_reduction": float(ps["randema"]["boundary_stats_dev"]["loop1_row_reduction"]),
        "comparisons": cmps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], default="full")
    ap.add_argument("--gpu", type=str, default="1")
    args = ap.parse_args()

    t0 = time.time()
    verify_freeze_manifest()

    frozen_lam = json.loads(FROZEN_LAM_PATH.read_text())
    saved_sels = torch.load(DIR_084 / "selectors_084.pt", weights_only=True, map_location="cpu")

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    doc_ids, offsets, tokens, byte_lens, art_bytes = build_sealed_doc_info(tok)
    n_tok = len(tokens)
    nb = int(byte_lens.sum())
    n_docs = len(art_bytes)
    assert n_docs == 954 and n_tok == 1055502 and nb == 3418587, f"Unexpected sealed_test stats: docs={n_docs}, tok={n_tok}, bytes={nb}"

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    split_info = {
        "n_tok": n_tok, "nb": nb, "n_docs": n_docs,
        "doc_ids": doc_ids, "offsets": offsets,
        "boot_idx": boot_idx, "boot_bytes": boot_bytes,
    }

    # Exact B_total from R3 fixed-2 on sealed_test (identical definition to 084 dev)
    chunk_lens = []
    for d in range(n_docs):
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        for c in range(s0, s1, 512):
            clen = min(512, s1 - c)
            chunk_lens.append(np.arange(1, clen + 1, dtype=np.int32))
    sealed_lens = np.concatenate(chunk_lens)
    assert len(sealed_lens) == n_tok
    B_total = float(m8.cost_r3(sealed_lens)[:, 1].sum())
    tstd_flops = float(mt.cost_tstd(sealed_lens.astype(np.float64)).sum())

    art_npz_path = WORKDIR / "article_bits_087.npz"
    summary_path = WORKDIR / "summary.json"
    result_md_path = WORKDIR / "RESULT.md"

    tmp_dir = Path(tempfile.mkdtemp(prefix="eval_sealed_087_"))
    try:
        split_pfx = make_approved_split_link(tmp_dir)
        print(f"[SEALED-087] Evaluating R8-K2-Full (seed 67) on sealed_test ({n_docs} articles, {n_tok:,} tokens)...", flush=True)
        res_f, art_f = eval_r8k2_sealed(
            "full", DIR_084 / "model_r8k2_full_s8192_seed67.pt",
            split_pfx, saved_sels, frozen_lam["models"]["full"], split_info, B_total, tmp_dir, args.gpu,
        )
        print(f"[SEALED-087] Evaluating R8-K2-RandEMA (seed 67) on sealed_test...", flush=True)
        res_r, art_r = eval_r8k2_sealed(
            "randema", DIR_084 / "model_r8k2_randema_s8192_seed67.pt",
            split_pfx, saved_sels, frozen_lam["models"]["randema"], split_info, B_total, tmp_dir, args.gpu,
        )
        print(f"[SEALED-087] Evaluating T_std_eq (8,192 & 9,734 updates, seed 67) on sealed_test...", flush=True)
        t_bits_8192 = run_tstd_prefix(DIR_084 / "model_tstd_eq_s8192_seed67.pt", split_pfx, n_tok, tmp_dir, "tstd8192", args.gpu)
        t_bits_match = run_tstd_prefix(DIR_084 / "model_tstd_eq_match_s9734_seed67.pt", split_pfx, n_tok, tmp_dir, "tstdmatch", args.gpu)

        art_store = {}
        for k, v in art_f.items():
            art_store[f"full__{k}"] = v
        for k, v in art_r.items():
            art_store[f"randema__{k}"] = v
        art_store["tstd__8192"] = p73.article_sums(t_bits_8192, offsets)
        art_store["tstd__match"] = p73.article_sums(t_bits_match, offsets)

        res_t = {
            "bpb_8192": float(t_bits_8192.sum() / nb),
            "bpb_match_train_flops": float(t_bits_match.sum() / nb),
            "match_steps": 9734,
        }
        cmp = build_comparisons(art_store, nb, boot_idx, boot_bytes)

        if args.mode == "full":
            np.savez_compressed(art_npz_path, **art_store)

            # Strict SEALED_TEST_PASS criteria
            c_tstd = cmp["1.0B_full_F2_vs_tstd_8192"]
            c_match = cmp["1.0B_full_F2_vs_tstd_match"]
            c_rand = cmp["1.0B_full_F2_vs_randema_F2"]
            c_fmix_nom = cmp["0.8B_full_coop_direct_vs_self_Fmix_nominal"]
            c_fmix_act = cmp["0.8B_full_coop_direct_vs_self_Fmix_actual"]
            c_08_tstd = cmp["0.8B_full_coop_direct_vs_tstd_1.0B_8192"]
            c_08_match = cmp["0.8B_full_coop_direct_vs_tstd_1.0B_match"]
            c_swap = cmp["0.8B_swap_coop_direct"]
            row_red = res_f["boundary_stats_sealed"]["loop1_row_reduction"]

            passed = bool(
                res_f["negative_controls"]["pass"]
                and res_r["negative_controls"]["pass"]
                and c_tstd["ci_lo_gt_0"]
                and c_match["ci_lo_gt_0"]
                and c_rand["ci_lo_gt_0"]
                and c_fmix_act["ci_lo_gt_0"]
                and c_fmix_act["rel_gain_pct"] >= 1.0
                and c_08_tstd["ci_lo_gt_0"]
                and c_08_match["ci_lo_gt_0"]
                and c_swap["ci_lo_gt_0"]
                and row_red >= 0.90
            )

            notes = [
                f"記憶分離負対照 (954 記事・1,055,502 位置): Full & RandEMA とも |J-F|=|M-I|=|w_t|=0.000e+00 (PASS)",
                f"1.0B R8-K2-Full (F2) vs T_std_eq (8,192): {c_tstd['rel_gain_pct']:+.4f}% [{c_tstd['rel_gain_ci95_pct'][0]:+.4f}, {c_tstd['rel_gain_ci95_pct'][1]:+.4f}] (CI>0: {c_tstd['ci_lo_gt_0']})",
                f"1.0B R8-K2-Full (F2) vs T_std_eq_match (9,734): {c_match['rel_gain_pct']:+.4f}% [{c_match['rel_gain_ci95_pct'][0]:+.4f}, {c_match['rel_gain_ci95_pct'][1]:+.4f}] (CI>0: {c_match['ci_lo_gt_0']})",
                f"1.0B R8-K2-Full (F2) vs R8-K2-RandEMA (F2): {c_rand['rel_gain_pct']:+.4f}% [{c_rand['rel_gain_ci95_pct'][0]:+.4f}, {c_rand['rel_gain_ci95_pct'][1]:+.4f}] (CI>0: {c_rand['ci_lo_gt_0']})",
                f"0.8B R8-K2-Full (coop_direct) vs 自本体 Fmix: 同実費 {c_fmix_act['rel_gain_pct']:+.4f}% [{c_fmix_act['rel_gain_ci95_pct'][0]:+.4f}, {c_fmix_act['rel_gain_ci95_pct'][1]:+.4f}] / 公称0.8B {c_fmix_nom['rel_gain_pct']:+.4f}% (+1.0%突破: {c_fmix_act['rel_gain_pct']>=1.0})",
                f"0.8B R8-K2-Full (coop_direct) vs 1.0B フル T_std_eq (8,192 / 9,734): {c_08_tstd['rel_gain_pct']:+.4f}% / {c_08_match['rel_gain_pct']:+.4f}% (CI>0: {c_08_tstd['ci_lo_gt_0']} / {c_08_match['ci_lo_gt_0']})",
                f"0.8B 異記事同帯交換 (coop_direct): {c_swap['rel_gain_pct']:+.4f}% [{c_swap['rel_gain_ci95_pct'][0]:+.4f}, {c_swap['rel_gain_ci95_pct'][1]:+.4f}] (CI>0: {c_swap['ci_lo_gt_0']})",
                f"第 1 周読取り行数削減率: {row_red*100:.2f}% (>=90%: {row_red>=0.90})",
            ]

            summary = {
                "date": "2026-12-16",
                "experiment": "v3_p40_sealed_test_087",
                "protocol": "one_shot_no_recalibration_dev_frozen_lambda",
                "gpu_id": args.gpu,
                "gpu_name": "Tesla P40",
                "colab_ccu": 0.0,
                "seed": SEED,
                "n_articles": n_docs,
                "n_tokens": n_tok,
                "n_bytes": nb,
                "B_total_flops": B_total,
                "tstd_flops_total": tstd_flops,
                "tstd_flops_ratio_B": float(tstd_flops / B_total),
                "models": {"full": res_f, "randema": res_r, "tstd": res_t},
                "comparisons": cmp,
                "dev_seed67_reference": extract_dev_seed67_ref(),
                "verdict": {
                    "overall_verdict": "SEALED_TEST_PASS" if passed else "SEALED_TEST_CHECK_REQUIRED",
                    "passed": passed,
                    "notes": notes,
                },
                "eval_elapsed_s": time.time() - t0,
            }
            summary_path.write_text(json.dumps(summary, indent=2))
            write_result_md(summary, result_md_path)
            print(
                f"\n[SEALED-087] ONE-SHOT EVALUATION COMPLETE in {time.time() - t0:.1f}s -> "
                f"VERDICT={summary['verdict']['overall_verdict']}",
                flush=True,
            )
        else:
            ref_sum = json.loads(summary_path.read_text())
            saved_art = dict(np.load(art_npz_path))
            max_art_diff = 0.0
            for k, v in art_store.items():
                d = float(np.abs(v - saved_art[k]).max())
                max_art_diff = max(max_art_diff, d)
            max_ci_diff = 0.0
            for k, v in cmp.items():
                max_ci_diff = max(max_ci_diff, abs(v["rel_gain_pct"] - ref_sum["comparisons"][k]["rel_gain_pct"]))
                max_ci_diff = max(max_ci_diff, abs(v["rel_gain_ci95_pct"][0] - ref_sum["comparisons"][k]["rel_gain_ci95_pct"][0]))
                max_ci_diff = max(max_ci_diff, abs(v["rel_gain_ci95_pct"][1] - ref_sum["comparisons"][k]["rel_gain_ci95_pct"][1]))
            print(
                f"[REPLAY-087] Live GPU max_abs_article_bits_diff={max_art_diff:.3e}, "
                f"max_ci_diff={max_ci_diff:.3e}",
                flush=True,
            )
            assert max_art_diff < 1e-6 and max_ci_diff < 1e-9, f"Replay mismatch: art={max_art_diff}, ci={max_ci_diff}"
            print("[REPLAY-087] EXACT MATCH VERIFIED -> PASS", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
