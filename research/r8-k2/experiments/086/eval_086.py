#!/usr/bin/env python3
"""086 Full Dev Evaluation, Negative Controls, 2,000-Resample Paired Bootstrap, Same-Band Swap & --replay.
Evaluates en_wiki and py_code INDEPENDENTLY (never hiding a loss via cross-domain averaging).
Reuses 084 verified C++20/CUDA binaries and model definitions directly.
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
DIR_084 = Path(__file__).resolve().parent.parent / "084"
WORKDIR = Path(__file__).resolve().parent
TMP_DATA_DIR = Path("/tmp/r8k2_086_data")
TMP_MODEL_DIR = Path("/tmp/r8k2_086_models")

BIN_R8K2 = DIR_084 / "train_r8k2_084"
BIN_TSTD = DIR_084 / "train_tstd_084"

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_082, DIR_083, DIR_084):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import eval_082 as e82  # noqa: E402
import part1_audit_083 as p83  # noqa: E402
import model_r8k2_084 as m8  # noqa: E402
import model_tstd_084 as mt  # noqa: E402
import eval_084 as e84  # noqa: E402

DOMAINS = ["en_wiki", "py_code"]
SEED = 67
BOOT_N = 2000
BOOT_SEED = 20261216
SEL_EPOCHS = 8
H0_SPEC = {"in_dim": 260, "hidden": 64, "sc_cols": [3, 4, 5, 6]}


def build_doc_info_local(data_dir: Path, split_name: str, tok: Tokenizer):
    data_t, off_t = m8.read(data_dir, split_name)
    data_np = data_t.numpy()
    off_np = off_t.numpy()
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


def run_gpu(cmd: list[str], gpu_id: str = "0", extra_env: dict | None = None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, env=env, check=True)


def run_r8k2_ext(arm: str, w_bin: Path, pe_bin: Path, split_prefix: Path, n_tok: int, tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None):
    pfx = tmp_dir / f"ext_{tag}"
    paths = [Path(f"{pfx}_{s}") for s in ("l2.f64", "h1.f32", "sc.f32", "ent.f64", "rows.i32", "cls.u8", "scoop.f32")]
    run_gpu([
        str(BIN_R8K2), "--extract", arm, str(w_bin), str(pe_bin),
        str(split_prefix), *[str(p) for p in paths],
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


def run_r8k2_mj(arm: str, w_bin: Path, pe_bin: Path, dev_prefix: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None):
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    (depths_0idx.astype(np.uint8) + 1).tofile(p_dep)
    run_gpu([
        str(BIN_R8K2), "--eval-mj", arm, str(w_bin), str(pe_bin),
        str(dev_prefix), str(p_dep), str(p_m), str(p_j),
    ], gpu_id=gpu_id, extra_env=extra_env)
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def run_tstd_dev(pt_path: Path, dev_prefix: Path, n_dev: int, tmp_dir: Path, tag: str, gpu_id: str, seed: int) -> np.ndarray:
    net = mt.TStdEqNet(seed=seed).float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = tmp_dir / f"{tag}_w.bin"
    pe_bin = tmp_dir / f"{tag}_pe.bin"
    out_b = tmp_dir / f"{tag}_bits.f64"
    net.flatten_params().tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    run_gpu([str(BIN_TSTD), "--eval-dev", str(w_bin), str(pe_bin), str(dev_prefix), str(out_b)], gpu_id=gpu_id)
    bits = np.fromfile(out_b, dtype=np.float64)
    assert len(bits) == n_dev
    for p in (w_bin, pe_bin, out_b):
        p.unlink(missing_ok=True)
    return bits


def eval_r8k2_model(
    domain: str,
    kind: str,
    pt_path: Path,
    mode: str,
    saved_sels: dict,
    new_sels: dict,
    dev_info: dict,
    dev_prefix: Path,
    train_sel_prefix: Path | None,
    n_train: int,
    B_total: float,
    tmp_dir: Path,
    gpu_id: str,
) -> tuple[dict, dict]:
    is_rand = (kind == "randema")
    arm = "r8k2_randema_full" if is_rand else "r8k2_full"
    tag = f"{domain}_{kind}_s{SEED}"
    haz_bin = WORKDIR / "data" / domain / "rand_hazard_train_main.bin"
    extra_env = {"R8_HAZARD_BIN": str(haz_bin), "R8_RAND_SEED": str(SEED)} if is_rand else None

    n_dev = dev_info["n_dev"]
    nb_dev = dev_info["nb_dev"]
    n_docs = dev_info["n_docs"]
    dev_doc_ids = dev_info["dev_doc_ids"]
    dev_offsets = dev_info["dev_offsets"]
    boot_idx = dev_info["boot_idx"]
    boot_bytes = dev_info["boot_bytes"]

    w_bin, pe_bin = e84.export_r8k2_weights(pt_path, tmp_dir, tag, SEED)
    l2, h1, sc, ent, rows, cls, spred = run_r8k2_ext(arm, w_bin, pe_bin, dev_prefix, n_dev, tmp_dir, f"{tag}_dev", gpu_id, extra_env)
    bstats = e82.compute_boundary_stats_from_cls(cls, dev_offsets, rows)
    c_fix = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="none")
    c_coop = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="coop1")
    c_h0 = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="h0")

    # 1) Post-training memory-separation negative control
    rng_nc = np.random.default_rng(8600 + (100 if domain == "py_code" else 0) + (50 if is_rand else 0))
    rand_d0 = rng_nc.integers(0, 2, size=n_dev, dtype=np.int64)
    M_nc, J_nc = run_r8k2_mj(arm, w_bin, pe_bin, dev_prefix, rand_d0, tmp_dir, f"nc_{tag}_r", gpu_id, extra_env)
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
    Ma, _ = run_r8k2_mj(arm, w_bin, pe_bin, dev_prefix, d_a, tmp_dir, f"nc_{tag}_a", gpu_id, extra_env)
    Mb, _ = run_r8k2_mj(arm, w_bin, pe_bin, dev_prefix, d_b, tmp_dir, f"nc_{tag}_b", gpu_id, extra_env)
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
        assert train_sel_prefix is not None
        tr_l2, tr_h1, tr_sc, _, _, _, tr_spred = run_r8k2_ext(arm, w_bin, pe_bin, train_sel_prefix, n_train, tmp_dir, f"{tag}_tr", gpu_id, extra_env)
        tr_gains = (tr_l2[:, :1] - tr_l2).astype(np.float32)
        cal_params = e84.fit_affine_calibration_k2(tr_spred, tr_gains)
        new_sels[cal_key] = cal_params
        x_tr_h0 = np.concatenate([tr_h1, tr_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
        mlp = e84.train_selector_k2(x_tr_h0, tr_gains, hidden=H0_SPEC["hidden"], epochs=SEL_EPOCHS, seed=86 + (10 if domain == "py_code" else 0))
        del x_tr_h0
        new_sels[h0_key] = mlp.state_dict()
    else:
        cal_params = saved_sels[cal_key]
        mlp = e84.SelectorMLP2(H0_SPEC["in_dim"], H0_SPEC["hidden"])
        mlp.load_state_dict(saved_sels[h0_key])
        mlp.eval()

    g_h0 = e84.infer_gains_k2(mlp, np.concatenate([h1, sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32)).astype(np.float64)
    sel_tables = {
        "coop_direct": (spred.astype(np.float64), c_coop),
        "coop_cal": (e84.apply_affine_calibration_k2(spred, cal_params), c_coop),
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
            M_pos, J_pos = run_r8k2_mj(arm, w_bin, pe_bin, dev_prefix, depths, tmp_dir, f"{tag}_{sname}_{bk}", gpu_id, extra_env)
            art_M = p73.article_sums(M_pos, dev_offsets)
            art_bits[f"{sname}_{bk}"] = art_M
            ci_fmix = e84.paired_ci(art_M, art_bits[f"Fmix_{bk}"], nb_dev, boot_idx, boot_bytes)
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
                M_sw, _ = run_r8k2_mj(arm, w_bin, pe_bin, dev_prefix, swapped_d, tmp_dir, f"{tag}_{sname}_sw08B", gpu_id, extra_env)
                art_sw = p73.article_sums(M_sw, dev_offsets)
                art_bits[f"{sname}_0.8B_swap"] = art_sw
                ci_sw = e84.paired_ci(art_M, art_sw, nb_dev, boot_idx, boot_bytes)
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
        "domain": domain,
        "kind": kind,
        "seed": SEED,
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


def build_domain_comparisons(domain: str, art_store: dict, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray) -> dict:
    def p(ka: str, kb: str):
        return e84.paired_ci(art_store[f"{domain}__{ka}"], art_store[f"{domain}__{kb}"], nb_dev, boot_idx, boot_bytes)

    return {
        # 1.0 B main point
        "1.0B_full_F2_vs_tstd_8192": p("full__F2", "tstd__8192"),
        "1.0B_full_F2_vs_tstd_9734": p("full__F2", "tstd__9734"),
        "1.0B_full_coop_direct_vs_tstd_8192": p("full__coop_direct_1.0B", "tstd__8192"),
        "1.0B_full_coop_direct_vs_tstd_9734": p("full__coop_direct_1.0B", "tstd__9734"),
        "1.0B_full_F2_vs_randema_F2": p("full__F2", "randema__F2"),
        "1.0B_full_coop_direct_vs_randema_coop_direct": p("full__coop_direct_1.0B", "randema__coop_direct_1.0B"),
        "1.0B_randema_F2_vs_tstd_8192": p("randema__F2", "tstd__8192"),
        # 0.8 B energy-saving band
        "0.8B_full_coop_direct_vs_self_Fmix": p("full__coop_direct_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_coop_cal_vs_self_Fmix": p("full__coop_cal_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_H0_vs_self_Fmix": p("full__H0_nop1_hier_0.8B", "full__Fmix_0.8B"),
        "0.8B_full_coop_direct_vs_randema_coop_direct": p("full__coop_direct_0.8B", "randema__coop_direct_0.8B"),
        "0.8B_full_H0_vs_randema_H0": p("full__H0_nop1_hier_0.8B", "randema__H0_nop1_hier_0.8B"),
        "0.8B_full_coop_direct_vs_tstd_1.0B_8192": p("full__coop_direct_0.8B", "tstd__8192"),
        "0.8B_full_coop_direct_vs_tstd_1.0B_9734": p("full__coop_direct_0.8B", "tstd__9734"),
        "0.8B_full_H0_vs_tstd_1.0B_8192": p("full__H0_nop1_hier_0.8B", "tstd__8192"),
        "0.8B_full_H0_vs_tstd_1.0B_9734": p("full__H0_nop1_hier_0.8B", "tstd__9734"),
        # 0.8 B same-band swap (content dependence)
        "0.8B_swap_coop_direct": p("full__coop_direct_0.8B", "full__coop_direct_0.8B_swap"),
        "0.8B_swap_coop_cal": p("full__coop_cal_0.8B", "full__coop_cal_0.8B_swap"),
        "0.8B_swap_H0": p("full__H0_nop1_hier_0.8B", "full__H0_nop1_hier_0.8B_swap"),
    }


def judge_domain(domain: str, dres: dict) -> dict:
    cmp = dres["comparisons"]
    bf = dres["models"]["full"]["boundary_stats_dev"]
    nc_ok = dres["models"]["full"]["negative_controls"]["pass"] and dres["models"]["randema"]["negative_controls"]["pass"]
    win_tstd_8192 = cmp["1.0B_full_F2_vs_tstd_8192"]["ci_lo_gt_0"]
    win_tstd_9734 = cmp["1.0B_full_F2_vs_tstd_9734"]["ci_lo_gt_0"]
    win_rand = cmp["1.0B_full_F2_vs_randema_F2"]["ci_lo_gt_0"]
    win_fmix_cd = cmp["0.8B_full_coop_direct_vs_self_Fmix"]["ci_lo_gt_0"] and (cmp["0.8B_full_coop_direct_vs_self_Fmix"]["rel_gain_pct"] >= 1.0)
    win_fmix_h0 = cmp["0.8B_full_H0_vs_self_Fmix"]["ci_lo_gt_0"] and (cmp["0.8B_full_H0_vs_self_Fmix"]["rel_gain_pct"] >= 1.0)
    win_swap_cd = cmp["0.8B_swap_coop_direct"]["ci_lo_gt_0"]
    win_08_tstd = cmp["0.8B_full_coop_direct_vs_tstd_1.0B_8192"]["ci_lo_gt_0"]
    win_08_tstd_m = cmp["0.8B_full_coop_direct_vs_tstd_1.0B_9734"]["ci_lo_gt_0"]
    row_red_ok = bf["loop1_row_reduction"] >= 0.85

    passed = bool(nc_ok and win_tstd_8192 and win_tstd_9734 and win_rand and (win_fmix_cd or win_fmix_h0) and win_swap_cd)
    return {
        "domain": domain,
        "verdict": "PASS" if passed else "PARTIAL_OR_CHECK",
        "nc_pass": nc_ok,
        "1.0B_win_tstd_8192_ci_gt_0": win_tstd_8192,
        "1.0B_win_tstd_9734_ci_gt_0": win_tstd_9734,
        "1.0B_win_randema_ci_gt_0": win_rand,
        "0.8B_fmix_gt_1pct_coop_direct": win_fmix_cd,
        "0.8B_fmix_gt_1pct_H0": win_fmix_h0,
        "0.8B_swap_content_dep_ci_gt_0": win_swap_cd,
        "0.8B_win_tstd_1.0B_8192_ci_gt_0": win_08_tstd,
        "0.8B_win_tstd_1.0B_9734_ci_gt_0": win_08_tstd_m,
        "loop1_row_reduction_pct": round(bf["loop1_row_reduction"] * 100.0, 2),
        "row_red_ge_85pct": row_red_ok,
    }


def write_result_md(summary: dict, out_path: Path):
    lines = []
    lines.append("# 086 `R8-K2` 英語 Wikipedia ＋ 公開 Python ソースコード独立追試【測 2026-12-16】")
    lines.append("")
    lines.append(f"- **実測日**: {summary['date']} | **GPU**: 2x Tesla P40 (GPU 0: `en_wiki`, GPU 1: `py_code`) | **Colab CCU**: `0.00 CCU` | **`sealed_test` 接触**: なし（`false`）")
    lines.append(f"- **総合判定**: **{summary['overall_verdict']['verdict']}**（`en_wiki`: **{summary['domains']['en_wiki']['verdict']['verdict']}**, `py_code`: **{summary['domains']['py_code']['verdict']['verdict']}**）")
    lines.append(f"- **次工程（`sealed_test` 1 回開扉＋論文執筆）進行可否**: **{summary['overall_verdict']['ready_for_sealed_test_and_paper']}**")
    lines.append("")

    lines.append("## 1. 2 領域データ統計・衛生検証 ＆ 記憶分離負対照【測 2026-12-16】")
    lines.append("")
    lines.append("| 領域 | ソース / ライセンス | `train_main` 固有語数 (延べ露出) | `train_sel` | `dev` 記事 / 語 / バイト | 13-gram 交差 | バイト復元 | 記憶分離負対照 (`Full` / `RandEMA`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for dom in DOMAINS:
        dm = summary["domains"][dom]
        ds = dm["data_summary"]
        sp = ds["splits"]
        ncf = dm["models"]["full"]["negative_controls"]
        ncr = dm["models"]["randema"]["negative_controls"]
        pairs_ok = all(all(x == 0 for x in v.values()) if isinstance(v, dict) else (v == [0, 0]) for v in ds["pairs_13gram"].values())
        exposed = 8192 * 4096
        lines.append(
            f"| **`{dom}`** | {ds['source']} ({ds['license']}) | {sp['train_main']['tokens']:,} ({exposed:,}) | {sp['train_sel']['tokens']:,} | "
            f"{sp['dev']['articles']:,} / {sp['dev']['tokens']:,} / {sp['dev']['bytes']:,} | "
            f"**{'0/0 PASS' if pairs_ok else 'FAIL'}** | **{ds['byte_roundtrip_all_splits_pct']:.1f}%** | "
            f"`{ncf['max_abs_J_minus_F']:.1e}/{ncf['max_abs_M_minus_I']:.1e}/{ncf['max_abs_wt']:.1e}` / "
            f"`{ncr['max_abs_J_minus_F']:.1e}/{ncr['max_abs_M_minus_I']:.1e}/{ncr['max_abs_wt']:.1e}` (**PASS**) |"
        )
    lines.append("")

    for idx, (dom, title) in enumerate([("en_wiki", "英語 Wikipedia (`en_wiki`)"), ("py_code", "公開 Python ソースコード (`py_code`)")], start=2):
        dm = summary["domains"][dom]
        mf = dm["models"]["full"]
        mr = dm["models"]["randema"]
        mt_res = dm["models"]["tstd"]
        cmp = dm["comparisons"]
        bf = mf["boundary_stats_dev"]
        br = mr["boundary_stats_dev"]

        lines.append(f"## {idx}. {title} 独立評価（seed 67・記事単位 2,000 回 bootstrap 95% CI）【測 2026-12-16】")
        lines.append("")
        lines.append(f"- **実現境界統計 (`R8-K2-Full`)**: 細率 `{bf['fine_rate']*100:.2f}%`, 粗率 `{bf['coarse_rate']*100:.2f}%`, 平均 `P+S = {bf['avg_P_plus_S']:.2f}`, **第 1 周読取り行数削減率 = `{bf['loop1_row_reduction']*100:.2f}%`**")
        lines.append(f"- **実現境界統計 (`R8-K2-RandEMA`)**: 細率 `{br['fine_rate']*100:.2f}%`, 粗率 `{br['coarse_rate']*100:.2f}%`, 平均 `P+S = {br['avg_P_plus_S']:.2f}`, 第 1 周読取り行数削減率 = `{br['loop1_row_reduction']*100:.2f}%`")
        lines.append("")
        lines.append("### bpb 一覧（`1.0 B` 主点 ＆ `0.8 B` 省エネ帯）")
        lines.append("")
        lines.append("| モデル / モード | 予算帯 | 推論費 / B | dev bpb | 1周 / 2周比 |")
        lines.append("|---|---|---:|---:|---:|")
        lines.append(f"| **`R8-K2-Full` (固定 2 周)** | `1.0 B` | {mf['fixed_loops'][1]['flops_ratio_B']:.4f}B | **{mf['fixed_loops'][1]['bpb']:.6f}** | 0.0% / 100.0% |")
        lines.append(f"| **`R8-K2-Full` (`coop_direct`)** | `1.0 B` | {mf['selectors']['coop_direct']['1.0B']['actual_flops_ratio_B']:.4f}B | **{mf['selectors']['coop_direct']['1.0B']['M_bpb']:.6f}** | {mf['selectors']['coop_direct']['1.0B']['exit_fracs'][0]*100:.1f}% / {mf['selectors']['coop_direct']['1.0B']['exit_fracs'][1]*100:.1f}% |")
        lines.append(f"| `R8-K2-RandEMA` (固定 2 周) | `1.0 B` | {mr['fixed_loops'][1]['flops_ratio_B']:.4f}B | {mr['fixed_loops'][1]['bpb']:.6f} | 0.0% / 100.0% |")
        lines.append(f"| `R8-K2-RandEMA` (`coop_direct`) | `1.0 B` | {mr['selectors']['coop_direct']['1.0B']['actual_flops_ratio_B']:.4f}B | {mr['selectors']['coop_direct']['1.0B']['M_bpb']:.6f} | {mr['selectors']['coop_direct']['1.0B']['exit_fracs'][0]*100:.1f}% / {mr['selectors']['coop_direct']['1.0B']['exit_fracs'][1]*100:.1f}% |")
        lines.append(f"| `T_std_eq` (8,192 更新) | `1.0 B` | {dm['tstd_dev_flops_ratio_B']:.4f}B | {mt_res['bpb_8192']:.6f} | — |")
        lines.append(f"| `T_std_eq_match` (9,734 更新・同一訓練 FLOPs) | `1.0 B` | {dm['tstd_dev_flops_ratio_B']:.4f}B | {mt_res['bpb_9734']:.6f} | — |")
        lines.append(f"| `R8-K2-Full` 自本体 `Fmix` | `0.8 B` | {mf['fmix']['0.8B']['flops_ratio_B']:.4f}B | {mf['fmix']['0.8B']['bpb']:.6f} | — |")
        for sname in ["coop_direct", "coop_cal", "H0_nop1_hier"]:
            se = mf["selectors"][sname]["0.8B"]
            lines.append(f"| **`R8-K2-Full` (`{sname}`)** | `0.8 B` | {se['actual_flops_ratio_B']:.4f}B | **{se['M_bpb']:.6f}** | {se['exit_fracs'][0]*100:.1f}% / {se['exit_fracs'][1]*100:.1f}% |")
        for sname in ["coop_direct", "H0_nop1_hier"]:
            se = mr["selectors"][sname]["0.8B"]
            lines.append(f"| `R8-K2-RandEMA` (`{sname}`) | `0.8 B` | {se['actual_flops_ratio_B']:.4f}B | {se['M_bpb']:.6f} | {se['exit_fracs'][0]*100:.1f}% / {se['exit_fracs'][1]*100:.1f}% |")
        lines.append("")
        lines.append("### 対応付き比較表（2,000 回 bootstrap 95% CI・正＝左のモデルが勝ち）")
        lines.append("")
        lines.append("| 比較ペア | 左 bpb | 右 bpb | 短縮率 [95% CI] | 下端 > 0 |")
        lines.append("|---|---:|---:|---|---|")
        for lbl, k in [
            ("`1.0B` `R8-K2-Full (固定2周)` vs `T_std_eq (8,192)`", "1.0B_full_F2_vs_tstd_8192"),
            ("`1.0B` `R8-K2-Full (固定2周)` vs `T_std_eq_match (9,734)`", "1.0B_full_F2_vs_tstd_9734"),
            ("`1.0B` `R8-K2-Full (coop_direct)` vs `T_std_eq (8,192)`", "1.0B_full_coop_direct_vs_tstd_8192"),
            ("`1.0B` `R8-K2-Full (coop_direct)` vs `T_std_eq_match (9,734)`", "1.0B_full_coop_direct_vs_tstd_9734"),
            ("`1.0B` `R8-K2-Full (固定2周)` vs `R8-K2-RandEMA (固定2周)`", "1.0B_full_F2_vs_randema_F2"),
            ("`1.0B` `R8-K2-Full (coop_direct)` vs `R8-K2-RandEMA (coop_direct)`", "1.0B_full_coop_direct_vs_randema_coop_direct"),
            ("`0.8B` `R8-K2-Full (coop_direct)` vs 自本体 `Fmix`", "0.8B_full_coop_direct_vs_self_Fmix"),
            ("`0.8B` `R8-K2-Full (coop_cal)` vs 自本体 `Fmix`", "0.8B_full_coop_cal_vs_self_Fmix"),
            ("`0.8B` `R8-K2-Full (H0_nop1_hier)` vs 自本体 `Fmix`", "0.8B_full_H0_vs_self_Fmix"),
            ("`0.8B` `R8-K2-Full (coop_direct)` vs `R8-K2-RandEMA (0.8B)`", "0.8B_full_coop_direct_vs_randema_coop_direct"),
            ("`0.8B` `R8-K2-Full (H0)` vs `R8-K2-RandEMA (0.8B H0)`", "0.8B_full_H0_vs_randema_H0"),
            ("`0.8B` `R8-K2-Full (coop_direct)` vs `1.0B` フル `T_std_eq (8,192)`", "0.8B_full_coop_direct_vs_tstd_1.0B_8192"),
            ("`0.8B` `R8-K2-Full (coop_direct)` vs `1.0B` フル `T_std_eq_match (9,734)`", "0.8B_full_coop_direct_vs_tstd_1.0B_9734"),
            ("`0.8B` `R8-K2-Full (H0)` vs `1.0B` フル `T_std_eq (8,192)`", "0.8B_full_H0_vs_tstd_1.0B_8192"),
            ("`0.8B` `R8-K2-Full (H0)` vs `1.0B` フル `T_std_eq_match (9,734)`", "0.8B_full_H0_vs_tstd_1.0B_9734"),
            ("`0.8B` 異記事同帯交換 `R8-K2-Full (coop_direct)`", "0.8B_swap_coop_direct"),
            ("`0.8B` 異記事同帯交換 `R8-K2-Full (coop_cal)`", "0.8B_swap_coop_cal"),
            ("`0.8B` 異記事同帯交換 `R8-K2-Full (H0_nop1_hier)`", "0.8B_swap_H0"),
        ]:
            c = cmp[k]
            lines.append(f"| {lbl} | {c['bpb_a']:.6f} | {c['bpb_b']:.6f} | **{c['rel_gain_pct']:+.4f}%** [{c['rel_gain_ci95_pct'][0]:+.4f}, {c['rel_gain_ci95_pct'][1]:+.4f}] | **{'YES' if c['ci_lo_gt_0'] else 'NO'}** |")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], default="full")
    ap.add_argument("--gpu", type=str, default="0")
    args = ap.parse_args()

    t0 = time.time()
    sel_path = WORKDIR / "selectors_086.pt"
    art_npz_path = WORKDIR / "article_bits_086.npz"
    summary_path = WORKDIR / "summary.json"
    train_manifest = json.loads((WORKDIR / "train_manifest_086.json").read_text())

    tmp_dir = Path(tempfile.mkdtemp(prefix="eval_086_"))
    try:
        if args.mode == "full":
            new_sels = {}
            art_store = {}
            domains_out = {}

            for dom in DOMAINS:
                print(f"\n[EVAL-086] === Evaluating domain: {dom} (GPU {args.gpu}) ===", flush=True)
                perm_data = WORKDIR / "data" / dom
                tmp_data = TMP_DATA_DIR / dom
                data_summary = json.loads((perm_data / "data_summary.json").read_text())
                tok = Tokenizer.from_file(str(perm_data / "bpe.json"))

                dev_doc_ids, dev_offsets, dev_tokens, dev_byte_lens, art_bytes = build_doc_info_local(perm_data, "dev", tok)
                n_dev = len(dev_tokens)
                nb_dev = int(dev_byte_lens.sum())
                n_docs = len(art_bytes)

                tr_tokens_t, _ = m8.read(tmp_data, "train_sel")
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

                chunk_lens = []
                for d in range(n_docs):
                    s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
                    for c in range(s0, s1, 512):
                        clen = min(512, s1 - c)
                        chunk_lens.append(np.arange(1, clen + 1, dtype=np.int32))
                dev_lens = np.concatenate(chunk_lens)
                B_total = float(m8.cost_r3(dev_lens)[:, 1].sum())
                tstd_dev_flops = float(mt.cost_tstd(dev_lens.astype(np.float64)).sum())

                res_f, art_f = eval_r8k2_model(
                    dom, "full", WORKDIR / f"model_{dom}_r8k2_full_s8192_seed{SEED}.pt",
                    "full", {}, new_sels, dev_info, perm_data / "dev", tmp_data / "train_sel", n_train, B_total, tmp_dir, args.gpu,
                )
                for k, v in art_f.items():
                    art_store[f"{dom}__full__{k}"] = v

                res_r, art_r = eval_r8k2_model(
                    dom, "randema", TMP_MODEL_DIR / f"model_{dom}_r8k2_randema_s8192_seed{SEED}.pt",
                    "full", {}, new_sels, dev_info, perm_data / "dev", tmp_data / "train_sel", n_train, B_total, tmp_dir, args.gpu,
                )
                for k, v in art_r.items():
                    art_store[f"{dom}__randema__{k}"] = v

                t_bits_8192 = run_tstd_dev(TMP_MODEL_DIR / f"model_{dom}_tstd_eq_s8192_seed{SEED}.pt", perm_data / "dev", n_dev, tmp_dir, f"{dom}_tstd8192", args.gpu, SEED)
                t_bits_9734 = run_tstd_dev(TMP_MODEL_DIR / f"model_{dom}_tstd_eq_match_s9734_seed{SEED}.pt", perm_data / "dev", n_dev, tmp_dir, f"{dom}_tstd9734", args.gpu, SEED)
                art_store[f"{dom}__tstd__8192"] = p73.article_sums(t_bits_8192, dev_offsets)
                art_store[f"{dom}__tstd__9734"] = p73.article_sums(t_bits_9734, dev_offsets)
                tstd_entry = {
                    "bpb_8192": float(t_bits_8192.sum() / nb_dev),
                    "bpb_9734": float(t_bits_9734.sum() / nb_dev),
                }

                cmp = build_domain_comparisons(dom, art_store, nb_dev, boot_idx, boot_bytes)
                dres = {
                    "domain": dom,
                    "data_summary": data_summary,
                    "n_dev_tokens": n_dev,
                    "n_dev_bytes": nb_dev,
                    "n_dev_articles": n_docs,
                    "B_total_flops": B_total,
                    "tstd_dev_flops_total": tstd_dev_flops,
                    "tstd_dev_flops_ratio_B": float(tstd_dev_flops / B_total),
                    "models": {"full": res_f, "randema": res_r, "tstd": tstd_entry},
                    "comparisons": cmp,
                }
                dres["verdict"] = judge_domain(dom, dres)
                domains_out[dom] = dres
                print(
                    f"[EVAL-086][{dom}] F2={res_f['fixed_loops'][1]['bpb']:.6f} | "
                    f"RandEMA={res_r['fixed_loops'][1]['bpb']:.6f} | "
                    f"T_std(8192/9734)={tstd_entry['bpb_8192']:.6f}/{tstd_entry['bpb_9734']:.6f} | "
                    f"0.8B(cd/H0)={res_f['selectors']['coop_direct']['0.8B']['M_bpb']:.6f}/{res_f['selectors']['H0_nop1_hier']['0.8B']['M_bpb']:.6f} | "
                    f"verdict={dres['verdict']['verdict']}",
                    flush=True,
                )

            torch.save(new_sels, sel_path)
            np.savez_compressed(art_npz_path, **art_store)

            both_pass = all(domains_out[d]["verdict"]["verdict"] == "PASS" for d in DOMAINS)
            summary = {
                "date": "2026-12-16",
                "experiment": "v3_p40_r8k2_en_code_086",
                "gpu": "2x Tesla P40",
                "colab_ccu": 0.0,
                "sealed_test_touched": False,
                "seed": SEED,
                "total_params_r8k2": m8.TOTAL_PARAMS_R8K2,
                "total_params_tstd": mt.TOTAL_PARAMS_TSTD,
                "train_manifest": train_manifest,
                "domains": domains_out,
                "overall_verdict": {
                    "verdict": "PASS_BOTH_DOMAINS" if both_pass else "CHECK_REQUIRED",
                    "ready_for_sealed_test_and_paper": both_pass,
                },
                "eval_elapsed_s": round(time.time() - t0, 2),
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            write_result_md(summary, WORKDIR / "RESULT.md")
            print(f"\n[EVAL-086] Full evaluation COMPLETE in {time.time() - t0:.1f}s -> {summary_path}", flush=True)

        else:
            print("[REPLAY-086] Live GPU verification of both domains' R8-K2-Full + exact bootstrap CI check...", flush=True)
            ref_sum = json.loads(summary_path.read_text())
            saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu")
            saved_art = dict(np.load(art_npz_path))

            max_art_diff = 0.0
            max_ci_diff = 0.0
            for dom in DOMAINS:
                perm_data = WORKDIR / "data" / dom
                tok = Tokenizer.from_file(str(perm_data / "bpe.json"))
                dev_doc_ids, dev_offsets, dev_tokens, dev_byte_lens, art_bytes = build_doc_info_local(perm_data, "dev", tok)
                n_dev = len(dev_tokens)
                nb_dev = int(dev_byte_lens.sum())
                n_docs = len(art_bytes)

                rng_boot = np.random.default_rng(BOOT_SEED)
                boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
                boot_bytes = art_bytes[boot_idx].sum(axis=1)
                dev_info = {
                    "n_dev": n_dev, "nb_dev": nb_dev, "n_docs": n_docs,
                    "dev_doc_ids": dev_doc_ids, "dev_offsets": dev_offsets,
                    "boot_idx": boot_idx, "boot_bytes": boot_bytes,
                }
                chunk_lens = []
                for d in range(n_docs):
                    s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
                    for c in range(s0, s1, 512):
                        clen = min(512, s1 - c)
                        chunk_lens.append(np.arange(1, clen + 1, dtype=np.int32))
                B_total = float(m8.cost_r3(np.concatenate(chunk_lens))[:, 1].sum())

                _, art_f = eval_r8k2_model(
                    dom, "full", WORKDIR / f"model_{dom}_r8k2_full_s8192_seed{SEED}.pt",
                    "replay", saved_sels, {}, dev_info, perm_data / "dev", None, 0, B_total, tmp_dir, args.gpu,
                )
                for k, v in art_f.items():
                    d = float(np.abs(v - saved_art[f"{dom}__full__{k}"]).max())
                    max_art_diff = max(max_art_diff, d)
                    saved_art[f"{dom}__full__{k}"] = v

                cmp_rep = build_domain_comparisons(dom, saved_art, nb_dev, boot_idx, boot_bytes)
                for k, v in cmp_rep.items():
                    d = abs(v["rel_gain_pct"] - ref_sum["domains"][dom]["comparisons"][k]["rel_gain_pct"])
                    max_ci_diff = max(max_ci_diff, d)

            print(f"[REPLAY-086] Live GPU max_abs_article_bits_diff={max_art_diff:.3e}, CI max_diff={max_ci_diff:.3e}", flush=True)
            assert max_art_diff < 1e-6 and max_ci_diff < 1e-9, f"Replay mismatch: art={max_art_diff}, ci={max_ci_diff}"
            print("[REPLAY-086] EXACT MATCH VERIFIED -> PASS", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
