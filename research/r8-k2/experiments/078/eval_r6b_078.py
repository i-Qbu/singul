#!/usr/bin/env python3
"""Consultation 078 (Astra 072 Q2/Q3 Step 2 — R6b 2x2 Full Dev 320-Article Evaluation):
Evaluates all 4 R6b arms (R6b-Base, R6b-Requery, R6b-Coop, R6b-Full) on full dev (320 articles,
262,299 positions) with:
- Post-training memory-separation negative controls (|J-F|, |M-I|, |w_t|)
- Fixed 1..4 loops bpb & FLOPs
- Equal-FLOPs lower-convex-hull fixed mix (Fmix) at eq_r3_f2 (primary) and 1.5/2.0/2.5x (secondary)
- Gate 1 dual Lagrangian lower bound max_{mu>=0} [sum min_k(ell_tk + mu C_tk) - mu B] / bytes
  + exact budgeted hindsight oracle
- Closed-loop real run M (5-fold article-level lambda calibration, actual FLOPs within +-1%,
  same-H-band swapM, same-frequency random control, 2000-resample paired 95% CI)
- Evaluators:
    * Base / Requery: post-hoc train_sel H0_nop1_hier (076 standard)
    * Coop / Full:    coop_direct (jointly-trained stopper as-is), coop_cal (train_sel affine-calibrated,
                      0 extra FLOPs), and posthoc_H0_nop1_hier (comparison)
- Paired gains & 95% CI against ALL denominators: own Fmix, R6b-Base Fmix, R6b-Base M,
  075 R5-HierParent Fmix (2.073022), and original R3 fixed-2 (2.076840)
- 2x2 factorial decomposition (Requery pure effect, Coop pure effect, interaction)
- Automated 072 Q3 Step 2 branching verdict (3 seeds vs Plan B vs Plan C)
- Strict --replay verification against saved summary.json (max bpb diff < 1e-9).
"""
import argparse
import json
import math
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
WORKDIR = Path(__file__).resolve().parent

BIN_R6B = WORKDIR / "train_r6b_p40"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_R5_HP_PT = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_073))
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r6b as m6b  # noqa: E402
import run_probe_073 as p73  # noqa: E402

D_MODEL = 256
SEED = 67
SEED_SEL = 78
BOOT_N = 2000
BOOT_SEED = 20261216
TOL_NC = 1e-5
SEL_EPOCHS = 8
ALL_ARMS = ("r6b_base", "r6b_requery", "r6b_coop", "r6b_full")
H0_SPEC = {"in_dim": 260, "hidden": 64, "needs_p1": False, "needs_hier_ent": True, "sc_cols": [3, 4, 5, 6]}
COOP_COST_SPEC = {"in_dim": m6b.STOP_IN, "hidden": m6b.STOP_HID, "needs_p1": False, "needs_hier_ent": True}


def run_gpu(cmd: list[str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run(cmd, env=env, check=True)


def export_r6b_weights(pt_path: Path, out_dir: Path, tag: str, is_r5_ckpt: bool = False) -> tuple[Path, Path]:
    net = m6b.R6bNet().float().eval()
    if is_r5_ckpt:
        net.load_from_r5_checkpoint(pt_path, seed=SEED)
    else:
        net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = out_dir / f"{tag}_w.bin"
    pe_bin = out_dir / f"{tag}_pe.bin"
    net.flatten_params().tofile(w_bin)
    net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_r6b_extract(arm: str, vocab_bin: Path, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(f"{pfx}_l4.f64")
    p_h1 = Path(f"{pfx}_h1.f32")
    p_sc = Path(f"{pfx}_sc.f32")
    p_ent = Path(f"{pfx}_ent.f64")
    p_rows = Path(f"{pfx}_rows.i32")
    p_scoo = Path(f"{pfx}_scoop.f32")
    run_gpu([
        str(BIN_R6B), "--extract", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_scoo),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(p_h1, dtype=np.float32).reshape(n_tok, D_MODEL)
    sc = np.fromfile(p_sc, dtype=np.float32).reshape(n_tok, 7)
    ent = np.fromfile(p_ent, dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    s_coop = np.fromfile(p_scoo, dtype=np.float32).reshape(n_tok, 4)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows, p_scoo):
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows, s_coop


def run_r6b_eval_mj(arm: str, vocab_bin: Path, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str):
    d_u8 = (depths_0idx.astype(np.uint8) + 1)
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    d_u8.tofile(p_dep)
    run_gpu([
        str(BIN_R6B), "--eval-mj", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(p_dep), str(p_m), str(p_j),
    ])
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def dual_lagrangian_lower_bound(l4: np.ndarray, c: np.ndarray, budget_total: float, nb_dev: int) -> dict:
    """Exact Astra 072 §3.3 diagnostic lower bound:
       max_{mu >= 0} [ sum_t min_k (ell_{tk} + mu * C_{tk}) - mu * B ] / nb_dev.
    Concave in mu >= 0; find exact maximum via bracket + golden-section search.
    """
    def eval_dual(mu: float) -> float:
        return float((np.min(l4 + mu * c, axis=1).sum() - mu * budget_total) / nb_dev)

    # Scale mu by average marginal bits per FLOP
    c_scale = float(np.mean(c[:, 1] - c[:, 0]))
    hi = 10.0 / max(c_scale, 1.0)
    # Expand hi if derivative at hi is still positive (min-cost depth hasn't saturated below B)
    for _ in range(30):
        k_hi = np.argmin(l4 + hi * c, axis=1)
        if float(c[np.arange(len(l4)), k_hi].sum()) <= budget_total:
            break
        hi *= 2.0
    lo = 0.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c1 = hi - gr * (hi - lo)
    c2 = lo + gr * (hi - lo)
    f1, f2 = eval_dual(c1), eval_dual(c2)
    for _ in range(80):
        if f1 < f2:
            lo = c1
            c1 = c2
            f1 = f2
            c2 = lo + gr * (hi - lo)
            f2 = eval_dual(c2)
        else:
            hi = c2
            c2 = c1
            f2 = f1
            c1 = hi - gr * (hi - lo)
            f1 = eval_dual(c1)
    best_mu = 0.5 * (lo + hi)
    best_bpb = max(eval_dual(0.0), eval_dual(best_mu))
    return {"mu_star": float(best_mu), "dual_lower_bpb": float(best_bpb)}


def calibrate_5fold_budget(g_hat: np.ndarray, c_arm: np.ndarray, target_budget_total: float, doc_ids: np.ndarray):
    n_tok = len(doc_ids)
    depths = np.zeros(n_tok, dtype=np.int64)
    prices = []
    for fold in range(5):
        val_mask = (doc_ids % 5) == fold
        tr_mask = ~val_mask
        tr_frac = float(tr_mask.sum()) / float(n_tok)
        tr_budget = target_budget_total * tr_frac
        price, _, _ = gates.choose(g_hat[tr_mask], c_arm[tr_mask], tr_budget, equalize=False)
        prices.append(float(price))
        val_util = g_hat[val_mask] - price * c_arm[val_mask]
        depths[val_mask] = np.argmax(val_util, axis=1)

    actual_flops = float(c_arm[np.arange(n_tok), depths].sum())
    ratio = actual_flops / target_budget_total
    return depths, {
        "target_flops": float(target_budget_total),
        "actual_flops": actual_flops,
        "flops_ratio": float(ratio),
        "within_1pct": bool(abs(ratio - 1.0) <= 0.01),
        "fold_prices": prices,
    }


def fit_affine_calibration(s_tr: np.ndarray, true_gains_tr: np.ndarray) -> dict:
    """Fit per-exit affine calibration g_cal_k = a_k * s_k + b_k on train_sel (k=1..3, k=0 fixed 0).
    Zero extra inference FLOPs (absorbable into stop_fc2 weights/biases).
    """
    a = np.ones(4, dtype=np.float64)
    b = np.zeros(4, dtype=np.float64)
    a[0] = 0.0
    for k in (1, 2, 3):
        x = s_tr[:, k].astype(np.float64)
        y = true_gains_tr[:, k].astype(np.float64)
        vx = float(np.var(x))
        if vx > 1e-12:
            ak = float(np.cov(x, y, ddof=0)[0, 1] / vx)
            bk = float(np.mean(y) - ak * np.mean(x))
        else:
            ak, bk = 0.0, float(np.mean(y))
        a[k] = ak
        b[k] = bk
    return {"a": a.tolist(), "b": b.tolist()}


def apply_affine_calibration(s: np.ndarray, cal: dict) -> np.ndarray:
    a = np.asarray(cal["a"], dtype=np.float64)
    b = np.asarray(cal["b"], dtype=np.float64)
    out = s.astype(np.float64) * a[None, :] + b[None, :]
    out[:, 0] = 0.0
    return out


def rel_gain_ci(art_m: np.ndarray, art_ref: np.ndarray, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray) -> dict:
    bpb_m = float(art_m.sum() / nb_dev)
    bpb_r = float(art_ref.sum() / nb_dev)
    bm = art_m[boot_idx].sum(axis=1) / boot_bytes
    br = art_ref[boot_idx].sum(axis=1) / boot_bytes
    rel = 100.0 * (br - bm) / br
    diff = bm - br
    return {
        "m_bpb": bpb_m,
        "ref_bpb": bpb_r,
        "diff_bpb": float(bpb_m - bpb_r),
        "diff_ci95_bpb": p73.ci95(diff),
        "rel_gain_pct": float(100.0 * (bpb_r - bpb_m) / bpb_r),
        "rel_gain_ci95_pct": p73.ci95(rel),
        "sig_better": bool(np.percentile(rel, 2.5) > 0.0),
    }


def run_negative_controls_arm(
    arm: str, vocab_bin: Path, w_bin: Path, pe_bin: Path,
    dev_l4: np.ndarray, dev_offsets: np.ndarray, tmp_dir: Path,
) -> dict:
    n_dev = len(dev_l4)
    F2 = dev_l4[:, 1]
    rng = np.random.default_rng(7800 + ALL_ARMS.index(arm))
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = dev_l4[np.arange(n_dev), rand_d0]
    M_rand, J_rand = run_r6b_eval_mj(arm, vocab_bin, w_bin, pe_bin, rand_d0, tmp_dir, f"nc_{arm}_r")
    max_jf = float(np.abs(J_rand - F2).max())
    max_mi = float(np.abs(M_rand - I_rand).max())

    d_a = np.ones(n_dev, dtype=np.int64)
    d_b = np.ones(n_dev, dtype=np.int64)
    flips = []
    for doc in range(len(dev_offsets) - 1):
        s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
        if s1 - s0 > 20:
            fp = s0 + min(10, (s1 - s0) // 4)
            d_a[fp] = 0
            d_b[fp] = 3
            flips.append((doc, fp, s1))
    M_a, _ = run_r6b_eval_mj(arm, vocab_bin, w_bin, pe_bin, d_a, tmp_dir, f"nc_{arm}_a")
    M_b, _ = run_r6b_eval_mj(arm, vocab_bin, w_bin, pe_bin, d_b, tmp_dir, f"nc_{arm}_b")
    max_wt = 0.0
    for _, fp, s1 in flips:
        max_wt = max(max_wt, abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum())))
    passed = bool(max_jf < TOL_NC and max_mi < TOL_NC and max_wt < TOL_NC)
    print(f"  [NC-{arm:11s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} PASS={passed}", flush=True)
    return {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt": max_wt,
        "articles_tested": len(flips),
        "pass": passed,
    }


def eval_selector_budget(
    arm: str, sel_name: str, b_name: str, depths: np.ndarray, cal_info: dict,
    dev_l4: np.ndarray, c_fixed: np.ndarray, c_sel: np.ndarray, target_budget: float,
    vocab_bin: Path, w_bin: Path, pe_bin: Path, dev_offsets: np.ndarray, nb_dev: int,
    boot_idx: np.ndarray, boot_bytes: np.ndarray,
    art_R3_F2: np.ndarray, art_R5_fmix: np.ndarray,
    tmp_dir: Path, pairs: np.ndarray | None = None,
):
    n_dev = len(depths)
    rows = np.arange(n_dev)
    F2_pos = dev_l4[:, 1]
    I_pos = dev_l4[rows, depths]
    M_pos, J_pos = run_r6b_eval_mj(arm, vocab_bin, w_bin, pe_bin, depths, tmp_dir, f"{arm}_{sel_name}_{b_name}")

    ft = gates.mix(dev_l4, c_fixed, target_budget)
    fmix_bpb = float(ft[0] / nb_dev)
    fmix_pos = (1.0 - ft[3]) * dev_l4[:, ft[1] - 1] + ft[3] * dev_l4[:, ft[2] - 1]
    art_fmix = p73.article_sums(fmix_pos, dev_offsets)
    art_M = p73.article_sums(M_pos, dev_offsets)

    vs_own_fmix = rel_gain_ci(art_M, art_fmix, nb_dev, boot_idx, boot_bytes)
    vs_r3_f2 = rel_gain_ci(art_M, art_R3_F2, nb_dev, boot_idx, boot_bytes)
    vs_r5_fmix = rel_gain_ci(art_M, art_R5_fmix, nb_dev, boot_idx, boot_bytes)

    # Same-frequency random control (5 permutations, M==I structurally)
    rng_rf = np.random.default_rng(7800 + abs(hash((arm, sel_name, b_name))) % 100000)
    rf_bpbs = [float(dev_l4[rows, rng_rf.permutation(depths)].sum() / nb_dev) for _ in range(5)]
    rand_freq_bpb = float(np.mean(rf_bpbs))

    sel_overhead_flops = float((c_sel[rows, depths] - c_fixed[rows, depths]).sum())
    sel_overhead_pct = float(100.0 * sel_overhead_flops / cal_info["actual_flops"])

    swap_m_bits = None
    if pairs is not None:
        sw_d = depths.copy()
        pi, pj = pairs[:, 0], pairs[:, 1]
        sw_d[pi] = depths[pj]
        sw_d[pj] = depths[pi]
        M_sw, _ = run_r6b_eval_mj(arm, vocab_bin, w_bin, pe_bin, sw_d, tmp_dir, f"{arm}_{sel_name}_{b_name}_sw")
        swap_m_bits = float(M_sw.sum() - M_pos.sum())

    counts = np.bincount(depths, minlength=4)
    res = {
        "fixed_mix_bpb": fmix_bpb,
        "fixed_mix_spec": list(ft),
        "F_fixed2_bpb": float(F2_pos.sum() / nb_dev),
        "I_bpb": float(I_pos.sum() / nb_dev),
        "M_bpb": float(M_pos.sum() / nb_dev),
        "J_bpb": float(J_pos.sum() / nb_dev),
        "M_minus_I_bpb": float((M_pos.sum() - I_pos.sum()) / nb_dev),
        "J_minus_F2_bpb": float((J_pos.sum() - F2_pos.sum()) / nb_dev),
        "same_freq_rand_bpb": rand_freq_bpb,
        "M_rel_vs_same_freq_rand_pct": float(100.0 * (rand_freq_bpb - float(M_pos.sum() / nb_dev)) / rand_freq_bpb),
        "vs_own_fmix": vs_own_fmix,
        "vs_r3_fixed2": vs_r3_f2,
        "vs_r5_hierparent_fmix": vs_r5_fmix,
        "mean_depth": float((depths + 1).mean()),
        "depth_counts": counts.tolist(),
        "depth_ratios": (counts / float(n_dev)).tolist(),
        "selector_overhead_flops": sel_overhead_flops,
        "selector_overhead_pct": sel_overhead_pct,
        "swap_M_bits": swap_m_bits,
        "calibration_5fold": cal_info,
    }
    return res, art_M, art_fmix


def write_result_md(summary: dict, out_path: Path):
    s0 = summary["step0_report"]
    r3_bpb = summary["ref_r3"]["fixed2_bpb"]
    r5_bpb = summary["ref_r5_hierparent"]["eq_r3_f2_fmix_bpb"]
    arms = summary["arms"]
    fact = summary["factorial_2x2"]
    verdict = summary["branch_verdict"]

    lines = []
    lines.append("# Consultation 078 (Astra 072 Step 2): R6b 2x2 — 予算付き協調学習 × 語→親再照会")
    lines.append("")
    lines.append(f"- **日付**: {summary['date']} | **GPU**: Tesla P40 (`CUDA_VISIBLE_DEVICES=1`) | **Colab CCU**: `0.00 CCU` | **`sealed_test` 接触**: なし（`false`）")
    lines.append(f"- **共通出発点**: `R5-HierParent` 4,096 更新保存点（seed 67, `d=256, K=4`）から追加 4,096 更新（計 8,192 更新、固有 16,777,216 語 / 延べ 33,554,432 語、全 4 Arm 同一データ順）")
    lines.append(f"- **判定**: **`{verdict['code']}`** — {verdict['summary']}")
    lines.append("")

    lines.append("## 1. STEP 0 必須ゲート（CPU 逐次 autograd vs P40 CUDA & 記憶分離負対照）")
    lines.append("")
    lines.append("| Arm | logits 最大差 | s 出力最大差 | CE 損失最大差 | 勾配最大差 (base / rho / stop) | AdamW 3更新後重み | 判定 |")
    lines.append("|---|---:|---:|---:|---|---:|---|")
    for arm in ALL_ARMS:
        p = s0["cpu_cuda_parity"][arm]
        lines.append(
            f"| `{arm}` | `{p['max_abs_diff_logits']:.2e}` | `{p['max_abs_diff_s_pred']:.2e}` | "
            f"`{p['max_abs_diff_exit_ce_bits']:.2e}` | "
            f"`{p['max_abs_diff_grad_base']:.2e}` / `{p['max_abs_diff_grad_rho']:.2e}` / `{p['max_abs_diff_grad_stop']:.2e}` | "
            f"`{p['max_abs_diff_weights_3steps']:.2e}` | {'PASS' if p['pass'] else 'FAIL'} |"
        )
    ms = s0["memory_separation_dev"]
    lines.append("")
    lines.append(
        f"- **記憶分離負対照（`r6b_full`・全 dev {ms['positions_tested']:,} 位置・{ms['articles_tested']} 記事）**: "
        f"`|J-F|={ms['max_abs_J_minus_F']:.3e}`, `|M-I|={ms['max_abs_M_minus_I']:.3e}`, `|w_t|={ms['max_abs_wt']:.3e}` → **{'PASS' if ms['pass'] else 'FAIL'}**"
    )
    lines.append(f"- **再照会 $\\rho=0$ 恒等性検査**: `k01_diff={s0['requery_identity']['k01_exact_diff']:.3e}`, `det={s0['requery_identity']['determinism_diff']:.3e}` → **PASS**")
    lines.append("")

    lines.append("## 2. 4 Arm 学習結果・固定 1〜4 周 bpb・等 FLOPs `Fmix`・診断下界（全 dev 320 記事）")
    lines.append("")
    lines.append("| Arm | 学習時間(s) | 固定1周 | 固定2周 | 固定3周 | 固定4周 | `Fmix` (`eq_r3_f2`) | 診断下界 (選択費込) | 下界余地 (%) | 学習後 NC (`|J-F|/|M-I|/|w_t|`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for arm in ALL_ARMS:
        a = arms[arm]
        fl = [x["bpb"] for x in a["fixed_loops"]]
        eq = a["oracle"]["eq_r3_f2"]
        nc = a["negative_controls"]
        lines.append(
            f"| **{a['label']}** | {a['train_log']['elapsed_s']:.1f} | {fl[0]:.6f} | {fl[1]:.6f} | {fl[2]:.6f} | {fl[3]:.6f} | "
            f"{eq['fixed_mix_bpb']:.6f} | {eq['dual_lower_sel_bpb']:.6f} | +{eq['dual_room_sel_pct']:.4f}% | "
            f"`{nc['max_abs_J_minus_F']:.1e}/{nc['max_abs_M_minus_I']:.1e}/{nc['max_abs_wt']:.1e}` |"
        )
    lines.append("")
    lines.append(f"- 参照: 元 `R3` 固定 2 周 = `{r3_bpb:.6f} bpb`、075 `R5-HierParent`（4,096 更新）`Fmix` = `{r5_bpb:.6f} bpb`。")
    lines.append("")

    lines.append("## 3. 主点 `eq_r3_f2` 閉ループ実走 `M` と全母数比較（320 記事 95% CI）")
    lines.append("")
    lines.append("| Arm / 停止器 | `M` (bpb) | FLOPs比 | 対自本体`Fmix` [95% CI] | 対`R6b-Base Fmix` [95% CI] | 対`R6b-Base M` [95% CI] | 対075 `R5` [95% CI] | 対元`R3` [95% CI] | 深さ比 (1/2/3/4) | `swapM` (bits) |")
    lines.append("|---|---:|---:|---|---|---|---|---|---|---:|")
    for arm in ALL_ARMS:
        a = arms[arm]
        for sname, sdata in a["selectors"].items():
            eq = sdata["budgets"]["eq_r3_f2"]
            v_own = eq["vs_own_fmix"]
            v_bf = eq["vs_base_fmix"]
            v_bm = eq["vs_base_M"]
            v_r5 = eq["vs_r5_hierparent_fmix"]
            v_r3 = eq["vs_r3_fixed2"]
            dr = eq["depth_ratios"]
            sw = eq["swap_M_bits"]
            lines.append(
                f"| `{a['label']} / {sname}` | **{eq['M_bpb']:.6f}** | {eq['calibration_5fold']['flops_ratio']:.4f} | "
                f"{v_own['rel_gain_pct']:+.4f}% [{v_own['rel_gain_ci95_pct'][0]:+.4f}, {v_own['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{v_bf['rel_gain_pct']:+.4f}% [{v_bf['rel_gain_ci95_pct'][0]:+.4f}, {v_bf['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{v_bm['rel_gain_pct']:+.4f}% [{v_bm['rel_gain_ci95_pct'][0]:+.4f}, {v_bm['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{v_r5['rel_gain_pct']:+.4f}% [{v_r5['rel_gain_ci95_pct'][0]:+.4f}, {v_r5['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{v_r3['rel_gain_pct']:+.4f}% [{v_r3['rel_gain_ci95_pct'][0]:+.4f}, {v_r3['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{dr[0]:.2f}/{dr[1]:.2f}/{dr[2]:.2f}/{dr[3]:.2f} | {sw:+.1f} |"
            )
    lines.append("")

    lines.append("## 4. 副次予算点（1.5 / 2.0 / 2.5 周）の主要実走 `M`")
    lines.append("")
    lines.append("| Arm / 停止器 | 1.5周 `M` (vs Fmix) | 2.0周 `M` (vs Fmix) | 2.5周 `M` (vs Fmix) |")
    lines.append("|---|---|---|---|")
    for arm in ALL_ARMS:
        a = arms[arm]
        sname = a["primary_selector"]
        bd = a["selectors"][sname]["budgets"]
        lines.append(
            f"| `{a['label']} / {sname}` | "
            f"{bd['1.5']['M_bpb']:.6f} ({bd['1.5']['vs_own_fmix']['rel_gain_pct']:+.4f}%) | "
            f"{bd['2.0']['M_bpb']:.6f} ({bd['2.0']['vs_own_fmix']['rel_gain_pct']:+.4f}%) | "
            f"{bd['2.5']['M_bpb']:.6f} ({bd['2.5']['vs_own_fmix']['rel_gain_pct']:+.4f}%) |"
        )
    lines.append("")

    lines.append("## 5. 2×2 要因分解（協調学習・語→親再照会それぞれの純効果）")
    lines.append("")
    lines.append("| 要因・比較 | `Fmix` 差 (bpb / %) | 主実走 `M` 差 (bpb / % [95% CI]) | 固定3周差 (bpb) | 固定4周差 (bpb) |")
    lines.append("|---|---|---|---|---|")
    for row in fact["rows"]:
        lines.append(
            f"| {row['name']} | {row['fmix_diff_bpb']:+.6f} ({row['fmix_gain_pct']:+.4f}%) | "
            f"{row['M_diff_bpb']:+.6f} ({row['M_gain_pct']:+.4f}% [{row['M_gain_ci95_pct'][0]:+.4f}, {row['M_gain_ci95_pct'][1]:+.4f}]) | "
            f"{row['f3_diff_bpb']:+.6f} | {row['f4_diff_bpb']:+.6f} |"
        )
    lines.append("")
    lines.append(f"- **交互作用（Full − Coop − Requery + Base）**: `Fmix` = `{fact['interaction_fmix_bpb']:+.6f} bpb`, 主実走 `M` = `{fact['interaction_M_bpb']:+.6f} bpb`。")
    lines.append(f"- **固定出口弱体化チェック（072 §3.1, 閾値 -0.20%）**: `Coop vs Base Fmix` = `{fact['weakening_coop_vs_base_fmix_pct']:+.4f}%`, `Full vs Base Fmix` = `{fact['weakening_full_vs_base_fmix_pct']:+.4f}%`。")
    lines.append("")

    lines.append("## 6. Astra 072 Q3 Step 2 分岐判定")
    lines.append("")
    lines.append(f"- **最良 Arm / 停止器**: `{verdict['best_arm']} / {verdict['best_selector']}` (`M = {verdict['best_M_bpb']:.6f} bpb`)")
    lines.append(f"- **対自本体 `Fmix` ($T_6$) 短縮率**: `{verdict['best_vs_own_fmix_pct']:+.4f}%`（1.0% 閾値: {'到達' if verdict['passed_1pct_t6'] else '未達'}）")
    lines.append(f"- **対元 `R3` 固定 2 周短縮率**: `{verdict['best_vs_r3_pct']:+.4f}%`（1.0% 閾値: {'到達' if verdict['passed_1pct_r3'] else '未達'}）")
    lines.append(f"- **選択費込み診断下界の余地**: `+{verdict['best_dual_room_sel_pct']:.4f}%`（1.0% 以上余地: {'あり' if verdict['has_lower_bound_room'] else 'なし'}）")
    lines.append(f"- **最終分岐**: **`{verdict['code']}`** — {verdict['next_action']}")
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    args = ap.parse_args()

    torch.set_num_threads(8)
    t_start = time.time()

    step0_report = json.loads((WORKDIR / "step0_report_r6b.json").read_text())
    if not step0_report.get("all_pass", False):
        raise RuntimeError("STEP 0 report did not pass!")

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = m6b.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    vb = m6b.load_vocab_bytes()
    tmp_dir = Path(tempfile.mkdtemp(prefix="r6b_eval_078_"))

    try:
        vocab_bin = m6b.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        # 1) Reference R3 on dev
        net_r3 = m6b.R3().float().eval()
        net_r3.load_state_dict(torch.load(MODEL_R3_PT, weights_only=True, map_location="cpu"), strict=True)
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        r3_dev_pfx = p73.run_extract("r3", w_r3, pe_r3, "dev", tmp_dir)
        _, _, r3_losses, _, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)
        c_r3_fixed = p73.cost_exact("r3", r3_lens, 0, 0, 0)
        r3_fixed2_flops_total = float(c_r3_fixed[:, 1].sum())
        R3_F2_pos = r3_losses[:, 1]
        R3_F2_bpb = float(R3_F2_pos.sum() / nb_dev)
        art_R3_F2 = p73.article_sums(R3_F2_pos, dev_offsets)
        r3_fixed_bpb = [float(r3_losses[:, k].sum() / nb_dev) for k in range(4)]
        print(f"[REF-R3] fixed 1..4 bpb = {[round(x, 6) for x in r3_fixed_bpb]} | F2_flops = {r3_fixed2_flops_total:.4e}", flush=True)

        # 2) Reference 075 R5-HierParent (4,096 steps) on dev for paired CI
        w_r5, pe_r5 = export_r6b_weights(MODEL_R5_HP_PT, tmp_dir, "r5_hp", is_r5_ckpt=True)
        r5_l4, _, _, _, r5_rows, _ = run_r6b_extract("r6b_base", vocab_bin, w_r5, pe_r5, "dev", n_dev, tmp_dir, "r5_hp")
        c_r5_fixed = m6b.cost_r6b(r5_rows[:, 0], r5_rows[:, 1], r5_rows[:, 2], use_requery=False)
        ft_r5 = gates.mix(r5_l4, c_r5_fixed, r3_fixed2_flops_total)
        r5_fmix_pos = (1.0 - ft_r5[3]) * r5_l4[:, ft_r5[1] - 1] + ft_r5[3] * r5_l4[:, ft_r5[2] - 1]
        art_R5_fmix = p73.article_sums(r5_fmix_pos, dev_offsets)
        r5_fmix_bpb = float(ft_r5[0] / nb_dev)
        print(f"[REF-075-R5-HP] eq_r3_f2 Fmix = {r5_fmix_bpb:.6f} bpb", flush=True)

        sel_path = WORKDIR / "selectors_r6b_078.pt"
        saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu") if args.mode == "replay" else {}
        new_sels = {}

        arms_out = {}
        art_store = {}
        raw_fixed_bpb = {}

        for a_idx, arm in enumerate(ALL_ARMS):
            spec = m6b.ARM_SPECS[arm]
            use_coop = spec["use_coop"]
            use_requery = spec["use_requery"]
            pt_path = WORKDIR / f"model_{arm}_s8192_seed{SEED}.pt"
            tlog = json.loads((WORKDIR / f"train_log_{arm}.json").read_text())

            print(f"\n==================== Evaluating {spec['label']} ({arm}) ====================", flush=True)
            w_bin, pe_bin = export_r6b_weights(pt_path, tmp_dir, arm)
            dev_l4, dev_h1, dev_sc, dev_ent, dev_rows, dev_scoop = run_r6b_extract(
                arm, vocab_bin, w_bin, pe_bin, "dev", n_dev, tmp_dir, arm
            )
            w_rows, p_rows, s_rows = dev_rows[:, 0], dev_rows[:, 1], dev_rows[:, 2]

            nc_res = run_negative_controls_arm(arm, vocab_bin, w_bin, pe_bin, dev_l4, dev_offsets, tmp_dir)
            if not nc_res["pass"]:
                raise RuntimeError(f"Negative control FAILED on {arm}: {nc_res}")

            c_fixed = m6b.cost_r6b(w_rows, p_rows, s_rows, use_requery=use_requery)
            c_coop = m6b.cost_r6b(
                w_rows, p_rows, s_rows, use_requery=use_requery,
                in_dim=COOP_COST_SPEC["in_dim"], hidden=COOP_COST_SPEC["hidden"],
                needs_p1=False, needs_hier_ent=True,
            )
            c_h0 = m6b.cost_r6b(
                w_rows, p_rows, s_rows, use_requery=use_requery,
                in_dim=H0_SPEC["in_dim"], hidden=H0_SPEC["hidden"],
                needs_p1=False, needs_hier_ent=True,
            )

            fixed_loops = []
            for k in range(4):
                bpb = float(dev_l4[:, k].sum() / nb_dev)
                mb = float(dev_l4[:, k].mean())
                fixed_loops.append({
                    "k": k + 1, "bpb": bpb, "ppl": float(2.0 ** mb),
                    "delta_vs_r3_bpb": float(bpb - r3_fixed_bpb[k]),
                    "total_flops": float(c_fixed[:, k].sum()),
                    "flops_ratio_vs_r3_same_k": float(c_fixed[:, k].sum() / c_r3_fixed[:, k].sum()),
                })
                print(f"  [FIXED k={k+1}] bpb={bpb:.6f} (vs R3={bpb - r3_fixed_bpb[k]:+.6f})", flush=True)
            raw_fixed_bpb[arm] = [x["bpb"] for x in fixed_loops]

            budget_list = [
                ("1.5", float((c_fixed[:, 0] + 0.5 * (c_fixed[:, 1] - c_fixed[:, 0])).sum())),
                ("2.0", float(c_fixed[:, 1].sum())),
                ("2.5", float((c_fixed[:, 1] + 0.5 * (c_fixed[:, 2] - c_fixed[:, 1])).sum())),
                ("eq_r3_f2", r3_fixed2_flops_total),
            ]
            c_sel_primary = c_coop if use_coop else c_h0
            oracle = {}
            true_gains_dev = dev_l4[:, :1] - dev_l4
            for b_label, budget_val in budget_list:
                ft = gates.mix(dev_l4, c_fixed, budget_val)
                mix_bpb = float(ft[0] / nb_dev)
                # Hindsight oracle without selector overhead & with selector overhead
                _, opt_d_fix, _ = gates.choose(true_gains_dev, c_fixed, budget_val, equalize=True)
                oracle_fix_bpb = float(dev_l4[np.arange(n_dev), opt_d_fix].sum() / nb_dev)
                _, opt_d_sel, _ = gates.choose(true_gains_dev, c_sel_primary, budget_val, equalize=True)
                oracle_sel_bpb = float(dev_l4[np.arange(n_dev), opt_d_sel].sum() / nb_dev)
                # Exact 072 §3.3 dual Lagrangian lower bound (with & without selector overhead)
                dl_fix = dual_lagrangian_lower_bound(dev_l4, c_fixed, budget_val, nb_dev)
                dl_sel = dual_lagrangian_lower_bound(dev_l4, c_sel_primary, budget_val, nb_dev)
                oracle[b_label] = {
                    "budget_flops": budget_val,
                    "fixed_mix_bpb": mix_bpb,
                    "fixed_mix_spec": list(ft),
                    "hindsight_fix_bpb": oracle_fix_bpb,
                    "hindsight_sel_bpb": oracle_sel_bpb,
                    "dual_lower_fix_bpb": dl_fix["dual_lower_bpb"],
                    "dual_lower_sel_bpb": dl_sel["dual_lower_bpb"],
                    "dual_room_fix_pct": float(100.0 * (mix_bpb - dl_fix["dual_lower_bpb"]) / mix_bpb),
                    "dual_room_sel_pct": float(100.0 * (mix_bpb - dl_sel["dual_lower_bpb"]) / mix_bpb),
                }
            eq_o = oracle["eq_r3_f2"]
            print(
                f"  [GATE1 eq_r3_f2] Fmix={eq_o['fixed_mix_bpb']:.6f} | dual_sel={eq_o['dual_lower_sel_bpb']:.6f} "
                f"(room=+{eq_o['dual_room_sel_pct']:.4f}%)",
                flush=True,
            )

            ft_eq = eq_o["fixed_mix_spec"]
            fmix_eq_pos = (1.0 - ft_eq[3]) * dev_l4[:, ft_eq[1] - 1] + ft_eq[3] * dev_l4[:, ft_eq[2] - 1]
            art_store[f"{arm}__fmix_eq"] = p73.article_sums(fmix_eq_pos, dev_offsets)

            # Extract train_sel once per arm in full mode
            tr_l4 = tr_h1 = tr_sc = tr_scoop = tr_gains = None
            if args.mode == "full":
                tr_l4, tr_h1, tr_sc, _, _, tr_scoop = run_r6b_extract(
                    arm, vocab_bin, w_bin, pe_bin, "train_sel", n_train, tmp_dir, arm
                )
                tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)

            edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
            pairs = gates.match(dev_ent, w_rows, dev_doc_ids, classes[dev_prev_tok], edges)

            # Build selector candidates for this arm
            sel_candidates = []
            if use_coop:
                sel_candidates.append(("coop_direct", c_coop, dev_scoop.astype(np.float64)))
                cal_key = f"{arm}__coop_cal"
                if args.mode == "full":
                    cal_params = fit_affine_calibration(tr_scoop, tr_gains)
                    new_sels[cal_key] = cal_params
                else:
                    cal_params = saved_sels[cal_key]
                sel_candidates.append(("coop_cal", c_coop, apply_affine_calibration(dev_scoop, cal_params)))

            # Post-hoc H0_nop1_hier (always evaluated on Base/Requery, and also on Coop/Full for comparison)
            h0_key = f"{arm}__H0_nop1_hier"
            if args.mode == "full":
                x_tr = np.concatenate([tr_h1, tr_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
                mlp, _ = p73.train_selector(h0_key, x_tr, tr_gains, hidden=H0_SPEC["hidden"], epochs=SEL_EPOCHS, seed=SEED_SEL + a_idx)
                del x_tr
                new_sels[h0_key] = mlp.state_dict()
            else:
                mlp = p73.SelectorMLP(H0_SPEC["in_dim"], H0_SPEC["hidden"])
                mlp.load_state_dict(saved_sels[h0_key])
                mlp.eval()
            x_dev = np.concatenate([dev_h1, dev_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
            g_hat_h0 = p73.infer_gains(mlp, x_dev)
            del x_dev
            sel_candidates.append(("H0_nop1_hier", c_h0, g_hat_h0))

            selectors_out = {}
            for sname, c_sel, g_hat in sel_candidates:
                pred_diag = {}
                for k in (1, 2, 3):
                    yt, yp = true_gains_dev[:, k], g_hat[:, k]
                    r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
                    mse = float(np.mean((yt - yp) ** 2))
                    var = float(np.var(yt))
                    pred_diag[f"g{k+1}"] = {"pearson_r": r_val, "r2": float(1.0 - mse / var) if var > 0 else 0.0}

                budgets_res = {}
                for b_label, budget_val in budget_list:
                    depths, cal_info = calibrate_5fold_budget(g_hat, c_sel, budget_val, dev_doc_ids)
                    bres, art_M, _ = eval_selector_budget(
                        arm, sname, b_label, depths, cal_info, dev_l4, c_fixed, c_sel, budget_val,
                        vocab_bin, w_bin, pe_bin, dev_offsets, nb_dev, boot_idx, boot_bytes,
                        art_R3_F2, art_R5_fmix, tmp_dir,
                        pairs=(pairs if b_label in ("2.0", "eq_r3_f2") else None),
                    )
                    budgets_res[b_label] = bres
                    art_store[f"{arm}__{sname}__{b_label}"] = art_M
                    if b_label == "eq_r3_f2":
                        vo = bres["vs_own_fmix"]
                        vr = bres["vs_r3_fixed2"]
                        print(
                            f"  [{arm:11s}|{sname:12s}|eq_r3_f2] r2={pred_diag['g2']['pearson_r']:.4f} "
                            f"M={bres['M_bpb']:.6f} vsFmix={vo['rel_gain_pct']:+.4f}% "
                            f"[{vo['rel_gain_ci95_pct'][0]:+.4f},{vo['rel_gain_ci95_pct'][1]:+.4f}] "
                            f"vsR3={vr['rel_gain_pct']:+.4f}% d={[round(x,2) for x in bres['depth_ratios']]} "
                            f"ratio={cal_info['flops_ratio']:.4f}",
                            flush=True,
                        )
                selectors_out[sname] = {"pred_diag": pred_diag, "budgets": budgets_res}

            primary_sel = "coop_cal" if use_coop else "H0_nop1_hier"
            arms_out[arm] = {
                "arm": arm,
                "label": spec["label"],
                "use_coop": use_coop,
                "use_requery": use_requery,
                "primary_selector": primary_sel,
                "train_log": {
                    "elapsed_s": tlog["elapsed_s"],
                    "tok_per_s": tlog["tok_per_s"],
                    "final_lam": tlog["final_lam"],
                    "max_collapse_streak": tlog["max_collapse_streak"],
                    "final_obj": tlog["final_obj"],
                    "final_exit_bits": tlog["final_exit_bits"],
                    "last_checkpoint": tlog["checkpoints"][-1] if tlog.get("checkpoints") else {},
                },
                "negative_controls": nc_res,
                "fixed_loops": fixed_loops,
                "oracle": oracle,
                "selectors": selectors_out,
            }

        if args.mode == "full":
            torch.save(new_sels, sel_path)
            print(f"\n[SAVED] {sel_path} ({sel_path.stat().st_size:,} bytes)", flush=True)

        # Add cross-arm paired comparisons (vs R6b-Base Fmix and vs R6b-Base M)
        art_base_fmix = art_store["r6b_base__fmix_eq"]
        art_base_M = art_store["r6b_base__H0_nop1_hier__eq_r3_f2"]
        for arm in ALL_ARMS:
            for sname, sdata in arms_out[arm]["selectors"].items():
                art_M = art_store[f"{arm}__{sname}__eq_r3_f2"]
                eq = sdata["budgets"]["eq_r3_f2"]
                eq["vs_base_fmix"] = rel_gain_ci(art_M, art_base_fmix, nb_dev, boot_idx, boot_bytes)
                eq["vs_base_M"] = rel_gain_ci(art_M, art_base_M, nb_dev, boot_idx, boot_bytes)

        # 2x2 Factorial Decomposition
        def pair_row(name: str, arm_a: str, arm_b: str):
            sa = arms_out[arm_a]["primary_selector"]
            sb = arms_out[arm_b]["primary_selector"]
            fmix_a = arms_out[arm_a]["oracle"]["eq_r3_f2"]["fixed_mix_bpb"]
            fmix_b = arms_out[arm_b]["oracle"]["eq_r3_f2"]["fixed_mix_bpb"]
            cmp_M = rel_gain_ci(
                art_store[f"{arm_a}__{sa}__eq_r3_f2"],
                art_store[f"{arm_b}__{sb}__eq_r3_f2"],
                nb_dev, boot_idx, boot_bytes,
            )
            return {
                "name": name,
                "fmix_diff_bpb": float(fmix_a - fmix_b),
                "fmix_gain_pct": float(100.0 * (fmix_b - fmix_a) / fmix_b),
                "M_diff_bpb": cmp_M["diff_bpb"],
                "M_gain_pct": cmp_M["rel_gain_pct"],
                "M_gain_ci95_pct": cmp_M["rel_gain_ci95_pct"],
                "f3_diff_bpb": float(raw_fixed_bpb[arm_a][2] - raw_fixed_bpb[arm_b][2]),
                "f4_diff_bpb": float(raw_fixed_bpb[arm_a][3] - raw_fixed_bpb[arm_b][3]),
            }

        f_base = arms_out["r6b_base"]["oracle"]["eq_r3_f2"]["fixed_mix_bpb"]
        f_req = arms_out["r6b_requery"]["oracle"]["eq_r3_f2"]["fixed_mix_bpb"]
        f_coop = arms_out["r6b_coop"]["oracle"]["eq_r3_f2"]["fixed_mix_bpb"]
        f_full = arms_out["r6b_full"]["oracle"]["eq_r3_f2"]["fixed_mix_bpb"]

        m_base = arms_out["r6b_base"]["selectors"]["H0_nop1_hier"]["budgets"]["eq_r3_f2"]["M_bpb"]
        m_req = arms_out["r6b_requery"]["selectors"]["H0_nop1_hier"]["budgets"]["eq_r3_f2"]["M_bpb"]
        m_coop = arms_out["r6b_coop"]["selectors"]["coop_cal"]["budgets"]["eq_r3_f2"]["M_bpb"]
        m_full = arms_out["r6b_full"]["selectors"]["coop_cal"]["budgets"]["eq_r3_f2"]["M_bpb"]

        factorial_2x2 = {
            "rows": [
                pair_row("Requery 純効果 (Requery vs Base)", "r6b_requery", "r6b_base"),
                pair_row("Requery 純効果 (Full vs Coop)", "r6b_full", "r6b_coop"),
                pair_row("Coop 純効果 (Coop vs Base)", "r6b_coop", "r6b_base"),
                pair_row("Coop 純効果 (Full vs Requery)", "r6b_full", "r6b_requery"),
                pair_row("総合効果 (Full vs Base)", "r6b_full", "r6b_base"),
            ],
            "interaction_fmix_bpb": float(f_full - f_coop - f_req + f_base),
            "interaction_M_bpb": float(m_full - m_coop - m_req + m_base),
            "weakening_coop_vs_base_fmix_pct": float(100.0 * (f_base - f_coop) / f_base),
            "weakening_full_vs_base_fmix_pct": float(100.0 * (f_base - f_full) / f_base),
        }

        # Branching verdict per Astra 072 §3.3
        best_M = 1e9
        best_arm = None
        best_sel = None
        for arm in ALL_ARMS:
            for sname, sdata in arms_out[arm]["selectors"].items():
                eq = sdata["budgets"]["eq_r3_f2"]
                if eq["M_bpb"] < best_M:
                    best_M = eq["M_bpb"]
                    best_arm = arm
                    best_sel = sname

        best_eq = arms_out[best_arm]["selectors"][best_sel]["budgets"]["eq_r3_f2"]
        best_vs_t6 = best_eq["vs_own_fmix"]["rel_gain_pct"]
        best_vs_t6_lo = best_eq["vs_own_fmix"]["rel_gain_ci95_pct"][0]
        best_vs_r3 = best_eq["vs_r3_fixed2"]["rel_gain_pct"]
        best_room_sel = arms_out[best_arm]["oracle"]["eq_r3_f2"]["dual_room_sel_pct"]

        all_nc_ok = all(arms_out[a]["negative_controls"]["pass"] for a in ALL_ARMS)
        all_budget_ok = all(
            arms_out[a]["selectors"][arms_out[a]["primary_selector"]]["budgets"]["eq_r3_f2"]["calibration_5fold"]["within_1pct"]
            for a in ALL_ARMS
        )
        passed_1pct_t6 = bool(best_vs_t6 >= 1.0 and best_vs_t6_lo > 0.0)
        passed_1pct_r3 = bool(best_vs_r3 >= 1.0)
        has_room = bool(best_room_sel >= 1.0)

        if not (all_nc_ok and all_budget_ok):
            v_code = "STEP0_FIX"
            v_sum = "負対照または予算制約(±1%)違反を検出。STEP 0 へ戻る。"
            v_next = "実装修正後に再検証。"
        elif passed_1pct_t6:
            v_code = "PROCEED_3SEEDS"
            v_sum = f"{best_arm}/{best_sel} が自本体 Fmix 比 {best_vs_t6:+.4f}% で 1.0% 閾値を突破。"
            v_next = "構成を凍結し 3 seed (67, 68, 69) 追試へ進む。"
        elif has_room:
            v_code = "PLAN_B_2STAGE_STOP"
            v_sum = f"選択費込み診断下界は +{best_room_sel:.4f}% (>=1.0%) の余地があるが、1段実走は {best_vs_t6:+.4f}% で未達。"
            v_next = "Plan B (R6b-alt: 第2周語読取り後の2段停止) を実装・評価し、未達なら Plan C へ。"
        else:
            v_code = "PLAN_C_BACKBONE"
            v_sum = f"選択費込み診断下界でも +{best_room_sel:.4f}% (<1.0%) であり本体側が律速。"
            v_next = "Plan C (16,384 更新延長または非対称 FFN 512/1024) へ進む。"

        summary = {
            "date": "2026-12-16",
            "experiment": "v3_p40_r6b_078",
            "mode": args.mode,
            "colab_ccu": 0.0,
            "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=1)",
            "sealed_test_touched": False,
            "dev_tokens": n_dev,
            "dev_bytes": nb_dev,
            "dev_articles": n_docs,
            "train_sel_tokens": n_train,
            "step0_report": step0_report,
            "ref_r3": {"fixed_bpb": r3_fixed_bpb, "fixed2_bpb": R3_F2_bpb, "fixed2_flops_total": r3_fixed2_flops_total},
            "ref_r5_hierparent": {"eq_r3_f2_fmix_bpb": r5_fmix_bpb},
            "arms": arms_out,
            "factorial_2x2": factorial_2x2,
            "branch_verdict": {
                "code": v_code,
                "summary": v_sum,
                "next_action": v_next,
                "best_arm": best_arm,
                "best_selector": best_sel,
                "best_M_bpb": float(best_M),
                "best_vs_own_fmix_pct": float(best_vs_t6),
                "best_vs_r3_pct": float(best_vs_r3),
                "best_dual_room_sel_pct": float(best_room_sel),
                "passed_1pct_t6": passed_1pct_t6,
                "passed_1pct_r3": passed_1pct_r3,
                "has_lower_bound_room": has_room,
            },
            "eval_elapsed_s": round(time.time() - t_start, 2),
        }

        sum_path = WORKDIR / "summary.json"
        if args.mode == "replay" and sum_path.exists():
            prev = json.loads(sum_path.read_text())
            max_bpb_diff = 0.0
            for arm in ALL_ARMS:
                for k in range(4):
                    max_bpb_diff = max(
                        max_bpb_diff,
                        abs(prev["arms"][arm]["fixed_loops"][k]["bpb"] - summary["arms"][arm]["fixed_loops"][k]["bpb"]),
                    )
                for sname in summary["arms"][arm]["selectors"]:
                    for b_lbl in ("1.5", "2.0", "2.5", "eq_r3_f2"):
                        max_bpb_diff = max(
                            max_bpb_diff,
                            abs(
                                prev["arms"][arm]["selectors"][sname]["budgets"][b_lbl]["M_bpb"]
                                - summary["arms"][arm]["selectors"][sname]["budgets"][b_lbl]["M_bpb"]
                            ),
                        )
            print(f"\n[REPLAY-VERIFY] max_bpb_diff vs saved summary.json = {max_bpb_diff:.3e}", flush=True)
            if max_bpb_diff >= 1e-9:
                raise RuntimeError(f"Replay mismatch: max_bpb_diff={max_bpb_diff:.3e} >= 1e-9")
        else:
            sum_path.write_text(json.dumps(summary, indent=2))
            write_result_md(summary, WORKDIR / "RESULT.md")
            print(f"\n[SAVED] {sum_path} & {WORKDIR / 'RESULT.md'} ({summary['eval_elapsed_s']}s)", flush=True)

        print(f"[VERDICT] {v_code}: {v_sum}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
