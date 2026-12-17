#!/usr/bin/env python3
"""Consultation 080 (Astra 072 Q3 Step 2): Plan B (2-Stage Stop) vs Plan C (Asymmetric FFN).
Full dev 320-article (262,299 positions) closed-loop evaluation & --replay verification.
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
DIR_078 = Path(__file__).resolve().parent.parent / "078"
WORKDIR = Path(__file__).resolve().parent

BIN_PBC = WORKDIR / "train_planbc_p40"
BIN_R6B = DIR_078 / "train_r6b_p40"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_R5_HP_PT = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"
MODEL_078_BASE_PT = DIR_078 / "model_r6b_base_s8192_seed67.pt"
MODEL_078_COOP_PT = DIR_078 / "model_r6b_coop_s8192_seed67.pt"
SELS_078_PT = DIR_078 / "selectors_r6b_078.pt"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_073))
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(DIR_078))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r6b as m6b  # noqa: E402
import model_planbc as mpbc  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import run_probe_073 as p73  # noqa: E402

D_MODEL = 256
SEED = 67
SEED_SEL = 80
BOOT_N = 2000
BOOT_SEED = 20261216
TOL_NC = 1e-5
SEL_EPOCHS = 8
ALL_ARMS = ("planb_2stage", "planc_asym", "planc_base")
H0_SPEC = {"in_dim": 260, "hidden": 64, "sc_cols": [3, 4, 5, 6]}


def run_gpu(cmd: list[str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run(cmd, env=env, check=True)


def export_planbc_weights(pt_path: Path, out_dir: Path, tag: str) -> tuple[Path, Path]:
    net = mpbc.PlanBCNet().float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = out_dir / f"{tag}_w.bin"
    pe_bin = out_dir / f"{tag}_pe.bin"
    net.flatten_params().tofile(w_bin)
    net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_planbc_extract(arm: str, vocab_bin: Path, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(f"{pfx}_l4.f64")
    p_h1 = Path(f"{pfx}_h1.f32")
    p_sc = Path(f"{pfx}_sc.f32")
    p_ent = Path(f"{pfx}_ent.f64")
    p_rows = Path(f"{pfx}_rows.i32")
    p_scoo = Path(f"{pfx}_scoop.f32")
    run_gpu([
        str(BIN_PBC), "--extract", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_scoo),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(p_h1, dtype=np.float32).reshape(n_tok, D_MODEL)
    sc = np.fromfile(p_sc, dtype=np.float32).reshape(n_tok, 10)
    ent = np.fromfile(p_ent, dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    s_pred = np.fromfile(p_scoo, dtype=np.float32).reshape(n_tok, 4)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows, p_scoo):
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows, s_pred


def run_planbc_eval_mj(arm: str, vocab_bin: Path, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str):
    d_u8 = (depths_0idx.astype(np.uint8) + 1)
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    d_u8.tofile(p_dep)
    run_gpu([
        str(BIN_PBC), "--eval-mj", arm, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(p_dep), str(p_m), str(p_j),
    ])
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def planb_decide(s1: np.ndarray, s2: np.ndarray, c: np.ndarray, lam: float) -> np.ndarray:
    """2-stage causal decision: Stage 1 stops at loop 1 if s1 <= lam*(c1-c0) (Stage 2 not executed);
    otherwise Stage 2 chooses argmax_{j in {0,1,2}} (s2_j - lam*(c_{j+1}-c1)).
    """
    cont = s1 > (lam * (c[:, 1] - c[:, 0]))
    u2 = s2 - lam * (c[:, 1:4] - c[:, 1:2])
    k2 = np.argmax(u2, axis=1) + 1
    return np.where(cont, k2, 0).astype(np.int64)


def calibrate_5fold_planb(s1: np.ndarray, s2: np.ndarray, c_arm: np.ndarray, target_budget_total: float, doc_ids: np.ndarray):
    n_tok = len(doc_ids)
    depths = np.zeros(n_tok, dtype=np.int64)
    prices = []
    for fold in range(5):
        val_mask = (doc_ids % 5) == fold
        tr_mask = ~val_mask
        tr_frac = float(tr_mask.sum()) / float(n_tok)
        tr_budget = target_budget_total * tr_frac

        s1_tr, s2_tr, c_tr = s1[tr_mask], s2[tr_mask], c_arm[tr_mask]
        idx_tr = np.arange(len(s1_tr))

        def cost_at(lam: float) -> float:
            d = planb_decide(s1_tr, s2_tr, c_tr, lam)
            return float(c_tr[idx_tr, d].sum())

        lo = 0.0
        if cost_at(0.0) <= tr_budget:
            best_lam = 0.0
        else:
            hi = 1e-7
            for _ in range(50):
                if cost_at(hi) <= tr_budget:
                    break
                hi *= 2.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if cost_at(mid) > tr_budget:
                    lo = mid
                else:
                    hi = mid
            best_lam = hi if abs(cost_at(hi) - tr_budget) <= abs(cost_at(lo) - tr_budget) else lo
        prices.append(float(best_lam))
        depths[val_mask] = planb_decide(s1[val_mask], s2[val_mask], c_arm[val_mask], best_lam)

    actual_flops = float(c_arm[np.arange(n_tok), depths].sum())
    ratio = actual_flops / target_budget_total
    return depths, {
        "target_flops": float(target_budget_total),
        "actual_flops": actual_flops,
        "flops_ratio": float(ratio),
        "within_1pct": bool(abs(ratio - 1.0) <= 0.01),
        "fold_prices": prices,
    }


def fit_affine_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x64 = x.astype(np.float64)
    y64 = y.astype(np.float64)
    vx = float(np.var(x64))
    if vx > 1e-12:
        a = float(np.cov(x64, y64, ddof=0)[0, 1] / vx)
        b = float(np.mean(y64) - a * np.mean(x64))
    else:
        a, b = 0.0, float(np.mean(y64))
    return a, b


def fit_planb_calibration(s_tr: np.ndarray, l4_tr: np.ndarray, c_tr: np.ndarray, lam_train: float, r3_ref_train: float) -> dict:
    """Zero-FLOPs affine calibration for Plan B on train_sel:
    - Stage 2: s2_1 -> (ell1 - ell2), s2_2 -> (ell1 - ell3)
    - Stage 1: s1 -> expected continue gain using Stage 2 calibrated decisions at lam_train
    """
    s1_tr = s_tr[:, 0].astype(np.float64)
    s2_tr = s_tr[:, 1:4].astype(np.float64).copy()
    s2_tr[:, 0] = 0.0

    a2 = [0.0, 1.0, 1.0]
    b2 = [0.0, 0.0, 0.0]
    for j in (1, 2):
        aj, bj = fit_affine_1d(s2_tr[:, j], l4_tr[:, 1] - l4_tr[:, j + 1])
        a2[j], b2[j] = aj, bj

    s2_cal = np.zeros_like(s2_tr)
    s2_cal[:, 1] = a2[1] * s2_tr[:, 1] + b2[1]
    s2_cal[:, 2] = a2[2] * s2_tr[:, 2] + b2[2]

    # Stage 2 choice at training price (in bits/FLOP)
    lam_flop = lam_train / r3_ref_train
    u2 = s2_cal - lam_flop * (c_tr[:, 1:4] - c_tr[:, 1:2])
    k2 = np.argmax(u2, axis=1) + 1
    idx = np.arange(len(l4_tr))
    y1 = (l4_tr[:, 0] - l4_tr[idx, k2]) - lam_flop * (c_tr[idx, k2] - c_tr[:, 1])
    a1, b1 = fit_affine_1d(s1_tr, y1)
    return {"a1": a1, "b1": b1, "a2": a2, "b2": b2}


def apply_planb_calibration(s: np.ndarray, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    s1 = s[:, 0].astype(np.float64) * cal["a1"] + cal["b1"]
    s2 = np.zeros((len(s), 3), dtype=np.float64)
    s2[:, 1] = s[:, 2].astype(np.float64) * cal["a2"][1] + cal["b2"][1]
    s2[:, 2] = s[:, 3].astype(np.float64) * cal["a2"][2] + cal["b2"][2]
    return s1, s2


def run_negative_controls_arm(
    arm: str, vocab_bin: Path, w_bin: Path, pe_bin: Path,
    dev_l4: np.ndarray, dev_offsets: np.ndarray, tmp_dir: Path,
) -> dict:
    n_dev = len(dev_l4)
    F2 = dev_l4[:, 1]
    rng = np.random.default_rng(8010 + ALL_ARMS.index(arm))
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = dev_l4[np.arange(n_dev), rand_d0]
    M_rand, J_rand = run_planbc_eval_mj(arm, vocab_bin, w_bin, pe_bin, rand_d0, tmp_dir, f"nc_{arm}_r")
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
    M_a, _ = run_planbc_eval_mj(arm, vocab_bin, w_bin, pe_bin, d_a, tmp_dir, f"nc_{arm}_a")
    M_b, _ = run_planbc_eval_mj(arm, vocab_bin, w_bin, pe_bin, d_b, tmp_dir, f"nc_{arm}_b")
    max_wt = 0.0
    for _, fp, s1 in flips:
        max_wt = max(max_wt, abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum())))
    passed = bool(max_jf < TOL_NC and max_mi < TOL_NC and max_wt < TOL_NC)
    print(f"  [NC-{arm:12s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} PASS={passed}", flush=True)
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
    art_refs: dict[str, np.ndarray],
    tmp_dir: Path, pairs: np.ndarray | None = None,
):
    n_dev = len(depths)
    rows = np.arange(n_dev)
    F2_pos = dev_l4[:, 1]
    I_pos = dev_l4[rows, depths]
    M_pos, J_pos = run_planbc_eval_mj(arm, vocab_bin, w_bin, pe_bin, depths, tmp_dir, f"{arm}_{sel_name}_{b_name}")

    ft = gates.mix(dev_l4, c_fixed, target_budget)
    fmix_bpb = float(ft[0] / nb_dev)
    fmix_pos = (1.0 - ft[3]) * dev_l4[:, ft[1] - 1] + ft[3] * dev_l4[:, ft[2] - 1]
    art_fmix = p73.article_sums(fmix_pos, dev_offsets)
    art_M = p73.article_sums(M_pos, dev_offsets)

    vs_own_fmix = e78.rel_gain_ci(art_M, art_fmix, nb_dev, boot_idx, boot_bytes)
    vs_r3_f2 = e78.rel_gain_ci(art_M, art_refs["r3_f2"], nb_dev, boot_idx, boot_bytes)
    vs_r5_fmix = e78.rel_gain_ci(art_M, art_refs["r5_fmix"], nb_dev, boot_idx, boot_bytes)
    vs_078_base_fmix = e78.rel_gain_ci(art_M, art_refs["r6b_base_fmix"], nb_dev, boot_idx, boot_bytes)
    vs_078_coop_M = e78.rel_gain_ci(art_M, art_refs["r6b_coop_M"], nb_dev, boot_idx, boot_bytes)

    rng_rf = np.random.default_rng(8000 + abs(hash((arm, sel_name, b_name))) % 100000)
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
        M_sw, _ = run_planbc_eval_mj(arm, vocab_bin, w_bin, pe_bin, sw_d, tmp_dir, f"{arm}_{sel_name}_{b_name}_sw")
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
        "vs_r6b_coop_M": vs_078_coop_M,
        "vs_r6b_base_fmix": vs_078_base_fmix,
        "vs_r5_hierparent_fmix": vs_r5_fmix,
        "vs_r3_fixed2": vs_r3_f2,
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
    arms = summary["arms"]
    ref78 = summary["ref_078"]
    verdict = summary["verdict"]

    lines = []
    lines.append("# Consultation 080 (Astra 072 Q3 Step 2): Plan B（2段停止）vs Plan C（非対称FFN）直接対決")
    lines.append("")
    lines.append(f"- **日付**: {summary['date']} | **GPU**: Tesla P40 (`CUDA_VISIBLE_DEVICES=1`) | **Colab CCU**: `0.00 CCU` | **`sealed_test` 接触**: なし（`false`）")
    lines.append(f"- **共通出発点**: `R5-HierParent` 4,096 更新保存点（seed 67, `d=256, K=4`）から追加 4,096 更新（計 8,192 更新、同一データ順）")
    lines.append(f"- **判定**: **`{verdict['code']}`** — {verdict['summary']}")
    lines.append("")

    lines.append("## 1. STEP 0 必須ゲート（CPU 逐次 autograd vs P40 CUDA・構造検査・記憶分離負対照）")
    lines.append("")
    lines.append("| Arm | logits 最大差 | s 出力最大差 | CE 損失最大差 | 勾配最大差 (base / s1c / pb1 / pb2) | AdamW 3更新後重み | 判定 |")
    lines.append("|---|---:|---:|---:|---|---:|---|")
    for arm in ALL_ARMS:
        p = s0["cpu_cuda_parity"][arm]
        lines.append(
            f"| `{arm}` | `{p['max_abs_diff_logits']:.2e}` | `{p['max_abs_diff_s_pred']:.2e}` | "
            f"`{p['max_abs_diff_exit_ce_bits']:.2e}` | "
            f"`{p['max_abs_diff_grad_base']:.2e}` / `{p['max_abs_diff_grad_s1c']:.2e}` / "
            f"`{p['max_abs_diff_grad_pb1']:.2e}` / `{p['max_abs_diff_grad_pb2']:.2e}` | "
            f"`{p['max_abs_diff_weights_3steps']:.2e}` | {'PASS' if p['pass'] else 'FAIL'} |"
        )
    st = s0["planc_asym_structural"]
    lines.append("")
    lines.append(f"- **Plan C 非対称 FFN 構造検査**（上位 512ch 変更時の 1 周目 logits 差）: `loop1_diff={st['loop1_upper512_diff']:.3e}`, `loop234_diff={st['loop234_upper512_diff']:.4f}` → **{'PASS' if st['pass'] else 'FAIL'}**")
    for arm in ("planb_2stage", "planc_asym"):
        ms = s0["memory_separation_dev"][arm]
        lines.append(
            f"- **記憶分離負対照（`{arm}`・全 dev {ms['positions_tested']:,} 位置・{ms['articles_tested']} 記事）**: "
            f"`|J-F|={ms['max_abs_J_minus_F']:.3e}`, `|M-I|={ms['max_abs_M_minus_I']:.3e}`, `|w_t|={ms['max_abs_wt']:.3e}` → **{'PASS' if ms['pass'] else 'FAIL'}**"
        )
    lines.append("")

    lines.append("## 2. Plan B vs Plan C vs 078 R6b-Coop 総合比較表（全 dev 320 記事・主点 `eq_r3_f2`）")
    lines.append("")
    lines.append("| Arm / 停止器 | 固定1周 | 固定2周 | 固定3周 | 固定4周 | `Fmix` (`eq_r3_f2`) | 診断下界 (選択費込) | 実走 `M` (bpb) | 対自本体`Fmix` [95% CI] | 対`R6b-Coop M` [95% CI] | 深さ比 (1/2/3/4) | FLOPs比 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
    # 078 R6b-Coop reference row
    c78 = ref78["r6b_coop"]
    lines.append(
        f"| `078 R6b-Coop / coop_cal` (参照) | {c78['fixed_bpb'][0]:.6f} | {c78['fixed_bpb'][1]:.6f} | {c78['fixed_bpb'][2]:.6f} | {c78['fixed_bpb'][3]:.6f} | "
        f"{c78['fmix_bpb']:.6f} | {c78['dual_lower_sel_bpb']:.6f} | **{c78['M_bpb']:.6f}** | "
        f"+{c78['vs_own_fmix_pct']:.4f}% | +0.0000% (基準) | {c78['depth_ratios'][0]:.2f}/{c78['depth_ratios'][1]:.2f}/{c78['depth_ratios'][2]:.2f}/{c78['depth_ratios'][3]:.2f} | 1.0000 |"
    )
    for arm in ALL_ARMS:
        a = arms[arm]
        fl = [x["bpb"] for x in a["fixed_loops"]]
        eq_o = a["oracle"]["eq_r3_f2"]
        for sname, sdata in a["selectors"].items():
            eq = sdata["budgets"]["eq_r3_f2"]
            vo = eq["vs_own_fmix"]
            vc = eq["vs_r6b_coop_M"]
            dr = eq["depth_ratios"]
            lines.append(
                f"| `{a['label']} / {sname}` | {fl[0]:.6f} | {fl[1]:.6f} | {fl[2]:.6f} | {fl[3]:.6f} | "
                f"{eq_o['fixed_mix_bpb']:.6f} | {eq_o['dual_lower_sel_bpb']:.6f} | **{eq['M_bpb']:.6f}** | "
                f"{vo['rel_gain_pct']:+.4f}% [{vo['rel_gain_ci95_pct'][0]:+.4f}, {vo['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{vc['rel_gain_pct']:+.4f}% [{vc['rel_gain_ci95_pct'][0]:+.4f}, {vc['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{dr[0]:.2f}/{dr[1]:.2f}/{dr[2]:.2f}/{dr[3]:.2f} | {eq['calibration_5fold']['flops_ratio']:.4f} |"
            )
    lines.append("")

    lines.append("## 3. 対 `R6b-Base` / 075 `R5` / 元 `R3` 比較・学習時間・記憶分離 NC・`swapM`")
    lines.append("")
    lines.append("| Arm / 主停止器 | 学習時間(s) | 対`R6b-Base Fmix` [95% CI] | 対075 `R5` [95% CI] | 対元`R3` [95% CI] | 下界余地 | 選択器費 | `swapM` (bits) | 学習後 NC |")
    lines.append("|---|---:|---|---|---|---:|---:|---:|---|")
    for arm in ALL_ARMS:
        a = arms[arm]
        sname = a["primary_selector"]
        eq = a["selectors"][sname]["budgets"]["eq_r3_f2"]
        eq_o = a["oracle"]["eq_r3_f2"]
        vb = eq["vs_r6b_base_fmix"]
        v5 = eq["vs_r5_hierparent_fmix"]
        v3 = eq["vs_r3_fixed2"]
        nc = a["negative_controls"]
        lines.append(
            f"| `{a['label']} / {sname}` | {a['train_log']['elapsed_s']:.1f} | "
            f"{vb['rel_gain_pct']:+.4f}% [{vb['rel_gain_ci95_pct'][0]:+.4f}, {vb['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"{v5['rel_gain_pct']:+.4f}% [{v5['rel_gain_ci95_pct'][0]:+.4f}, {v5['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"{v3['rel_gain_pct']:+.4f}% [{v3['rel_gain_ci95_pct'][0]:+.4f}, {v3['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"+{eq_o['dual_room_sel_pct']:.4f}% | {eq['selector_overhead_pct']:.3f}% | {eq['swap_M_bits']:+.1f} | "
            f"`{nc['max_abs_J_minus_F']:.1e}/{nc['max_abs_M_minus_I']:.1e}/{nc['max_abs_wt']:.1e}` |"
        )
    lines.append("")

    lines.append("## 4. 副次予算点（1.5 / 2.0 / 2.5 周）の主要実走 `M`（括弧内は対自本体 `Fmix`）")
    lines.append("")
    lines.append("| Arm / 主停止器 | 1.5周 `M` (vs Fmix / d1比) | 2.0周 `M` (vs Fmix / d1比) | 2.5周 `M` (vs Fmix / d1比) |")
    lines.append("|---|---|---|---|")
    for arm in ALL_ARMS:
        a = arms[arm]
        sname = a["primary_selector"]
        bd = a["selectors"][sname]["budgets"]
        lines.append(
            f"| `{a['label']} / {sname}` | "
            f"{bd['1.5']['M_bpb']:.6f} ({bd['1.5']['vs_own_fmix']['rel_gain_pct']:+.4f}% / d1={bd['1.5']['depth_ratios'][0]:.2f}) | "
            f"{bd['2.0']['M_bpb']:.6f} ({bd['2.0']['vs_own_fmix']['rel_gain_pct']:+.4f}% / d1={bd['2.0']['depth_ratios'][0]:.2f}) | "
            f"{bd['2.5']['M_bpb']:.6f} ({bd['2.5']['vs_own_fmix']['rel_gain_pct']:+.4f}% / d1={bd['2.5']['depth_ratios'][0]:.2f}) |"
        )
    lines.append("")

    lines.append("## 5. 最終判定")
    lines.append("")
    lines.append(f"- **最良対自本体 `Fmix`**: `{verdict['best_t6_arm']} / {verdict['best_t6_sel']}` (`{verdict['best_vs_t6_pct']:+.4f}%`, 1.0% 閾値: {'到達' if verdict['passed_1pct_t6'] else '未達'})")
    lines.append(f"- **最良絶対 `M` (bpb)**: `{verdict['best_M_arm']} / {verdict['best_M_sel']}` (`M = {verdict['best_M_bpb']:.6f} bpb`, 対 `R6b-Coop` `{verdict['best_M_vs_coop_pct']:+.4f}%`)")
    lines.append(f"- **コード**: **`{verdict['code']}`**")
    lines.append(f"- **総括**: {verdict['summary']}")
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    args = ap.parse_args()

    torch.set_num_threads(8)
    t_start = time.time()

    step0_report = json.loads((WORKDIR / "step0_report_planbc.json").read_text())
    if not step0_report.get("all_pass", False):
        raise RuntimeError("STEP 0 report did not pass!")

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = mpbc.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    vb = mpbc.load_vocab_bytes()
    tmp_dir = Path(tempfile.mkdtemp(prefix="planbc_eval_080_"))

    try:
        vocab_bin = mpbc.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        # 1) Reference R3 on dev
        net_r3 = mpbc.R3().float().eval()
        net_r3.load_state_dict(torch.load(MODEL_R3_PT, weights_only=True, map_location="cpu"), strict=True)
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        r3_dev_pfx = p73.run_extract("r3", w_r3, pe_r3, "dev", tmp_dir)
        _, _, r3_losses, _, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)
        c_r3_fixed = p73.cost_exact("r3", r3_lens, 0, 0, 0)
        r3_fixed2_flops_total = float(c_r3_fixed[:, 1].sum())
        art_R3_F2 = p73.article_sums(r3_losses[:, 1], dev_offsets)
        r3_fixed_bpb = [float(r3_losses[:, k].sum() / nb_dev) for k in range(4)]

        # 2) Reference 075 R5-HierParent
        w_r5, pe_r5 = e78.export_r6b_weights(MODEL_R5_HP_PT, tmp_dir, "r5_hp", is_r5_ckpt=True)
        r5_l4, _, _, _, r5_rows, _ = e78.run_r6b_extract("r6b_base", vocab_bin, w_r5, pe_r5, "dev", n_dev, tmp_dir, "r5_hp")
        c_r5_fixed = m6b.cost_r6b(r5_rows[:, 0], r5_rows[:, 1], r5_rows[:, 2], use_requery=False)
        ft_r5 = gates.mix(r5_l4, c_r5_fixed, r3_fixed2_flops_total)
        art_R5_fmix = p73.article_sums((1.0 - ft_r5[3]) * r5_l4[:, ft_r5[1] - 1] + ft_r5[3] * r5_l4[:, ft_r5[2] - 1], dev_offsets)

        # 3) Reference 078 R6b-Base Fmix & 078 R6b-Coop M (exact paired article arrays)
        w_b78, pe_b78 = e78.export_r6b_weights(MODEL_078_BASE_PT, tmp_dir, "r6b_base")
        b78_l4, _, _, _, b78_rows, _ = e78.run_r6b_extract("r6b_base", vocab_bin, w_b78, pe_b78, "dev", n_dev, tmp_dir, "r6b_base")
        c_b78 = m6b.cost_r6b(b78_rows[:, 0], b78_rows[:, 1], b78_rows[:, 2], use_requery=False)
        ft_b78 = gates.mix(b78_l4, c_b78, r3_fixed2_flops_total)
        art_078_base_fmix = p73.article_sums((1.0 - ft_b78[3]) * b78_l4[:, ft_b78[1] - 1] + ft_b78[3] * b78_l4[:, ft_b78[2] - 1], dev_offsets)

        w_c78, pe_c78 = e78.export_r6b_weights(MODEL_078_COOP_PT, tmp_dir, "r6b_coop")
        c78_l4, _, _, _, c78_rows, c78_scoop = e78.run_r6b_extract("r6b_coop", vocab_bin, w_c78, pe_c78, "dev", n_dev, tmp_dir, "r6b_coop")
        c_c78_fix = m6b.cost_r6b(c78_rows[:, 0], c78_rows[:, 1], c78_rows[:, 2], use_requery=False)
        c_c78_sel = m6b.cost_r6b(c78_rows[:, 0], c78_rows[:, 1], c78_rows[:, 2], use_requery=False,
                                 in_dim=m6b.STOP_IN, hidden=m6b.STOP_HID, needs_p1=False, needs_hier_ent=True)
        sels_78 = torch.load(SELS_078_PT, weights_only=True, map_location="cpu")
        g_c78_cal = e78.apply_affine_calibration(c78_scoop, sels_78["r6b_coop__coop_cal"])
        d_c78, _ = e78.calibrate_5fold_budget(g_c78_cal, c_c78_sel, r3_fixed2_flops_total, dev_doc_ids)
        M_c78_pos, _ = e78.run_r6b_eval_mj("r6b_coop", vocab_bin, w_c78, pe_c78, d_c78, tmp_dir, "ref_c78")
        art_078_coop_M = p73.article_sums(M_c78_pos, dev_offsets)
        ft_c78 = gates.mix(c78_l4, c_c78_fix, r3_fixed2_flops_total)
        dl_c78 = e78.dual_lagrangian_lower_bound(c78_l4, c_c78_sel, r3_fixed2_flops_total, nb_dev)
        c78_M_bpb = float(M_c78_pos.sum() / nb_dev)
        c78_fmix_bpb = float(ft_c78[0] / nb_dev)
        c78_counts = np.bincount(d_c78, minlength=4)
        print(f"[REF-078] R6b-Base Fmix={float(ft_b78[0]/nb_dev):.6f} | R6b-Coop M={c78_M_bpb:.6f} (Fmix={c78_fmix_bpb:.6f})", flush=True)

        art_refs = {
            "r3_f2": art_R3_F2,
            "r5_fmix": art_R5_fmix,
            "r6b_base_fmix": art_078_base_fmix,
            "r6b_coop_M": art_078_coop_M,
        }

        sel_path = WORKDIR / "selectors_planbc_080.pt"
        saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu") if args.mode == "replay" else {}
        new_sels = {}

        arms_out = {}
        art_store = {}

        for a_idx, arm in enumerate(ALL_ARMS):
            spec = mpbc.ARM_SPECS[arm]
            use_planb = spec["use_planb"]
            use_coop_1stage = spec["use_coop_1stage"]
            use_asym_ffn = spec["use_asym_ffn"]
            pt_path = WORKDIR / f"model_{arm}_s8192_seed{SEED}.pt"
            tlog = json.loads((WORKDIR / f"train_log_{arm}.json").read_text())

            print(f"\n==================== Evaluating {spec['label']} ({arm}) ====================", flush=True)
            w_bin, pe_bin = export_planbc_weights(pt_path, tmp_dir, arm)
            dev_l4, dev_h1, dev_sc, dev_ent, dev_rows, dev_spred = run_planbc_extract(
                arm, vocab_bin, w_bin, pe_bin, "dev", n_dev, tmp_dir, arm
            )
            w_rows, p_rows, s_rows = dev_rows[:, 0], dev_rows[:, 1], dev_rows[:, 2]

            nc_res = run_negative_controls_arm(arm, vocab_bin, w_bin, pe_bin, dev_l4, dev_offsets, tmp_dir)
            if not nc_res["pass"]:
                raise RuntimeError(f"Negative control FAILED on {arm}: {nc_res}")

            c_fixed = mpbc.cost_planbc(w_rows, p_rows, s_rows, use_asym_ffn=use_asym_ffn, stopper_mode="none")
            c_coop1 = mpbc.cost_planbc(w_rows, p_rows, s_rows, use_asym_ffn=use_asym_ffn, stopper_mode="coop1")
            c_planb = mpbc.cost_planbc(w_rows, p_rows, s_rows, use_asym_ffn=use_asym_ffn, stopper_mode="planb_2s")
            c_h0 = mpbc.cost_planbc(w_rows, p_rows, s_rows, use_asym_ffn=use_asym_ffn, stopper_mode="h0")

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
                print(f"  [FIXED k={k+1}] bpb={bpb:.6f} flops_vs_R3={fixed_loops[-1]['flops_ratio_vs_r3_same_k']:.4f}", flush=True)

            budget_list = [
                ("1.5", float((c_fixed[:, 0] + 0.5 * (c_fixed[:, 1] - c_fixed[:, 0])).sum())),
                ("2.0", float(c_fixed[:, 1].sum())),
                ("2.5", float((c_fixed[:, 1] + 0.5 * (c_fixed[:, 2] - c_fixed[:, 1])).sum())),
                ("eq_r3_f2", r3_fixed2_flops_total),
            ]
            c_sel_primary = c_planb if use_planb else (c_coop1 if use_coop_1stage else c_h0)
            oracle = {}
            true_gains_dev = dev_l4[:, :1] - dev_l4
            for b_label, budget_val in budget_list:
                ft = gates.mix(dev_l4, c_fixed, budget_val)
                mix_bpb = float(ft[0] / nb_dev)
                _, opt_d_fix, _ = gates.choose(true_gains_dev, c_fixed, budget_val, equalize=True)
                oracle_fix_bpb = float(dev_l4[np.arange(n_dev), opt_d_fix].sum() / nb_dev)
                _, opt_d_sel, _ = gates.choose(true_gains_dev, c_sel_primary, budget_val, equalize=True)
                oracle_sel_bpb = float(dev_l4[np.arange(n_dev), opt_d_sel].sum() / nb_dev)
                dl_fix = e78.dual_lagrangian_lower_bound(dev_l4, c_fixed, budget_val, nb_dev)
                dl_sel = e78.dual_lagrangian_lower_bound(dev_l4, c_sel_primary, budget_val, nb_dev)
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

            tr_l4 = tr_h1 = tr_sc = tr_rows = tr_spred = tr_gains = None
            if args.mode == "full":
                tr_l4, tr_h1, tr_sc, _, tr_rows, tr_spred = run_planbc_extract(
                    arm, vocab_bin, w_bin, pe_bin, "train_sel", n_train, tmp_dir, arm
                )
                tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)

            edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
            pairs = gates.match(dev_ent, w_rows, dev_doc_ids, classes[dev_prev_tok], edges)

            # Build selector candidates: (name, mode_type, c_sel, payload)
            sel_candidates = []
            if use_planb:
                s1_dir = dev_spred[:, 0].astype(np.float64)
                s2_dir = dev_spred[:, 1:4].astype(np.float64).copy()
                s2_dir[:, 0] = 0.0
                sel_candidates.append(("planb_direct", "2stage", c_planb, (s1_dir, s2_dir)))

                cal_key = f"{arm}__planb_cal"
                if args.mode == "full":
                    c_tr_pb = mpbc.cost_planbc(tr_rows[:, 0], tr_rows[:, 1], tr_rows[:, 2], use_asym_ffn=False, stopper_mode="planb_2s")
                    cal_params = fit_planb_calibration(tr_spred, tr_l4, c_tr_pb, tlog["final_lam"], tlog["r3_ref_flops_train"])
                    new_sels[cal_key] = cal_params
                else:
                    cal_params = saved_sels[cal_key]
                sel_candidates.append(("planb_cal", "2stage", c_planb, apply_planb_calibration(dev_spred, cal_params)))

            if use_coop_1stage:
                sel_candidates.append(("coop_direct", "1stage", c_coop1, dev_spred.astype(np.float64)))
                cal_key = f"{arm}__coop_cal"
                if args.mode == "full":
                    cal_params = e78.fit_affine_calibration(tr_spred, tr_gains)
                    new_sels[cal_key] = cal_params
                else:
                    cal_params = saved_sels[cal_key]
                sel_candidates.append(("coop_cal", "1stage", c_coop1, e78.apply_affine_calibration(dev_spred, cal_params)))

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
            sel_candidates.append(("H0_nop1_hier", "1stage", c_h0, g_hat_h0))

            selectors_out = {}
            for sname, stype, c_sel, payload in sel_candidates:
                budgets_res = {}
                for b_label, budget_val in budget_list:
                    if stype == "2stage":
                        s1_d, s2_d = payload
                        depths, cal_info = calibrate_5fold_planb(s1_d, s2_d, c_sel, budget_val, dev_doc_ids)
                    else:
                        depths, cal_info = e78.calibrate_5fold_budget(payload, c_sel, budget_val, dev_doc_ids)

                    bres, art_M, _ = eval_selector_budget(
                        arm, sname, b_label, depths, cal_info, dev_l4, c_fixed, c_sel, budget_val,
                        vocab_bin, w_bin, pe_bin, dev_offsets, nb_dev, boot_idx, boot_bytes,
                        art_refs, tmp_dir,
                        pairs=(pairs if b_label in ("2.0", "eq_r3_f2") else None),
                    )
                    budgets_res[b_label] = bres
                    art_store[f"{arm}__{sname}__{b_label}"] = art_M
                    if b_label == "eq_r3_f2":
                        vo = bres["vs_own_fmix"]
                        vc = bres["vs_r6b_coop_M"]
                        print(
                            f"  [{arm:12s}|{sname:12s}|eq_r3_f2] M={bres['M_bpb']:.6f} "
                            f"vsFmix={vo['rel_gain_pct']:+.4f}% [{vo['rel_gain_ci95_pct'][0]:+.4f},{vo['rel_gain_ci95_pct'][1]:+.4f}] "
                            f"vsCoop={vc['rel_gain_pct']:+.4f}% d={[round(x,2) for x in bres['depth_ratios']]} "
                            f"ratio={cal_info['flops_ratio']:.4f}",
                            flush=True,
                        )
                selectors_out[sname] = {"budgets": budgets_res}

            primary_sel = "planb_cal" if use_planb else ("coop_cal" if use_coop_1stage else "H0_nop1_hier")
            arms_out[arm] = {
                "arm": arm,
                "label": spec["label"],
                "use_planb": use_planb,
                "use_coop_1stage": use_coop_1stage,
                "use_asym_ffn": use_asym_ffn,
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

        # Verdict
        best_t6 = -1e9
        best_t6_arm = best_t6_sel = None
        best_M = 1e9
        best_M_arm = best_M_sel = None
        for arm in ALL_ARMS:
            for sname, sdata in arms_out[arm]["selectors"].items():
                eq = sdata["budgets"]["eq_r3_f2"]
                g_t6 = eq["vs_own_fmix"]["rel_gain_pct"]
                if g_t6 > best_t6:
                    best_t6 = g_t6
                    best_t6_arm, best_t6_sel = arm, sname
                if eq["M_bpb"] < best_M:
                    best_M = eq["M_bpb"]
                    best_M_arm, best_M_sel = arm, sname

        best_t6_eq = arms_out[best_t6_arm]["selectors"][best_t6_sel]["budgets"]["eq_r3_f2"]
        best_M_eq = arms_out[best_M_arm]["selectors"][best_M_sel]["budgets"]["eq_r3_f2"]
        passed_1pct_t6 = bool(best_t6 >= 1.0 and best_t6_eq["vs_own_fmix"]["rel_gain_ci95_pct"][0] > 0.0)

        if passed_1pct_t6:
            v_code = f"BREAKTHROUGH_1PCT_{best_t6_arm.upper()}"
            v_sum = f"{best_t6_arm}/{best_t6_sel} が対自本体 Fmix {best_t6:+.4f}% で +1.0% 閾値を突破！3 seed 確証へ進行。"
        else:
            v_code = f"UNDER_1PCT_BEST_{best_t6_arm.upper()}"
            v_sum = (
                f"最良対自本体 Fmix は {best_t6_arm}/{best_t6_sel} の {best_t6:+.4f}%（+1.0% 未達）、"
                f"最良絶対 M は {best_M_arm}/{best_M_sel} の {best_M:.6f} bpb（対 R6b-Coop {best_M_eq['vs_r6b_coop_M']['rel_gain_pct']:+.4f}%）。"
            )

        summary = {
            "date": "2026-12-16",
            "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=1)",
            "colab_ccu": 0.0,
            "sealed_test_touched": False,
            "seed": SEED,
            "n_dev_positions": n_dev,
            "n_dev_bytes": nb_dev,
            "n_dev_articles": n_docs,
            "step0_report": step0_report,
            "ref_r3": {"fixed_bpb": r3_fixed_bpb, "fixed2_bpb": r3_fixed_bpb[1], "fixed2_flops_total": r3_fixed2_flops_total},
            "ref_r5_hierparent": {"eq_r3_f2_fmix_bpb": float(ft_r5[0] / nb_dev)},
            "ref_078": {
                "r6b_base": {"fmix_bpb": float(ft_b78[0] / nb_dev)},
                "r6b_coop": {
                    "fixed_bpb": [float(c78_l4[:, k].sum() / nb_dev) for k in range(4)],
                    "fmix_bpb": c78_fmix_bpb,
                    "dual_lower_sel_bpb": dl_c78["dual_lower_bpb"],
                    "M_bpb": c78_M_bpb,
                    "vs_own_fmix_pct": float(100.0 * (c78_fmix_bpb - c78_M_bpb) / c78_fmix_bpb),
                    "depth_ratios": (c78_counts / float(n_dev)).tolist(),
                },
            },
            "arms": arms_out,
            "verdict": {
                "code": v_code,
                "summary": v_sum,
                "best_t6_arm": best_t6_arm,
                "best_t6_sel": best_t6_sel,
                "best_vs_t6_pct": float(best_t6),
                "passed_1pct_t6": passed_1pct_t6,
                "best_M_arm": best_M_arm,
                "best_M_sel": best_M_sel,
                "best_M_bpb": float(best_M),
                "best_M_vs_coop_pct": float(best_M_eq["vs_r6b_coop_M"]["rel_gain_pct"]),
            },
            "eval_elapsed_s": time.time() - t_start,
        }

        sum_path = WORKDIR / "summary.json"
        if args.mode == "full":
            sum_path.write_text(json.dumps(summary, indent=2) + "\n")
            write_result_md(summary, WORKDIR / "RESULT.md")
            print(f"\n[DONE-FULL] Saved {sum_path} & RESULT.md ({summary['eval_elapsed_s']:.1f}s)", flush=True)
        else:
            saved = json.loads(sum_path.read_text())
            max_diff = 0.0
            for arm in ALL_ARMS:
                for k in range(4):
                    max_diff = max(max_diff, abs(summary["arms"][arm]["fixed_loops"][k]["bpb"] - saved["arms"][arm]["fixed_loops"][k]["bpb"]))
                for sname in summary["arms"][arm]["selectors"]:
                    for bl in ("1.5", "2.0", "2.5", "eq_r3_f2"):
                        a_b = summary["arms"][arm]["selectors"][sname]["budgets"][bl]
                        s_b = saved["arms"][arm]["selectors"][sname]["budgets"][bl]
                        max_diff = max(max_diff, abs(a_b["M_bpb"] - s_b["M_bpb"]), abs(a_b["fixed_mix_bpb"] - s_b["fixed_mix_bpb"]))
            print(f"\n[REPLAY-VERIFY] max_abs_bpb_diff = {max_diff:.3e} (threshold < 1e-9)", flush=True)
            if max_diff >= 1e-9:
                raise RuntimeError(f"Replay mismatch: {max_diff:.3e}")
            print("[REPLAY-VERIFY] EXACT MATCH PASS!", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
