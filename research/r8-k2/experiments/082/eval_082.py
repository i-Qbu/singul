#!/usr/bin/env python3
"""082 (R8 Unified): Full dev 320-article (262,299 positions) closed-loop evaluation & --replay verification.
Tesla P40 (0.00 CCU, sealed_test untouched).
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
DIR_080 = Path(__file__).resolve().parent.parent / "080"
WORKDIR = Path(__file__).resolve().parent

BIN_R8 = WORKDIR / "train_r8_082"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_078_BASE_PT = DIR_078 / "model_r6b_base_s8192_seed67.pt"
MODEL_080_PLANC_PT = DIR_080 / "model_planc_asym_s8192_seed67.pt"

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_080, WORKDIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import model_r5  # noqa: E402
import model_r6b as m6b  # noqa: E402
import model_planbc as mpbc  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import eval_planbc_080 as e80  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import model_r8_082 as m8  # noqa: E402

D_MODEL = 256
SEED = 67
SEED_SEL = 82
BOOT_N = 2000
BOOT_SEED = 20261216
TOL_NC = 1e-5
SEL_EPOCHS = 8
EVAL_ARMS = ("r8_base", "r8_full")
H0_SPEC = {"in_dim": 260, "hidden": 64, "sc_cols": [3, 4, 5, 6]}


def run_gpu(cmd: list[str], gpu_id: str = "0"):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    subprocess.run(cmd, env=env, check=True)


def export_r8_weights(pt_path: Path, out_dir: Path, tag: str) -> tuple[Path, Path]:
    net = m8.R8UnifiedNet(seed=SEED).float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    w_bin = out_dir / f"{tag}_w.bin"
    pe_bin = out_dir / f"{tag}_pe.bin"
    net.flatten_params().tofile(w_bin)
    net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_r8_extract(arm: str, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str, gpu_id: str = "0"):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(f"{pfx}_l4.f64")
    p_h1 = Path(f"{pfx}_h1.f32")
    p_sc = Path(f"{pfx}_sc.f32")
    p_ent = Path(f"{pfx}_ent.f64")
    p_rows = Path(f"{pfx}_rows.i32")
    p_cls = Path(f"{pfx}_cls.u8")
    p_scoo = Path(f"{pfx}_scoop.f32")
    run_gpu([
        str(BIN_R8), "--extract", arm, str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_cls), str(p_scoo),
    ], gpu_id=gpu_id)
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(p_h1, dtype=np.float32).reshape(n_tok, D_MODEL)
    sc = np.fromfile(p_sc, dtype=np.float32).reshape(n_tok, 7)
    ent = np.fromfile(p_ent, dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    cls = np.fromfile(p_cls, dtype=np.uint8).reshape(n_tok)
    s_pred = np.fromfile(p_scoo, dtype=np.float32).reshape(n_tok, 4)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows, p_cls, p_scoo):
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows, cls, s_pred


def run_r8_eval_mj(arm: str, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str, gpu_id: str = "0"):
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    (depths_0idx.astype(np.uint8) + 1).tofile(p_dep)
    run_gpu([
        str(BIN_R8), "--eval-mj", arm, str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(p_dep), str(p_m), str(p_j),
    ], gpu_id=gpu_id)
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def compute_boundary_stats_from_cls(cls: np.ndarray, dev_offsets: np.ndarray, rows: np.ndarray) -> dict:
    n_tok = len(cls)
    fine_rate = float((cls >= 1).mean())
    coarse_rate = float((cls == 2).mean())
    fine_only_rate = float((cls == 1).mean())
    fine_spans, coarse_spans = [], []
    consec = 0
    for d in range(len(dev_offsets) - 1):
        s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
        for c0 in range(s0, s1, 512):
            c1 = min(s1, c0 + 512)
            fl = cl = 0
            for t in range(c0, c1):
                if t > c0 and cls[t] >= 1 and cls[t - 1] >= 1:
                    consec += 1
                fl += 1
                cl += 1
                if cls[t] == 2:
                    fine_spans.append(fl)
                    coarse_spans.append(cl)
                    fl = cl = 0
                elif cls[t] == 1:
                    fine_spans.append(fl)
                    fl = 0
            if fl > 0:
                fine_spans.append(fl)
            if cl > 0:
                coarse_spans.append(cl)
    w_r, p_r, s_r = rows[:, 0], rows[:, 1], rows[:, 2]
    row_red = float(1.0 - (p_r.sum() + s_r.sum()) / (2.0 * w_r.sum()))
    return {
        "fine_rate": fine_rate,
        "coarse_rate": coarse_rate,
        "fine_only_rate": fine_only_rate,
        "consec_close_rate": float(consec / n_tok),
        "max_span_fine": int(max(fine_spans)) if fine_spans else 0,
        "p95_span_fine": float(np.percentile(fine_spans, 95)) if fine_spans else 0.0,
        "max_span_coarse": int(max(coarse_spans)) if coarse_spans else 0,
        "p95_span_coarse": float(np.percentile(coarse_spans, 95)) if coarse_spans else 0.0,
        "avg_word_rows": float(w_r.mean()),
        "avg_para_rows": float(p_r.mean()),
        "avg_sent_rows": float(s_r.mean()),
        "avg_P_plus_S": float((p_r + s_r).mean()),
        "loop1_row_reduction": row_red,
    }


def run_negative_controls_arm(
    arm: str, w_bin: Path, pe_bin: Path,
    dev_l4: np.ndarray, dev_offsets: np.ndarray, tmp_dir: Path, gpu_id: str = "0",
) -> dict:
    n_dev = len(dev_l4)
    F2 = dev_l4[:, 1]
    rng = np.random.default_rng(8210 + EVAL_ARMS.index(arm))
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = dev_l4[np.arange(n_dev), rand_d0]
    M_rand, J_rand = run_r8_eval_mj(arm, w_bin, pe_bin, rand_d0, tmp_dir, f"nc_{arm}_r", gpu_id=gpu_id)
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
    M_a, _ = run_r8_eval_mj(arm, w_bin, pe_bin, d_a, tmp_dir, f"nc_{arm}_a", gpu_id=gpu_id)
    M_b, _ = run_r8_eval_mj(arm, w_bin, pe_bin, d_b, tmp_dir, f"nc_{arm}_b", gpu_id=gpu_id)
    max_wt = max(abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum())) for _, fp, s1 in flips)
    passed = bool(max_jf < TOL_NC and max_mi < TOL_NC and max_wt < TOL_NC)
    print(f"  [NC-{arm:8s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} PASS={passed}", flush=True)
    return {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt": max_wt,
        "articles_tested": len(flips),
        "pass": passed,
    }


def eval_strata_masked(
    m_pos: np.ndarray, ref_pos: np.ndarray, mask: np.ndarray,
    dev_byte_lens: np.ndarray, dev_offsets: np.ndarray, boot_idx: np.ndarray,
) -> dict:
    n_docs = len(dev_offsets) - 1
    art_m = np.zeros(n_docs, dtype=np.float64)
    art_r = np.zeros(n_docs, dtype=np.float64)
    art_b = np.zeros(n_docs, dtype=np.float64)
    for d in range(n_docs):
        s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
        mk = mask[s0:s1]
        if mk.any():
            art_m[d] = float(m_pos[s0:s1][mk].sum())
            art_r[d] = float(ref_pos[s0:s1][mk].sum())
            art_b[d] = float(dev_byte_lens[s0:s1][mk].sum())
    tot_b = float(art_b.sum())
    bpb_m = float(art_m.sum() / tot_b)
    bpb_r = float(art_r.sum() / tot_b)
    gain = 100.0 * (bpb_r - bpb_m) / bpb_r
    bm = art_m[boot_idx].sum(axis=1)
    br = art_r[boot_idx].sum(axis=1)
    bb = art_b[boot_idx].sum(axis=1)
    valid = bb > 0
    bg = 100.0 * ((br[valid] / bb[valid]) - (bm[valid] / bb[valid])) / (br[valid] / bb[valid])
    lo, hi = np.percentile(bg, [2.5, 97.5])
    return {
        "n_positions": int(mask.sum()),
        "bpb": bpb_m,
        "ref_bpb": bpb_r,
        "rel_gain_pct": float(gain),
        "rel_gain_ci95_pct": [float(lo), float(hi)],
    }


def eval_selector_budget(
    arm: str, sel_name: str, b_name: str, depths: np.ndarray, cal_info: dict,
    dev_l4: np.ndarray, c_fixed: np.ndarray, c_sel: np.ndarray, target_budget: float,
    w_bin: Path, pe_bin: Path, dev_offsets: np.ndarray, nb_dev: int,
    boot_idx: np.ndarray, boot_bytes: np.ndarray,
    art_refs: dict[str, np.ndarray],
    tmp_dir: Path, pairs: np.ndarray | None = None, gpu_id: str = "0",
):
    n_dev = len(depths)
    rows = np.arange(n_dev)
    F2_pos = dev_l4[:, 1]
    I_pos = dev_l4[rows, depths]
    M_pos, J_pos = run_r8_eval_mj(arm, w_bin, pe_bin, depths, tmp_dir, f"{arm}_{sel_name}_{b_name}", gpu_id=gpu_id)

    ft = gates.mix(dev_l4, c_fixed, target_budget)
    fmix_bpb = float(ft[0] / nb_dev)
    fmix_pos = (1.0 - ft[3]) * dev_l4[:, ft[1] - 1] + ft[3] * dev_l4[:, ft[2] - 1]
    art_fmix = p73.article_sums(fmix_pos, dev_offsets)
    art_M = p73.article_sums(M_pos, dev_offsets)

    vs_own_fmix = e78.rel_gain_ci(art_M, art_fmix, nb_dev, boot_idx, boot_bytes)
    vs_r3_f2 = e78.rel_gain_ci(art_M, art_refs["r3_f2"], nb_dev, boot_idx, boot_bytes)
    vs_078_base_fmix = e78.rel_gain_ci(art_M, art_refs["r6b_base_fmix"], nb_dev, boot_idx, boot_bytes)
    vs_080_planc_M = e78.rel_gain_ci(art_M, art_refs["planc_080_M"], nb_dev, boot_idx, boot_bytes)

    sel_overhead_flops = float((c_sel[rows, depths] - c_fixed[rows, depths]).sum())
    sel_overhead_pct = float(100.0 * sel_overhead_flops / cal_info["actual_flops"])

    swap_m_bits = None
    if pairs is not None:
        sw_d = depths.copy()
        pi, pj = pairs[:, 0], pairs[:, 1]
        sw_d[pi] = depths[pj]
        sw_d[pj] = depths[pi]
        M_sw, _ = run_r8_eval_mj(arm, w_bin, pe_bin, sw_d, tmp_dir, f"{arm}_{sel_name}_{b_name}_sw", gpu_id=gpu_id)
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
        "max_abs_M_minus_I": float(np.abs(M_pos - I_pos).max()),
        "max_abs_J_minus_F": float(np.abs(J_pos - F2_pos).max()),
        "mean_k": float((depths + 1).mean()),
        "depth_ratios": [float(c / n_dev) for c in counts],
        "selector_overhead_pct": sel_overhead_pct,
        "calibration_5fold": cal_info,
        "swap_M_bits": swap_m_bits,
        "vs_own_fmix": vs_own_fmix,
        "vs_r3_fixed2": vs_r3_f2,
        "vs_078_r6b_base_fmix": vs_078_base_fmix,
        "vs_080_planc_M": vs_080_planc_M,
    }
    return res, art_M, art_fmix, M_pos


def write_result_md(summary: dict, out_path: Path):
    s0 = summary["step0_report"]
    arms = summary["arms"]
    v = summary["verdict"]
    ref80 = summary["ref_080_planc"]
    ref78 = summary["ref_078_r6b_base"]
    wlog = summary["warmup_train_log"]

    lines = []
    lines.append("# 082 `R8` 完全統合・最終本命モデル（`R7-HNet` 全言語境界 × 書込み分離＆親子重み再帰 × 非対称 FFN `512/2048` × 税金ゼロ予算付き協調学習）")
    lines.append("")
    lines.append(f"- **実測日**: {summary['date']} | **GPU**: 2x Tesla P40 (GPU 0 & GPU 1 並列活用) | **Colab CCU**: `0.00 CCU` | **`sealed_test` 接触**: なし（`false`）")
    lines.append(f"- **モデル構造**: `d=256`, 下位 1 層（FFN `1,024ch`）＋共有 2 層（FFN `512ch`［第 1 周］/ `2,048ch`［第 2〜4 周］）, `K=4`, `4,511,688` パラメータ, 文字ルール・句点教師ゼロ")
    lines.append(f"- **最終判定**: **`{v['code']}`** — {v['summary']}")
    lines.append("")

    lines.append("## 1. STEP 0 必須ゲート・構造検査・記憶分離負対照【測 2026-12-16】")
    lines.append("")
    c = s0["causality"]
    af = s0["asym_ffn_512_2048"]
    pb = s0["parity_r8_base_T64"]
    pf64 = s0["parity_r8_full_T64"]
    pf512 = s0["parity_r8_full_T512"]
    nc0 = s0["memsep_pretrain_dev"]
    lines.append(f"- **因果性（未来 ID 改変）**: `d_pfine={c['d_pfine']:.3e}`, `d_pcoarse={c['d_pcoarse']:.3e}`, `d_logits={c['d_logits']:.3e}`, `d_s={c['d_s']:.3e}`, 均一重み誤差 `unif={c['uniform_err']:.3e}` → **PASS**")
    lines.append(f"- **非対称 FFN `512/2048` 構造検査**（共有 2 層上位 `1,536ch` 重み改変）: `loop1_diff={af['loop1_diff']:.3e}`, `s_diff={af['s_diff']:.3e}`, `loop234_diff={af['loop234_diff']:.4f}` → **PASS**")
    lines.append(f"- **CPU autograd vs P40 CUDA 整合**:")
    lines.append(f"  - `R8-Base (B=2, T=64, 3更新)`: `pf={pb['p_fine']:.2e}`, `pc={pb['p_coarse']:.2e}`, `log={pb['logits']:.2e}`, `ce={pb['ce']:.2e}`, `rl={pb['ratio_loss']:.2e}`, `grad(base={pb['grad_base']:.2e}, bh={pb['grad_bhead']:.2e}, st={pb['grad_stop']:.2e})`, `adamw3={pb['adamw3']:.2e}` → **PASS**")
    lines.append(f"  - `R8-Full (B=2, T=64, 3更新)`: `pf={pf64['p_fine']:.2e}`, `pc={pf64['p_coarse']:.2e}`, `log={pf64['logits']:.2e}`, `s={pf64['s_pred']:.2e}`, `ce={pf64['ce']:.2e}`, `rl={pf64['ratio_loss']:.2e}`, `grad(base={pf64['grad_base']:.2e}, bh={pf64['grad_bhead']:.2e}, st={pf64['grad_stop']:.2e})`, `adamw3={pf64['adamw3']:.2e}` → **PASS**")
    lines.append(f"  - `R8-Full (B=1, T=512, 1更新)`: `pf={pf512['p_fine']:.2e}`, `pc={pf512['p_coarse']:.2e}`, `log={pf512['logits']:.2e}`, `s={pf512['s_pred']:.2e}`, `ce={pf512['ce']:.2e}`, `rl={pf512['ratio_loss']:.2e}`, `grad_all={pf512['grad_all']:.2e}`, `adamw1={pf512['adamw3']:.2e}` → **PASS**")
    lines.append(f"- **記憶分離負対照（全 dev 320 記事・262,299 位置・任意深さ列＆1 位置反転）**:")
    lines.append(f"  - 学習前: `|J-F|={nc0['max_abs_J_minus_F']:.3e}`, `|M-I|={nc0['max_abs_M_minus_I']:.3e}`, `|w_t|={nc0['max_abs_w_t']:.3e}` → **PASS**")
    for arm in EVAL_ARMS:
        nc = arms[arm]["negative_controls"]
        lines.append(f"  - 学習後 `{arms[arm]['label']}`: `|J-F|={nc['max_abs_J_minus_F']:.3e}`, `|M-I|={nc['max_abs_M_minus_I']:.3e}`, `|w_t|={nc['max_abs_wt']:.3e}` → **PASS**")
    lines.append("")

    lines.append("## 2. 学習時間（2 枚並列）＆ `R7-HNet` 実現境界統計【測 2026-12-16】")
    lines.append("")
    lines.append("| 段階 / Arm | GPU | 更新数 | 学習時間 (s) | tok/s | 細率 | 粗率 | 細のみ率 | 平均 `P+S` | 1周目行数削減率 | p95細/粗長 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(f"| `R8-Warmup` (共通前半) | GPU 0 | 4,096 | {wlog['elapsed_s']:.1f} | {wlog['tok_per_s']:,.0f} | — | — | — | — | — | — |")
    for arm, gname in [("r8_base", "GPU 1 (並列)"), ("r8_full", "GPU 0 (並列)")]:
        a = arms[arm]
        tl = a["train_log"]
        bs = a["boundary_stats_dev"]
        lines.append(
            f"| `{a['label']}` (後半分岐) | {gname} | +4,096 (計8,192) | {tl['elapsed_s']:.1f} | {tl['tok_per_s']:,.0f} | "
            f"{bs['fine_rate']*100:.2f}% | {bs['coarse_rate']*100:.2f}% | {bs['fine_only_rate']*100:.2f}% | "
            f"{bs['avg_P_plus_S']:.2f} | **{bs['loop1_row_reduction']*100:.2f}%** | {bs['p95_span_fine']:.0f} / {bs['p95_span_coarse']:.0f} |"
        )
    lines.append("")

    lines.append("## 3. 主点 `eq_r3_f2`（元 `R3` 固定 2 周 FLOPs ±1%）総合比較表（全 dev 320 記事）【測 2026-12-16】")
    lines.append("")
    lines.append("| モデル / 停止器 | 固定1周 | 固定2周 | 固定3周 | 固定4周 | `Fmix` | 診断下界 (選択費込) | 実走 `M` (bpb) | 対自本体`Fmix` [95% CI] | 対`R8-Base`実走 [95% CI] | 対`080 PlanC` [95% CI] | 深さ比 (1/2/3/4) | FLOPs比 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|")
    lines.append(
        f"| `078 R6b-Base / Fmix` (参照) | {ref78['fixed_loops'][0]:.6f} | {ref78['fixed_loops'][1]:.6f} | {ref78['fixed_loops'][2]:.6f} | {ref78['fixed_loops'][3]:.6f} | "
        f"{ref78['fmix_bpb']:.6f} | — | `{ref78['fmix_bpb']:.6f}` | — | — | — | — | 1.0000 |"
    )
    lines.append(
        f"| `080 PlanC-AsymFFN / coop_direct` (参照) | {ref80['fixed_loops'][0]:.6f} | {ref80['fixed_loops'][1]:.6f} | {ref80['fixed_loops'][2]:.6f} | {ref80['fixed_loops'][3]:.6f} | "
        f"{ref80['fmix_bpb']:.6f} | {ref80['dual_lower_sel_bpb']:.6f} | **{ref80['M_bpb']:.6f}** | {ref80['vs_own_fmix_pct']:+.4f}% | — | +0.0000% (基準) | "
        f"{ref80['depth_ratios'][0]:.2f}/{ref80['depth_ratios'][1]:.2f}/{ref80['depth_ratios'][2]:.2f}/{ref80['depth_ratios'][3]:.2f} | {ref80['flops_ratio']:.4f} |"
    )
    for arm in EVAL_ARMS:
        a = arms[arm]
        fl = [x["bpb"] for x in a["fixed_loops"]]
        eq_o = a["oracle"]["eq_r3_f2"]
        for sname, sdata in a["selectors"].items():
            eq = sdata["budgets"]["eq_r3_f2"]
            vo = eq["vs_own_fmix"]
            vb = eq["vs_r8_base_M"]
            vp = eq["vs_080_planc_M"]
            dr = eq["depth_ratios"]
            lines.append(
                f"| `{a['label']} / {sname}` | {fl[0]:.6f} | {fl[1]:.6f} | {fl[2]:.6f} | {fl[3]:.6f} | "
                f"{eq_o['fixed_mix_bpb']:.6f} | {eq_o['dual_lower_sel_bpb']:.6f} | **{eq['M_bpb']:.6f}** | "
                f"**{vo['rel_gain_pct']:+.4f}%** [{vo['rel_gain_ci95_pct'][0]:+.4f}, {vo['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{vb['rel_gain_pct']:+.4f}% [{vb['rel_gain_ci95_pct'][0]:+.4f}, {vb['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{vp['rel_gain_pct']:+.4f}% [{vp['rel_gain_ci95_pct'][0]:+.4f}, {vp['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{dr[0]:.2f}/{dr[1]:.2f}/{dr[2]:.2f}/{dr[3]:.2f} | {eq['calibration_5fold']['flops_ratio']:.4f} |"
            )
    lines.append("")

    lines.append("### 3.1 対 `R8-Base Fmix` / `078 R6b-Base` / 元 `R3` 比較・選択器費・`swapM`")
    lines.append("")
    lines.append("| Arm / 停止器 | 対`R8-Base Fmix` [95% CI] | 対`078 R6b-Base` [95% CI] | 対元`R3 F2` [95% CI] | 下界余地 | 選択器費 | `swapM` (bits) |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    for arm in EVAL_ARMS:
        a = arms[arm]
        eq_o = a["oracle"]["eq_r3_f2"]
        for sname, sdata in a["selectors"].items():
            eq = sdata["budgets"]["eq_r3_f2"]
            vbf = eq["vs_r8_base_fmix"]
            v78 = eq["vs_078_r6b_base_fmix"]
            vr3 = eq["vs_r3_fixed2"]
            lines.append(
                f"| `{a['label']} / {sname}` | "
                f"{vbf['rel_gain_pct']:+.4f}% [{vbf['rel_gain_ci95_pct'][0]:+.4f}, {vbf['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{v78['rel_gain_pct']:+.4f}% [{v78['rel_gain_ci95_pct'][0]:+.4f}, {v78['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{vr3['rel_gain_pct']:+.4f}% [{vr3['rel_gain_ci95_pct'][0]:+.4f}, {vr3['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"+{eq_o['dual_room_sel_pct']:.4f}% | {eq['selector_overhead_pct']:.3f}% | {eq['swap_M_bits']:+.1f} |"
            )
    lines.append("")

    lines.append("## 4. 副次予算点（`0.8x / 1.0x / 1.2x` of `eq_r3_f2`）での閉ループ実走 `M`【測 2026-12-16】")
    lines.append("")
    lines.append("| Arm / 停止器 | `0.8x` (`M` / 対`Fmix` / 深さ比1/2/3/4) | `1.0x eq_r3_f2` (`M` / 対`Fmix` / 深さ比1/2/3/4) | `1.2x` (`M` / 対`Fmix` / 深さ比1/2/3/4) |")
    lines.append("|---|---|---|---|")
    for arm in EVAL_ARMS:
        a = arms[arm]
        for sname, sdata in a["selectors"].items():
            bd = sdata["budgets"]
            cols = []
            for bk in ("0.8x", "eq_r3_f2", "1.2x"):
                b = bd[bk]
                dr = b["depth_ratios"]
                cols.append(f"{b['M_bpb']:.6f} ({b['vs_own_fmix']['rel_gain_pct']:+.4f}% / {dr[0]:.2f}/{dr[1]:.2f}/{dr[2]:.2f}/{dr[3]:.2f})")
            lines.append(f"| `{a['label']} / {sname}` | {cols[0]} | {cols[1]} | {cols[2]} |")
    lines.append("")

    lines.append("## 5. 076 事後層（通常区間 vs 長い未完文 vs 完全無句点）での主点 `eq_r3_f2` 成績【測 2026-12-16】")
    lines.append("")
    lines.append("| 層 | 位置数 | `R8-Full` (`best`) | `R8-Base` (`H0`) | `080 PlanC` | `R8-Full` 対 `080 PlanC` [95% CI] | `R8-Full` 対 `R8-Base` [95% CI] |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for st_name, st_label in [("all", "全体"), ("normal", "通常区間 (`n_sent_open < 64`)"), ("long_open", "長い未完文 (`n_sent_open >= 64`)"), ("no_punct", "完全無句点 (`sent==1 & w>=32`)")]:
        st = summary["strata_076_eq_r3_f2"][st_name]
        vp = st["r8_full_vs_080_planc"]
        vb = st["r8_full_vs_r8_base"]
        lines.append(
            f"| {st_label} | {vp['n_positions']:,} | **{vp['bpb']:.6f}** | {vb['ref_bpb']:.6f} | {vp['ref_bpb']:.6f} | "
            f"{vp['rel_gain_pct']:+.4f}% [{vp['rel_gain_ci95_pct'][0]:+.4f}, {vp['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"{vb['rel_gain_pct']:+.4f}% [{vb['rel_gain_ci95_pct'][0]:+.4f}, {vb['rel_gain_ci95_pct'][1]:+.4f}] |"
        )
    lines.append("")

    lines.append("## 6. 最終判定・独立再現（`--replay`）")
    lines.append("")
    lines.append(f"- **主点 `eq_r3_f2` 対自本体 `Fmix` 最良**: `{v['best_fmix_arm']} / {v['best_fmix_sel']}` = **`{v['best_vs_fmix_pct']:+.4f}%`**（`+1.0%` 突破: **{'YES' if v['passed_1pct_fmix'] else 'NO'}**）")
    lines.append(f"- **主点 `eq_r3_f2` 最良絶対 `M`**: `{v['best_M_arm']} / {v['best_M_sel']}` = **`{v['best_M_bpb']:.6f} bpb`**（対 `080 PlanC` `1.879624` = **`{v['best_M_vs_080_planc_pct']:+.4f}%`**, 新記録更新: **{'YES' if v['new_record_vs_080'] else 'NO'}**）")
    lines.append(f"- **判定コード**: **`{v['code']}`**")
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    args = ap.parse_args()

    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    torch.set_num_threads(8)
    t_start = time.time()

    step0_report = json.loads((WORKDIR / "step0_report_082.json").read_text())
    if not step0_report.get("all_pass", False):
        raise RuntimeError("STEP 0 report did not pass!")

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = m8.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    vb = model_r5.load_vocab_bytes()
    tmp_dir = Path(tempfile.mkdtemp(prefix="r8_eval_082_"))
    try:
        vocab_bin = model_r5.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        # 1) Reference R3 fixed-2 total FLOPs & article sums
        net_r3 = mpbc.R3().float().eval()
        net_r3.load_state_dict(torch.load(MODEL_R3_PT, weights_only=True, map_location="cpu"), strict=True)
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        r3_dev_pfx = p73.run_extract("r3", w_r3, pe_r3, "dev", tmp_dir)
        _, _, r3_losses, _, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)
        c_r3_fixed = p73.cost_exact("r3", r3_lens, 0, 0, 0)
        r3_fixed2_flops_total = float(c_r3_fixed[:, 1].sum())
        art_R3_F2 = p73.article_sums(r3_losses[:, 1], dev_offsets)

        # 2) Reference 078 R6b-Base Fmix (exact)
        w_b78, pe_b78 = e78.export_r6b_weights(MODEL_078_BASE_PT, tmp_dir, "r6b_base")
        b78_l4, _, _, _, b78_rows, _ = e78.run_r6b_extract("r6b_base", vocab_bin, w_b78, pe_b78, "dev", n_dev, tmp_dir, "r6b_base")
        c_b78 = m6b.cost_r6b(b78_rows[:, 0], b78_rows[:, 1], b78_rows[:, 2], use_requery=False)
        ft_b78 = gates.mix(b78_l4, c_b78, r3_fixed2_flops_total)
        art_078_base_fmix = p73.article_sums((1.0 - ft_b78[3]) * b78_l4[:, ft_b78[1] - 1] + ft_b78[3] * b78_l4[:, ft_b78[2] - 1], dev_offsets)
        ref_078_r6b_base = {
            "fixed_loops": [float(b78_l4[:, k].sum() / nb_dev) for k in range(4)],
            "fmix_bpb": float(ft_b78[0] / nb_dev),
        }

        # 3) Reference 080 PlanC-AsymFFN / coop_direct M (exact paired article & per-pos arrays)
        # Also get objective 076 strata masks from b78_rows (R5 UTF-8 scanner)
        strata_masks = {
            "all": np.ones(n_dev, dtype=bool),
            "normal": b78_rows[:, 3] < 64,
            "long_open": b78_rows[:, 3] >= 64,
            "no_punct": (b78_rows[:, 2] == 1) & (b78_rows[:, 0] >= 32),
        }

        w_p80, pe_p80 = e80.export_planbc_weights(MODEL_080_PLANC_PT, tmp_dir, "planc_080")
        p80_l4, _, _, _, p80_rows, p80_scoop = e80.run_planbc_extract("planc_asym", vocab_bin, w_p80, pe_p80, "dev", n_dev, tmp_dir, "planc_080")
        c_p80_fix = mpbc.cost_planbc(p80_rows[:, 0], p80_rows[:, 1], p80_rows[:, 2], use_asym_ffn=True, stopper_mode="none")
        c_p80_sel = mpbc.cost_planbc(p80_rows[:, 0], p80_rows[:, 1], p80_rows[:, 2], use_asym_ffn=True, stopper_mode="coop1")
        d_p80, cal_p80 = e78.calibrate_5fold_budget(p80_scoop.astype(np.float64), c_p80_sel, r3_fixed2_flops_total, dev_doc_ids)
        M_p80_pos, _ = e80.run_planbc_eval_mj("planc_asym", vocab_bin, w_p80, pe_p80, d_p80, tmp_dir, "ref_p80")
        art_080_planc_M = p73.article_sums(M_p80_pos, dev_offsets)
        ft_p80 = gates.mix(p80_l4, c_p80_fix, r3_fixed2_flops_total)
        dl_p80 = e78.dual_lagrangian_lower_bound(p80_l4, c_p80_sel, r3_fixed2_flops_total, nb_dev)
        p80_M_bpb = float(M_p80_pos.sum() / nb_dev)
        p80_fmix_bpb = float(ft_p80[0] / nb_dev)
        p80_counts = np.bincount(d_p80, minlength=4)
        ref_080_planc = {
            "fixed_loops": [float(p80_l4[:, k].sum() / nb_dev) for k in range(4)],
            "fmix_bpb": p80_fmix_bpb,
            "dual_lower_sel_bpb": dl_p80["dual_lower_bpb"],
            "M_bpb": p80_M_bpb,
            "vs_own_fmix_pct": float(100.0 * (p80_fmix_bpb - p80_M_bpb) / p80_fmix_bpb),
            "depth_ratios": [float(c / n_dev) for c in p80_counts],
            "flops_ratio": float(cal_p80["flops_ratio"]),
        }
        print(f"[REF] 078 R6b-Base Fmix={ref_078_r6b_base['fmix_bpb']:.6f} | 080 PlanC-AsymFFN M={p80_M_bpb:.6f}", flush=True)

        art_refs = {
            "r3_f2": art_R3_F2,
            "r6b_base_fmix": art_078_base_fmix,
            "planc_080_M": art_080_planc_M,
        }

        budgets = {
            "0.8x": 0.8 * r3_fixed2_flops_total,
            "eq_r3_f2": 1.0 * r3_fixed2_flops_total,
            "1.2x": 1.2 * r3_fixed2_flops_total,
        }

        sel_path = WORKDIR / "selectors_082.pt"
        saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu") if args.mode == "replay" else {}
        new_sels = {}

        arms_out = {}
        art_m_store = {}
        art_fmix_store = {}
        pos_m_store = {}

        for a_idx, arm in enumerate(EVAL_ARMS):
            spec = m8.ARM_SPECS[arm]
            use_coop = spec["use_coop"]
            pt_path = WORKDIR / f"model_{arm}_s8192_seed{SEED}.pt"
            tlog = json.loads((WORKDIR / f"train_log_{arm}.json").read_text())

            print(f"\n==================== Evaluating {spec['label']} ({arm}) ====================", flush=True)
            w_bin, pe_bin = export_r8_weights(pt_path, tmp_dir, arm)
            dev_l4, dev_h1, dev_sc, dev_ent, dev_rows, dev_cls, dev_spred = run_r8_extract(
                arm, w_bin, pe_bin, "dev", n_dev, tmp_dir, arm, gpu_id=gpu_id
            )
            w_rows, p_rows, s_rows = dev_rows[:, 0], dev_rows[:, 1], dev_rows[:, 2]

            bstats = compute_boundary_stats_from_cls(dev_cls, dev_offsets, dev_rows)
            print(
                f"  [BStats-{arm}] fine={bstats['fine_rate']*100:.2f}% coarse={bstats['coarse_rate']*100:.2f}% "
                f"fine_only={bstats['fine_only_rate']*100:.2f}% avg(P+S)={bstats['avg_P_plus_S']:.2f} "
                f"row_red={bstats['loop1_row_reduction']*100:.2f}%",
                flush=True,
            )

            nc_res = run_negative_controls_arm(arm, w_bin, pe_bin, dev_l4, dev_offsets, tmp_dir, gpu_id=gpu_id)
            if not nc_res["pass"]:
                raise RuntimeError(f"Negative control FAILED on {arm}: {nc_res}")

            c_fixed = m8.cost_r8(w_rows, p_rows, s_rows, stopper_mode="none")
            c_coop1 = m8.cost_r8(w_rows, p_rows, s_rows, stopper_mode="coop1")
            c_h0 = m8.cost_r8(w_rows, p_rows, s_rows, stopper_mode="h0")

            fixed_loops = []
            for k in range(4):
                bpb = float(dev_l4[:, k].sum() / nb_dev)
                fixed_loops.append({
                    "k": k + 1,
                    "bpb": bpb,
                    "flops_ratio_vs_r3_f2": float(c_fixed[:, k].sum() / r3_fixed2_flops_total),
                })
            print("  Fixed loops (bpb / FLOPs vs R3-F2):",
                  " | ".join(f"k={x['k']}:{x['bpb']:.6f} ({x['flops_ratio_vs_r3_f2']:.3f}x)" for x in fixed_loops), flush=True)

            # Oracle & Fmix at each budget
            c_sel_primary = c_coop1 if use_coop else c_h0
            oracle_out = {}
            for bk, tb in budgets.items():
                ft = gates.mix(dev_l4, c_fixed, tb)
                fmix_bpb = float(ft[0] / nb_dev)
                dl_fix = e78.dual_lagrangian_lower_bound(dev_l4, c_fixed, tb, nb_dev)
                dl_sel = e78.dual_lagrangian_lower_bound(dev_l4, c_sel_primary, tb, nb_dev)
                oracle_out[bk] = {
                    "fixed_mix_bpb": fmix_bpb,
                    "fixed_mix_spec": list(ft),
                    "dual_lower_fixed_bpb": dl_fix["dual_lower_bpb"],
                    "dual_lower_sel_bpb": dl_sel["dual_lower_bpb"],
                    "dual_room_sel_pct": float(100.0 * (fmix_bpb - dl_sel["dual_lower_bpb"]) / fmix_bpb),
                }

            # Train_sel extraction (only needed in full mode)
            tr_l4 = tr_h1 = tr_sc = tr_spred = tr_gains = None
            if args.mode == "full":
                tr_l4, tr_h1, tr_sc, _, _, _, tr_spred = run_r8_extract(
                    arm, w_bin, pe_bin, "train_sel", n_train, tmp_dir, f"{arm}_tr", gpu_id=gpu_id
                )
                tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)

            # Swap pairs (deterministic per arm using dev_ent & dev_prev_tok)
            edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
            pairs = gates.match(dev_ent, w_rows, dev_doc_ids, classes[dev_prev_tok], edges)

            # Build selector score tables
            sel_tables = {}
            if use_coop:
                # 1) coop_direct
                sel_tables["coop_direct"] = (dev_spred.astype(np.float64), c_coop1)
                # 2) coop_cal (0-FLOPs affine calibration on train_sel)
                cal_key = f"{arm}__coop_cal"
                if args.mode == "replay":
                    cal_params = saved_sels[cal_key]
                else:
                    cal_params = e78.fit_affine_calibration(tr_spred, tr_gains)
                    new_sels[cal_key] = cal_params
                sel_tables["coop_cal"] = (e78.apply_affine_calibration(dev_spred, cal_params), c_coop1)

            # Post-hoc H0_nop1_hier (on both r8_base and r8_full)
            h0_key = f"{arm}__H0_nop1_hier"
            if args.mode == "replay":
                mlp = p73.SelectorMLP(H0_SPEC["in_dim"], H0_SPEC["hidden"])
                mlp.load_state_dict(saved_sels[h0_key])
                mlp.eval()
            else:
                x_tr_h0 = np.concatenate([tr_h1, tr_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
                mlp, _ = p73.train_selector(
                    h0_key, x_tr_h0, tr_gains,
                    hidden=H0_SPEC["hidden"], epochs=SEL_EPOCHS, seed=SEED_SEL + a_idx,
                )
                del x_tr_h0
                new_sels[h0_key] = mlp.state_dict()
            x_dev_h0 = np.concatenate([dev_h1, dev_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
            g_h0 = p73.infer_gains(mlp, x_dev_h0)
            del x_dev_h0
            sel_tables["H0_nop1_hier"] = (g_h0.astype(np.float64), c_h0)

            selectors_out = {}
            for sname, (g_dev, c_sel) in sel_tables.items():
                b_out = {}
                for bk, tb in budgets.items():
                    depths, cal_info = e78.calibrate_5fold_budget(g_dev, c_sel, tb, dev_doc_ids)
                    res_b, art_M, art_fmix, M_pos = eval_selector_budget(
                        arm, sname, bk, depths, cal_info,
                        dev_l4, c_fixed, c_sel, tb,
                        w_bin, pe_bin, dev_offsets, nb_dev,
                        boot_idx, boot_bytes, art_refs,
                        tmp_dir, pairs=(pairs if bk == "eq_r3_f2" else None), gpu_id=gpu_id,
                    )
                    b_out[bk] = res_b
                    if bk == "eq_r3_f2":
                        art_m_store[(arm, sname)] = art_M
                        art_fmix_store[arm] = art_fmix
                        pos_m_store[(arm, sname)] = M_pos
                        vo = res_b["vs_own_fmix"]
                        vp = res_b["vs_080_planc_M"]
                        print(
                            f"  [{arm}/{sname:12s} eq_r3_f2] M={res_b['M_bpb']:.6f} Fmix={res_b['fixed_mix_bpb']:.6f} "
                            f"vsFmix={vo['rel_gain_pct']:+.4f}% vs080={vp['rel_gain_pct']:+.4f}% "
                            f"d={[round(x,2) for x in res_b['depth_ratios']]} ratio={cal_info['flops_ratio']:.4f}",
                            flush=True,
                        )
                selectors_out[sname] = {"budgets": b_out}

            arms_out[arm] = {
                "arm": arm,
                "label": spec["label"],
                "use_coop": use_coop,
                "train_log": tlog,
                "boundary_stats_dev": bstats,
                "negative_controls": nc_res,
                "fixed_loops": fixed_loops,
                "oracle": oracle_out,
                "selectors": selectors_out,
            }

        # Cross-arm comparisons vs R8-Base (Fmix and H0_nop1_hier M) at eq_r3_f2
        art_r8_base_fmix = art_fmix_store["r8_base"]
        art_r8_base_M = art_m_store[("r8_base", "H0_nop1_hier")]
        for arm in EVAL_ARMS:
            for sname, sdata in arms_out[arm]["selectors"].items():
                art_M = art_m_store[(arm, sname)]
                sdata["budgets"]["eq_r3_f2"]["vs_r8_base_fmix"] = e78.rel_gain_ci(art_M, art_r8_base_fmix, nb_dev, boot_idx, boot_bytes)
                sdata["budgets"]["eq_r3_f2"]["vs_r8_base_M"] = e78.rel_gain_ci(art_M, art_r8_base_M, nb_dev, boot_idx, boot_bytes)

        # Find best selector on R8-Full and overall
        best_fmix = None
        best_M = None
        for arm in EVAL_ARMS:
            for sname, sdata in arms_out[arm]["selectors"].items():
                eq = sdata["budgets"]["eq_r3_f2"]
                gf = eq["vs_own_fmix"]["rel_gain_pct"]
                mb = eq["M_bpb"]
                if best_fmix is None or gf > best_fmix[0]:
                    best_fmix = (gf, arm, sname, eq)
                if best_M is None or mb < best_M[0]:
                    best_M = (mb, arm, sname, eq)

        # Pick primary R8-Full selector (best M between coop_direct and coop_cal)
        r8f_best_sel = min(
            ("coop_direct", "coop_cal"),
            key=lambda s: arms_out["r8_full"]["selectors"][s]["budgets"]["eq_r3_f2"]["M_bpb"],
        )

        # 076 Strata evaluation at eq_r3_f2
        strata_out = {}
        m_r8_full_best = pos_m_store[("r8_full", r8f_best_sel)]
        m_r8_base_h0 = pos_m_store[("r8_base", "H0_nop1_hier")]
        for st_name, mk in strata_masks.items():
            strata_out[st_name] = {
                "r8_full_vs_080_planc": eval_strata_masked(m_r8_full_best, M_p80_pos, mk, dev_byte_lens, dev_offsets, boot_idx),
                "r8_full_vs_r8_base": eval_strata_masked(m_r8_full_best, m_r8_base_h0, mk, dev_byte_lens, dev_offsets, boot_idx),
            }

        passed_1pct = bool(best_fmix[0] >= 1.0)
        new_rec = bool(best_M[0] < ref_080_planc["M_bpb"])
        vs_080_pct = float(100.0 * (ref_080_planc["M_bpb"] - best_M[0]) / ref_080_planc["M_bpb"])

        if passed_1pct and new_rec:
            vcode = "BREAKTHROUGH_1PCT_AND_NEW_RECORD"
        elif passed_1pct:
            vcode = "BREAKTHROUGH_1PCT_ONLY"
        elif new_rec:
            vcode = "NEW_RECORD_UNDER_1PCT"
        else:
            vcode = "UNDER_1PCT_NO_NEW_RECORD"

        verdict = {
            "code": vcode,
            "best_fmix_arm": best_fmix[1],
            "best_fmix_sel": best_fmix[2],
            "best_vs_fmix_pct": float(best_fmix[0]),
            "passed_1pct_fmix": passed_1pct,
            "best_M_arm": best_M[1],
            "best_M_sel": best_M[2],
            "best_M_bpb": float(best_M[0]),
            "best_M_vs_080_planc_pct": vs_080_pct,
            "new_record_vs_080": new_rec,
            "r8_full_primary_sel": r8f_best_sel,
            "summary": (
                f"対自本体 Fmix 最良は {best_fmix[1]}/{best_fmix[2]} の {best_fmix[0]:+.4f}%（+1.0% {'突破' if passed_1pct else '未達'}）、"
                f"最良絶対 M は {best_M[1]}/{best_M[2]} の {best_M[0]:.6f} bpb（対 080 PlanC {vs_080_pct:+.4f}%、{'新記録更新' if new_rec else '未更新'}）。"
            ),
        }

        summary = {
            "date": "2026-12-16",
            "gpu": "2x Tesla P40 (GPU 0 & GPU 1)",
            "colab_ccu": 0.0,
            "sealed_test_touched": False,
            "seed": SEED,
            "n_dev_positions": int(n_dev),
            "n_dev_bytes": int(nb_dev),
            "n_dev_articles": int(n_docs),
            "r3_fixed2_flops_total": r3_fixed2_flops_total,
            "step0_report": step0_report,
            "warmup_train_log": json.loads((WORKDIR / "train_log_r8_warmup.json").read_text()),
            "ref_078_r6b_base": ref_078_r6b_base,
            "ref_080_planc": ref_080_planc,
            "arms": arms_out,
            "strata_076_eq_r3_f2": strata_out,
            "verdict": verdict,
            "eval_elapsed_s": float(time.time() - t_start),
        }

        sum_path = WORKDIR / "summary.json"
        if args.mode == "replay":
            prev = json.loads(sum_path.read_text())
            max_diff = 0.0
            for arm in EVAL_ARMS:
                for sname in arms_out[arm]["selectors"]:
                    for bk in budgets:
                        a1 = arms_out[arm]["selectors"][sname]["budgets"][bk]["M_bpb"]
                        a0 = prev["arms"][arm]["selectors"][sname]["budgets"][bk]["M_bpb"]
                        max_diff = max(max_diff, abs(a1 - a0))
            print(f"\n[REPLAY-082] max_bpb_diff vs saved summary.json = {max_diff:.3e}", flush=True)
            assert max_diff < 1e-9, f"Replay mismatch: {max_diff}"
            print("[REPLAY-082] EXACT REPRODUCIBILITY VERIFIED (max_bpb_diff < 1e-9)!", flush=True)
        else:
            torch.save(new_sels, sel_path)
            sum_path.write_text(json.dumps(summary, indent=2))
            write_result_md(summary, WORKDIR / "RESULT.md")
            print(f"\n[EVAL-082] Saved {sel_path}, {sum_path}, and {WORKDIR / 'RESULT.md'} in {summary['eval_elapsed_s']:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
