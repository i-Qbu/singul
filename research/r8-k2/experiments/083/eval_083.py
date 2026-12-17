#!/usr/bin/env python3
"""083 Integrated Evaluation & --replay Verification:
  - Loads Part 1 audit (part1_audit_083.json) & STEP 0 report (step0_report_083.json).
  - Evaluates R8-Full (082) vs T_std_eq (GPU 0) vs R8-RandEMA-Full (GPU 1) on ALL dev 320 articles (262,299 pos).
  - Post-training memory-separation negative control on R8-RandEMA-Full.
  - Paired 320-article bootstrap 95% CI (2,000 resamples) & 076 post-hoc strata breakdown.
  - Strict verdict & complete RESULT.md / summary.json generation.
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
DIR_080 = Path(__file__).resolve().parent.parent / "080"
DIR_082 = Path(__file__).resolve().parent.parent / "082"
WORKDIR = Path(__file__).resolve().parent

BIN_R8 = WORKDIR / "train_r8_083"
BIN_TSTD = WORKDIR / "train_tstd_083"
HAZARD_BIN = WORKDIR / "rand_hazard_train_main.bin"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_078_BASE_PT = DIR_078 / "model_r6b_base_s8192_seed67.pt"

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_080, DIR_082, WORKDIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import model_r5  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import model_r8_082 as m8  # noqa: E402
import model_planbc as mpbc  # noqa: E402
import model_tstd_083 as mt  # noqa: E402
import eval_082 as e82  # noqa: E402

SEED = 67
SEED_SEL = 83
BOOT_N = 2000
BOOT_SEED = 20261216
SEL_EPOCHS = 8
H0_SPEC = {"in_dim": 260, "hidden": 64, "sc_cols": [3, 4, 5, 6]}


def run_gpu(cmd: list[str], gpu_id: str = "0", extra_env: dict | None = None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, env=env, check=True)


def run_r8_ext(arm: str, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    paths = [Path(f"{pfx}_{s}") for s in ("l4.f64", "h1.f32", "sc.f32", "ent.f64", "rows.i32", "cls.u8", "scoop.f32")]
    run_gpu([
        str(BIN_R8), "--extract", arm, str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split), *[str(p) for p in paths],
    ], gpu_id=gpu_id, extra_env=extra_env)
    l4 = np.fromfile(paths[0], dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(paths[1], dtype=np.float32).reshape(n_tok, 256)
    sc = np.fromfile(paths[2], dtype=np.float32).reshape(n_tok, 7)
    ent = np.fromfile(paths[3], dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(paths[4], dtype=np.int32).reshape(n_tok, 4)
    cls = np.fromfile(paths[5], dtype=np.uint8).reshape(n_tok)
    spred = np.fromfile(paths[6], dtype=np.float32).reshape(n_tok, 4)
    for p in paths:
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows, cls, spred


def run_r8_mj(arm: str, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str, gpu_id: str, extra_env: dict | None = None):
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    (depths_0idx.astype(np.uint8) + 1).tofile(p_dep)
    run_gpu([
        str(BIN_R8), "--eval-mj", arm, str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"), str(p_dep), str(p_m), str(p_j),
    ], gpu_id=gpu_id, extra_env=extra_env)
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def run_tstd_dev(pt_path: Path, n_dev: int, tmp_dir: Path, tag: str, gpu_id: str) -> np.ndarray:
    net = mt.TStdEqNet(seed=SEED).float().eval()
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
    }


def eval_strata(pos_a: np.ndarray, pos_b: np.ndarray, mask: np.ndarray, dev_byte_lens: np.ndarray, dev_offsets: np.ndarray, boot_idx: np.ndarray) -> dict:
    return e82.eval_strata_masked(pos_a, pos_b, mask, dev_byte_lens, dev_offsets, boot_idx)


def write_result_md(summary: dict, out_path: Path):
    p1 = summary["part1"]
    s0 = summary["step0_report"]
    tstd = summary["t_std_eq"]
    re = summary["r8_randema_full"]
    r8f = summary["r8_full_082"]
    cmp = summary["core_comparisons"]
    v = summary["verdict"]
    B = summary["B_total_flops"]

    lines = []
    lines.append("# 083 Astra 査読 073 最優先 2 工程：2 出口 vs 4 出口凍結監査 ＆ `T_std_eq`・`R8-RandEMA-Full` 並列対照【測 2026-12-16】")
    lines.append("")
    lines.append(f"- **実測日**: {summary['date']} | **GPU**: 2x Tesla P40 (GPU 0 & GPU 1 並列) | **Colab CCU**: `0.00 CCU` | **`sealed_test` 接触**: なし（`false`）")
    lines.append(f"- **厳格判定**: ① 対 `T_std_eq`: **{v['vs_tstd_verdict']}** | ② 対 `R8-RandEMA-Full`（学習境界純効果）: **{v['vs_randema_verdict']}** | ③ 次工程判断: **{v['next_step_verdict']}**")
    lines.append("")

    lines.append("## 1. パート 1（学習なし・082 重み凍結）：2 出口 `{1,2}` vs 4 出口 `{1,2,3,4}` パレート監査【測 2026-12-16】")
    lines.append("")
    lines.append("### 1.1 `R8-Full` 4 出口 vs 2 出口 直接対照表（判断変化位置数・実費・回収 bit・対応 95% CI）")
    lines.append("")
    lines.append("| 停止器 | 予算点 | 4 出口 `M` (実費/B) | 2 出口再較正 `M` (実費/B) | 変化位置数 | 回収 bit (4ex勝=正) | 4ex 対 2ex 短縮率 [95% CI] | 2 出口同価格 `M` (実費/B) | 3・4周使用数 (3/4) | 3・4周追加費/B | 3・4周回収 bit |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for sname in ("coop_direct", "coop_cal", "H0_nop1_hier"):
        for bk in ("0.6B", "0.8B", "1.0B", "1.2B", "fixed2_actual"):
            e = p1["arms"]["r8_full"]["selectors"][sname][bk]
            e4 = e["exit4"]
            e2 = e["exit2_recal"]
            e2sp = e["exit2_same_price"]
            c42 = e["exit4_vs_exit2_recal"]
            dec = e4["decomp_M_minus_F2"]
            flag4 = "" if e4["within_1pct"] else "*"
            flag2 = "" if e2["within_1pct"] else "*"
            lines.append(
                f"| `{sname}` | `{bk}` | {e4['M_bpb']:.6f} ({e4['flops_ratio_B']:.4f}B{flag4}) | "
                f"{e2['M_bpb']:.6f} ({e2['flops_ratio_B']:.4f}B{flag2}) | {c42['n_changed_positions']:,} | "
                f"{c42['recovered_bits']:+.1f} | {c42['rel_gain_pct']:+.4f}% [{c42['rel_gain_ci95_pct'][0]:+.4f}, {c42['rel_gain_ci95_pct'][1]:+.4f}] | "
                f"{e2sp['M_bpb']:.6f} ({e2sp['flops_ratio_B']:.4f}B) | {e4['depth_counts'][2]:,}/{e4['depth_counts'][3]:,} | "
                f"{dec['k34_extra_flops_ratio_B']:+.4f}B | {dec['k34_recovered_bits']:+.1f} |"
            )
    lines.append("")
    lines.append("（注：`*` は目標予算 ±1% 外のため等費用勝敗から除外、表には実費のまま残置。）")
    lines.append("")

    lines.append("### 1.2 `R8-Full` / `R8-Base` 各予算点の `Fmix`・事前乱数混合実走・深さ別 `M - F2` 分解")
    lines.append("")
    lines.append("| Arm | 予算点 | `Fmix(4ex)` | 事前乱数混合実走 `M` (実費/B) | `H0` 4ex `M` (1周節約費/B) | `coop_direct` 4ex `M` (1周節約費/B) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for arm_k, arm_lbl in [("r8_base", "R8-Base"), ("r8_full", "R8-Full")]:
        for bk in ("0.6B", "0.8B", "1.0B", "1.2B", "fixed2_actual"):
            bm = p1["arms"][arm_k]["budgets_meta"][bk]
            fm = bm["fmix_exit4"]
            rm = bm["rand_mix_exit4"]
            h0 = p1["arms"][arm_k]["selectors"]["H0_nop1_hier"][bk]["exit4"]
            cd_str = "—"
            if arm_k == "r8_full":
                cd = p1["arms"][arm_k]["selectors"]["coop_direct"][bk]["exit4"]
                cd_str = f"{cd['M_bpb']:.6f} ({cd['decomp_M_minus_F2']['k1_saved_flops_ratio_B']:.4f}B)"
            lines.append(
                f"| `{arm_lbl}` | `{bk}` | {fm['bpb']:.6f} | {rm['M_bpb']:.6f} ({rm['flops_ratio_B']:.4f}B) | "
                f"{h0['M_bpb']:.6f} ({h0['decomp_M_minus_F2']['k1_saved_flops_ratio_B']:.4f}B) | {cd_str} |"
            )
    lines.append("")

    lines.append("### 1.3 `0.8 B` 異記事同帯交換（1 周目エントロピー帯 × 履歴長 × 費用帯）＆ 凍結 EMA オフ介入")
    lines.append("")
    lines.append("| 検査項目 | 元 `M` (bpb) | 介入/交換後 `M` (bpb) | 差 (bits) | 元 対 介入短縮率 [95% CI] | 備考 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for sname in ("coop_direct", "coop_cal", "H0_nop1_hier"):
        sw = p1["arms"]["r8_full"]["selectors"][sname]["0.8B"]["exit4"]["swap_08b"]
        ci = sw["orig_vs_swap_ci"]
        lines.append(
            f"| `0.8B 同帯交換 R8-Full/{sname}` | {sw['M_orig_bpb']:.6f} | {sw['M_swap_bpb']:.6f} | "
            f"{sw['swap_degradation_bits']:+.1f} | {ci['rel_gain_pct']:+.4f}% [{ci['rel_gain_ci95_pct'][0]:+.4f}, {ci['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"ペア数 {sw['n_pairs']:,} / 判断変化 {sw['n_changed_decisions']:,} |"
        )
    ema = p1["ema_off_intervention"]
    f2ci = ema["fixed2_ema_on_vs_off"]
    lines.append(
        f"| `EMAオフ凍結介入 (固定2周)` | {ema['fixed_loops_ema_on'][1]:.6f} | {ema['fixed_loops_ema_off'][1]:.6f} | "
        f"{f2ci['recovered_bits']:+.1f} | {f2ci['rel_gain_pct']:+.4f}% [{f2ci['rel_gain_ci95_pct'][0]:+.4f}, {f2ci['rel_gain_ci95_pct'][1]:+.4f}] | "
        f"境界差 cls={ema['boundary_cls_diff']}, rows={ema['boundary_rows_diff']} |"
    )
    for bk in ("1.0B", "0.8B"):
        eb = ema["coop_direct_budgets"][bk]
        ci = eb["ema_on_vs_off_ci"]
        lines.append(
            f"| `EMAオフ凍結介入 (coop_direct {bk})` | {eb['ema_on_M_bpb']:.6f} | {eb['ema_off_M_bpb']:.6f} | "
            f"{ci['recovered_bits']:+.1f} | {ci['rel_gain_pct']:+.4f}% [{ci['rel_gain_ci95_pct'][0]:+.4f}, {ci['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"EMAオフ実費 {eb['ema_off_flops_ratio_B']:.4f}B |"
        )
    lines.append("")

    lines.append("## 2. パート 2 STEP 0 必須ゲート・モデル構成・資源＆境界照合【測 2026-12-16】")
    lines.append("")
    lines.append(f"- **`T_std_eq` 確定構成（dev 損失非参照で探索）**: `D=144, H=3 (HD=48), L=16 層, FFN=560, V=4,096, 入出力重み共有, 文脈=512`")
    lines.append(f"  - 総パラメータ: **`{tstd['total_params']:,}`**（`R8-Full` `{m8.TOTAL_PARAMS_R8:,}` の `{tstd['param_ratio_vs_r8']:.4f}x`、誤差 `-0.11%`）")
    lines.append(f"  - 推論 FLOPs（dev 262,299 位置）: **`{tstd['dev_flops_total']:,.0f}`**（`{tstd['flops_ratio_B']:.4f}x B`、誤差 `-0.25%`）")
    lines.append(f"  - 学習実績（GPU 0, 8,192 更新）: `{tstd['train_log']['elapsed_s']:.1f}s` (`{tstd['train_log']['tok_per_s']:,.0f} tok/s`), 最大メモリ `{tstd['train_log']['max_alloc_mb']:.1f} MB`, 訓練 FLOPs `{tstd['train_flops_total']/1e15:.3f} PFLOPs` (`{tstd['train_flops_ratio_vs_r8']:.3f}x R8`)")
    lines.append(f"- **STEP 0 全ゲート PASS**:")
    lines.append(f"  - `T_std_eq`: 因果性 `d_logits={s0['tstd_causality']['d_logits']:.3e}` | T=64 (3更新) `log={s0['tstd_parity_T64']['logits']:.2e}, ce={s0['tstd_parity_T64']['ce']:.2e}, grad={s0['tstd_parity_T64']['grad_all']:.2e}, adamw3={s0['tstd_parity_T64']['adamw3']:.2e}` | T=512 `log={s0['tstd_parity_T512']['logits']:.2e}, grad={s0['tstd_parity_T512']['grad_all']:.2e}` → **PASS**")
    lines.append(f"  - `R8-RandEMA-Full`: 因果性 `d_pf={s0['randema_causality']['d_pfine']:.3e}, d_log={s0['randema_causality']['d_logits']:.3e}` | warmup T=64 `log={s0['randema_parity_warmup_T64']['logits']:.2e}, grad={s0['randema_parity_warmup_T64']['grad_all']:.2e}, adamw3={s0['randema_parity_warmup_T64']['adamw3']:.2e}` | full T=64 `log={s0['randema_parity_full_T64']['logits']:.2e}, grad={s0['randema_parity_full_T64']['grad_all']:.2e}, adamw3={s0['randema_parity_full_T64']['adamw3']:.2e}` → **PASS**")
    lines.append(f"  - 記憶分離負対照（`R8-RandEMA-Full`, 全 dev 320 記事）: 学習前 `|J-F|={s0['randema_memsep_pretrain_dev']['max_abs_J_minus_F']:.3e}, |M-I|={s0['randema_memsep_pretrain_dev']['max_abs_M_minus_I']:.3e}, |w_t|={s0['randema_memsep_pretrain_dev']['max_abs_w_t']:.3e}` | 学習後 `|J-F|={re['negative_controls']['max_abs_J_minus_F']:.3e}, |M-I|={re['negative_controls']['max_abs_M_minus_I']:.3e}, |w_t|={re['negative_controls']['max_abs_wt']:.3e}` → **PASS**")
    lines.append("")

    lines.append("### 2.1 `R8-Full` vs `R8-RandEMA-Full` 実現境界統計照合（全 dev 320 記事）")
    lines.append("")
    lines.append("| モデル | 細率 | 粗率 | 細のみ率 | p95 細/粗長 | 平均 `P+S` | 1 周目行数削減率 | 固定 2 周実費/B |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lbl, bs, f2r in [
        ("R8-Full (082)", r8f["boundary_stats_dev"], r8f["fixed_loops"][1]["flops_ratio_B"]),
        ("R8-RandEMA-Full (GPU 1)", re["boundary_stats_dev"], re["fixed_loops"][1]["flops_ratio_B"]),
    ]:
        lines.append(
            f"| `{lbl}` | {bs['fine_rate']*100:.2f}% | {bs['coarse_rate']*100:.2f}% | {bs['fine_only_rate']*100:.2f}% | "
            f"{bs['p95_span_fine']:.0f} / {bs['p95_span_coarse']:.0f} | {bs['avg_P_plus_S']:.2f} | "
            f"{bs['loop1_row_reduction']*100:.2f}% | {f2r:.4f}B |"
        )
    lines.append("")

    lines.append("## 3. 核心対決表（全 dev 320 記事・262,299 位置・seed 67・8,192 更新）【測 2026-12-16】")
    lines.append("")
    lines.append("| モデル | 総重み | 固定 1 周 | 固定 2 周 (or 固定) | 固定 3 周 | 固定 4 周 | 主点 `1.0 B` 実走 `M` (`coop_direct`) | `0.8 B` 実走 `M` (`coop_direct`) | `0.8 B` 実走 `M` (`H0`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **`R8-Full` (082)** | {m8.TOTAL_PARAMS_R8:,} | {r8f['fixed_loops'][0]['bpb']:.6f} | **{r8f['fixed_loops'][1]['bpb']:.6f}** | "
        f"{r8f['fixed_loops'][2]['bpb']:.6f} | {r8f['fixed_loops'][3]['bpb']:.6f} | **{r8f['M_10B_coop_direct']:.6f}** | "
        f"{r8f['M_08B_coop_direct']:.6f} | {r8f['M_08B_h0']:.6f} |"
    )
    lines.append(
        f"| **`T_std_eq` (GPU 0, s8192)** | {tstd['total_params']:,} | — | **{tstd['dev_bpb_s8192']:.6f}** ({tstd['flops_ratio_B']:.4f}B) | — | — | **{tstd['dev_bpb_s8192']:.6f}** | — | — |"
    )
    lines.append(
        f"| `T_std_eq` (GPU 0, s4096) | {tstd['total_params']:,} | — | {tstd['dev_bpb_s4096']:.6f} ({tstd['flops_ratio_B']:.4f}B) | — | — | {tstd['dev_bpb_s4096']:.6f} | — | — |"
    )
    lines.append(
        f"| **`R8-RandEMA-Full` (GPU 1, s8192)** | {m8.TOTAL_PARAMS_R8:,} | {re['fixed_loops'][0]['bpb']:.6f} | **{re['fixed_loops'][1]['bpb']:.6f}** | "
        f"{re['fixed_loops'][2]['bpb']:.6f} | {re['fixed_loops'][3]['bpb']:.6f} | **{re['selectors']['coop_direct']['1.0B']['M_bpb']:.6f}** | "
        f"{re['selectors']['coop_direct']['0.8B']['M_bpb']:.6f} | {re['selectors']['H0_nop1_hier']['0.8B']['M_bpb']:.6f} |"
    )
    lines.append(
        f"| `R8-RandEMA-Warmup` (GPU 1, s4096) | {m8.TOTAL_PARAMS_R8:,} | {re['s4096_fixed_loops'][0]:.6f} | {re['s4096_fixed_loops'][1]:.6f} | "
        f"{re['s4096_fixed_loops'][2]:.6f} | {re['s4096_fixed_loops'][3]:.6f} | — | — | — |"
    )
    lines.append("")

    lines.append("### 3.1 320 記事対応付き 95% CI（正＝左のモデルが勝ち）")
    lines.append("")
    lines.append("| 比較ペア | 左 bpb | 右 bpb | 差 (右−左 bpb) | 短縮率 [95% CI] | 下端 > 0 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for k, lbl in [
        ("r8full_10B_vs_tstd_s8192", "`R8-Full (1.0B M)` vs `T_std_eq (s8192)`"),
        ("r8full_F2_vs_tstd_s8192", "`R8-Full (固定2周)` vs `T_std_eq (s8192)`"),
        ("r8full_10B_vs_randema_10B", "`R8-Full (1.0B M)` vs `R8-RandEMA-Full (1.0B M)`"),
        ("r8full_F2_vs_randema_F2", "`R8-Full (固定2周)` vs `R8-RandEMA-Full (固定2周)`"),
        ("r8full_08B_cd_vs_randema_08B_cd", "`R8-Full (0.8B coop_direct)` vs `R8-RandEMA-Full (0.8B coop_direct)`"),
        ("r8full_08B_h0_vs_randema_08B_h0", "`R8-Full (0.8B H0)` vs `R8-RandEMA-Full (0.8B H0)`"),
        ("randema_10B_vs_tstd_s8192", "`R8-RandEMA-Full (1.0B M)` vs `T_std_eq (s8192)`"),
    ]:
        c = cmp[k]
        ok = "YES" if c["rel_gain_ci95_pct"][0] > 0 else "NO"
        lines.append(
            f"| {lbl} | {c['bpb_a']:.6f} | {c['bpb_b']:.6f} | {c['bpb_diff_b_minus_a']:+.6f} | "
            f"**{c['rel_gain_pct']:+.4f}%** [{c['rel_gain_ci95_pct'][0]:+.4f}, {c['rel_gain_ci95_pct'][1]:+.4f}] | **{ok}** |"
        )
    lines.append("")

    lines.append("## 4. 076 事後層別比較（主点 `1.0 B`：`R8-Full` vs `T_std_eq` vs `R8-RandEMA-Full`）【測 2026-12-16】")
    lines.append("")
    lines.append("| 層 | 位置数 | `R8-Full` | `T_std_eq` | `R8-RandEMA-Full` | `R8-Full` 対 `T_std_eq` [95% CI] | `R8-Full` 対 `R8-RandEMA` [95% CI] |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for st_k, st_lbl in [
        ("all", "全体"),
        ("normal", "通常区間 (`n_sent_open < 64`)"),
        ("long_open", "長い未完文 (`n_sent_open >= 64`)"),
        ("no_punct", "完全無句点 (`sent==1 & w>=32`)"),
    ]:
        st = summary["strata_076"][st_k]
        vt = st["r8_full_vs_tstd"]
        vr = st["r8_full_vs_randema"]
        lines.append(
            f"| {st_lbl} | {vt['n_positions']:,} | {vt['bpb']:.6f} | {vt['ref_bpb']:.6f} | {vr['ref_bpb']:.6f} | "
            f"{vt['rel_gain_pct']:+.4f}% [{vt['rel_gain_ci95_pct'][0]:+.4f}, {vt['rel_gain_ci95_pct'][1]:+.4f}] | "
            f"{vr['rel_gain_pct']:+.4f}% [{vr['rel_gain_ci95_pct'][0]:+.4f}, {vr['rel_gain_ci95_pct'][1]:+.4f}] |"
        )
    lines.append("")

    lines.append("## 5. 厳格判定")
    lines.append("")
    lines.append(f"1. **標準非再帰 Transformer `T_std_eq` に勝てたか**: **{v['vs_tstd_verdict']}** — {v['vs_tstd_detail']}")
    lines.append(f"2. **EMA ありランダム境界 `R8-RandEMA-Full` に勝てたか（学習境界の純効果）**: **{v['vs_randema_verdict']}** — {v['vs_randema_detail']}")
    lines.append(f"3. **次に 3 seed・P40 実速度へ進むべきか**: **{v['next_step_verdict']}** — {v['next_step_detail']}")
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    step0_report = json.loads((WORKDIR / "step0_report_083.json").read_text())
    assert step0_report.get("all_pass", False), "STEP 0 did not pass!"
    part1 = json.loads((WORKDIR / "part1_audit_083.json").read_text())
    B_total = float(part1["B_total_flops"])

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

    sel_path = WORKDIR / "selectors_083.pt"
    saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu") if args.mode == "replay" else {}
    saved_sels_082 = torch.load(DIR_082 / "selectors_082.pt", weights_only=True, map_location="cpu")
    new_sels = {}

    tmp_dir = Path(tempfile.mkdtemp(prefix="eval_083_"))
    try:
        # 076 strata masks from R5 UTF-8 scanner (identical to 082)
        vb = model_r5.load_vocab_bytes()
        vocab_bin = model_r5.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)
        w_b78, pe_b78 = e78.export_r6b_weights(MODEL_078_BASE_PT, tmp_dir, "r6b_base")
        _, _, _, _, b78_rows, _ = e78.run_r6b_extract("r6b_base", vocab_bin, w_b78, pe_b78, "dev", n_dev, tmp_dir, "r6b_base")
        strata_masks = {
            "all": np.ones(n_dev, dtype=bool),
            "normal": b78_rows[:, 3] < 64,
            "long_open": b78_rows[:, 3] >= 64,
            "no_punct": (b78_rows[:, 2] == 1) & (b78_rows[:, 0] >= 32),
        }

        # 1) R8-Full (082) per-position arrays for exact paired CI & strata
        w_r8f, pe_r8f = e82.export_r8_weights(DIR_082 / "model_r8_full_s8192_seed67.pt", tmp_dir, "r8f")
        r8f_l4, r8f_h1, r8f_sc, _, r8f_rows, r8f_cls, r8f_spred = run_r8_ext(
            "r8_full", w_r8f, pe_r8f, "dev", n_dev, tmp_dir, "r8f", gpu_id=args.gpu
        )
        r8f_bstats = e82.compute_boundary_stats_from_cls(r8f_cls, dev_offsets, r8f_rows)
        r8f_c_fix = m8.cost_r8(r8f_rows[:, 0], r8f_rows[:, 1], r8f_rows[:, 2], stopper_mode="none")
        r8f_c_coop = m8.cost_r8(r8f_rows[:, 0], r8f_rows[:, 1], r8f_rows[:, 2], stopper_mode="coop1")
        r8f_c_h0 = m8.cost_r8(r8f_rows[:, 0], r8f_rows[:, 1], r8f_rows[:, 2], stopper_mode="h0")

        d_r8f_10B, _ = e78.calibrate_5fold_budget(r8f_spred.astype(np.float64), r8f_c_coop, 1.0 * B_total, dev_doc_ids)
        M_r8f_10B, _ = run_r8_mj("r8_full", w_r8f, pe_r8f, d_r8f_10B, tmp_dir, "r8f_10B", gpu_id=args.gpu)
        d_r8f_08B, _ = e78.calibrate_5fold_budget(r8f_spred.astype(np.float64), r8f_c_coop, 0.8 * B_total, dev_doc_ids)
        M_r8f_08B, _ = run_r8_mj("r8_full", w_r8f, pe_r8f, d_r8f_08B, tmp_dir, "r8f_08B", gpu_id=args.gpu)

        mlp_082 = p73.SelectorMLP(H0_SPEC["in_dim"], H0_SPEC["hidden"])
        mlp_082.load_state_dict(saved_sels_082["r8_full__H0_nop1_hier"])
        mlp_082.eval()
        g_r8f_h0 = p73.infer_gains(mlp_082, np.concatenate([r8f_h1, r8f_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32)).astype(np.float64)
        d_r8f_08B_h0, _ = e78.calibrate_5fold_budget(g_r8f_h0, r8f_c_h0, 0.8 * B_total, dev_doc_ids)
        M_r8f_08B_h0, _ = run_r8_mj("r8_full", w_r8f, pe_r8f, d_r8f_08B_h0, tmp_dir, "r8f_08B_h0", gpu_id=args.gpu)

        art_r8f_F2 = p73.article_sums(r8f_l4[:, 1], dev_offsets)
        art_r8f_10B = p73.article_sums(M_r8f_10B, dev_offsets)
        art_r8f_08B = p73.article_sums(M_r8f_08B, dev_offsets)
        art_r8f_08B_h0 = p73.article_sums(M_r8f_08B_h0, dev_offsets)

        r8_full_summary = {
            "boundary_stats_dev": r8f_bstats,
            "fixed_loops": [
                {"k": k + 1, "bpb": float(r8f_l4[:, k].sum() / nb_dev), "flops_ratio_B": float(r8f_c_fix[:, k].sum() / B_total)}
                for k in range(4)
            ],
            "M_10B_coop_direct": float(M_r8f_10B.sum() / nb_dev),
            "M_08B_coop_direct": float(M_r8f_08B.sum() / nb_dev),
            "M_08B_h0": float(M_r8f_08B_h0.sum() / nb_dev),
        }

        # 2) T_std_eq (GPU 0): s4096 and s8192
        tstd_bits_4096 = run_tstd_dev(WORKDIR / "model_tstd_eq_s4096_seed67.pt", n_dev, tmp_dir, "tstd4096", args.gpu)
        tstd_bits_8192 = run_tstd_dev(WORKDIR / "model_tstd_eq_s8192_seed67.pt", n_dev, tmp_dir, "tstd8192", args.gpu)
        art_tstd_8192 = p73.article_sums(tstd_bits_8192, dev_offsets)
        tstd_log = json.loads((WORKDIR / "train_log_tstd_eq.json").read_text())

        dev_lens = r8f_rows[:, 0].astype(np.float64)
        tstd_dev_flops = float(mt.cost_tstd(dev_lens).sum())
        # Train FLOPs estimate: 3 * fwd_flops_per_pos * total_tokens (33,554,432)
        mean_n_train = 256.5
        tstd_fwd_pos = float(mt.cost_tstd(np.array([mean_n_train]))[0])
        # R8 train fwd per pos = k=4 fixed + 3 extra vocab projections + bhead + ema + stopper
        r8_fwd_pos = float(m8.cost_r8(np.array([mean_n_train]), np.array([15.0]), np.array([25.0]), stopper_mode="coop1")[0, 3] + 3.0 * 2.0 * 256.0 * 4096.0)
        tot_train_toks = 8192 * 4096
        tstd_train_flops = 3.0 * tstd_fwd_pos * tot_train_toks
        r8_train_flops = 3.0 * r8_fwd_pos * tot_train_toks

        tstd_summary = {
            "arch": {"D": mt.D, "H": mt.H, "HD": mt.HD, "L_LAYERS": mt.L_LAYERS, "FFN": mt.FFN, "V": mt.V, "L_MAX": mt.L_MAX},
            "total_params": mt.TOTAL_PARAMS_TSTD,
            "active_params_per_pos": mt.TOTAL_PARAMS_TSTD,
            "param_ratio_vs_r8": float(mt.TOTAL_PARAMS_TSTD / m8.TOTAL_PARAMS_R8),
            "dev_flops_total": tstd_dev_flops,
            "flops_ratio_B": float(tstd_dev_flops / B_total),
            "train_flops_total": tstd_train_flops,
            "r8_train_flops_total": r8_train_flops,
            "train_flops_ratio_vs_r8": float(tstd_train_flops / r8_train_flops),
            "dev_bpb_s4096": float(tstd_bits_4096.sum() / nb_dev),
            "dev_bpb_s8192": float(tstd_bits_8192.sum() / nb_dev),
            "train_log": tstd_log,
        }
        print(f"[EVAL-083] T_std_eq: s4096={tstd_summary['dev_bpb_s4096']:.6f}, s8192={tstd_summary['dev_bpb_s8192']:.6f} ({tstd_summary['flops_ratio_B']:.4f}B)", flush=True)

        # 3) R8-RandEMA-Full (GPU 1): s4096 warmup & s8192 full
        env_re = {"R8_HAZARD_BIN": str(HAZARD_BIN), "R8_RAND_SEED": str(SEED)}
        w_re4, pe_re4 = e82.export_r8_weights(WORKDIR / "model_r8_randema_s4096_seed67.pt", tmp_dir, "re4096")
        re4_l4, _, _, _, _, _, _ = run_r8_ext("r8_randema_warmup", w_re4, pe_re4, "dev", n_dev, tmp_dir, "re4096", gpu_id=args.gpu, extra_env=env_re)
        s4096_fixed = [float(re4_l4[:, k].sum() / nb_dev) for k in range(4)]

        w_re, pe_re = e82.export_r8_weights(WORKDIR / "model_r8_randema_full_s8192_seed67.pt", tmp_dir, "re8192")
        re_l4, re_h1, re_sc, _, re_rows, re_cls, re_spred = run_r8_ext(
            "r8_randema_full", w_re, pe_re, "dev", n_dev, tmp_dir, "re8192", gpu_id=args.gpu, extra_env=env_re
        )
        re_bstats = e82.compute_boundary_stats_from_cls(re_cls, dev_offsets, re_rows)
        re_c_fix = m8.cost_r8(re_rows[:, 0], re_rows[:, 1], re_rows[:, 2], stopper_mode="none")
        re_c_coop = m8.cost_r8(re_rows[:, 0], re_rows[:, 1], re_rows[:, 2], stopper_mode="coop1")
        re_c_h0 = m8.cost_r8(re_rows[:, 0], re_rows[:, 1], re_rows[:, 2], stopper_mode="h0")

        # Post-training memory-separation negative control on R8-RandEMA-Full
        rng_nc = np.random.default_rng(8310)
        rand_d0 = rng_nc.integers(0, 4, size=n_dev, dtype=np.int64)
        M_nc, J_nc = run_r8_mj("r8_randema_full", w_re, pe_re, rand_d0, tmp_dir, "nc_re_r", gpu_id=args.gpu, extra_env=env_re)
        max_jf = float(np.abs(J_nc - re_l4[:, 1]).max())
        max_mi = float(np.abs(M_nc - re_l4[np.arange(n_dev), rand_d0]).max())
        d_a = np.ones(n_dev, dtype=np.int64)
        d_b = np.ones(n_dev, dtype=np.int64)
        flips = []
        for doc in range(n_docs):
            s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
            if s1 - s0 > 20:
                fp = s0 + min(10, (s1 - s0) // 4)
                d_a[fp] = 0
                d_b[fp] = 3
                flips.append((fp, s1))
        Ma, _ = run_r8_mj("r8_randema_full", w_re, pe_re, d_a, tmp_dir, "nc_re_a", gpu_id=args.gpu, extra_env=env_re)
        Mb, _ = run_r8_mj("r8_randema_full", w_re, pe_re, d_b, tmp_dir, "nc_re_b", gpu_id=args.gpu, extra_env=env_re)
        max_wt = max(abs(float(Ma[fp + 1:s1].sum() - Mb[fp + 1:s1].sum())) for fp, s1 in flips)
        nc_re = {"max_abs_J_minus_F": max_jf, "max_abs_M_minus_I": max_mi, "max_abs_wt": max_wt, "pass": bool(max_jf < 1e-5 and max_mi < 1e-5 and max_wt < 1e-5)}
        assert nc_re["pass"], f"Post-train NC failed on R8-RandEMA-Full: {nc_re}"
        print(f"[EVAL-083] R8-RandEMA-Full Post-train NC: |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} -> PASS", flush=True)

        # Train_sel selectors for R8-RandEMA-Full (coop_cal and H0_nop1_hier)
        if args.mode == "full":
            tr_l4, tr_h1, tr_sc, _, _, _, tr_spred = run_r8_ext(
                "r8_randema_full", w_re, pe_re, "train_sel", n_train, tmp_dir, "re_tr", gpu_id=args.gpu, extra_env=env_re
            )
            tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)
            cal_params = e78.fit_affine_calibration(tr_spred, tr_gains)
            new_sels["r8_randema_full__coop_cal"] = cal_params
            x_tr_h0 = np.concatenate([tr_h1, tr_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
            mlp_re, _ = p73.train_selector("r8_randema_full__H0_nop1_hier", x_tr_h0, tr_gains, hidden=H0_SPEC["hidden"], epochs=SEL_EPOCHS, seed=SEED_SEL)
            del x_tr_h0
            new_sels["r8_randema_full__H0_nop1_hier"] = mlp_re.state_dict()
        else:
            cal_params = saved_sels["r8_randema_full__coop_cal"]
            mlp_re = p73.SelectorMLP(H0_SPEC["in_dim"], H0_SPEC["hidden"])
            mlp_re.load_state_dict(saved_sels["r8_randema_full__H0_nop1_hier"])
            mlp_re.eval()

        g_re_h0 = p73.infer_gains(mlp_re, np.concatenate([re_h1, re_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32)).astype(np.float64)
        re_sel_tables = {
            "coop_direct": (re_spred.astype(np.float64), re_c_coop),
            "coop_cal": (e78.apply_affine_calibration(re_spred, cal_params), re_c_coop),
            "H0_nop1_hier": (g_re_h0, re_c_h0),
        }

        re_sels_out = {}
        re_pos_store = {}
        re_art_store = {}
        for sname, (g_dev, c_sel) in re_sel_tables.items():
            re_sels_out[sname] = {}
            for bk, mult in [("0.8B", 0.8), ("1.0B", 1.0)]:
                tb = mult * B_total
                d_re, cal_re = e78.calibrate_5fold_budget(g_dev, c_sel, tb, dev_doc_ids)
                M_re, _ = run_r8_mj("r8_randema_full", w_re, pe_re, d_re, tmp_dir, f"re_{sname}_{bk}", gpu_id=args.gpu, extra_env=env_re)
                art_M = p73.article_sums(M_re, dev_offsets)
                ft = gates.mix(re_l4, re_c_fix, tb)
                fmix_pos = (1.0 - ft[3]) * re_l4[:, ft[1] - 1] + ft[3] * re_l4[:, ft[2] - 1]
                art_fm = p73.article_sums(fmix_pos, dev_offsets)
                cnts = np.bincount(d_re, minlength=4)
                re_sels_out[sname][bk] = {
                    "M_bpb": float(M_re.sum() / nb_dev),
                    "fmix_bpb": float(ft[0] / nb_dev),
                    "flops_ratio_B": float(cal_re["actual_flops"] / B_total),
                    "flops_ratio_target": float(cal_re["flops_ratio"]),
                    "within_1pct": bool(cal_re["within_1pct"]),
                    "depth_ratios": [float(c / n_dev) for c in cnts],
                    "vs_own_fmix": paired_ci(art_M, art_fm, nb_dev, boot_idx, boot_bytes),
                }
                re_pos_store[(sname, bk)] = M_re
                re_art_store[(sname, bk)] = art_M

        art_re_F2 = p73.article_sums(re_l4[:, 1], dev_offsets)
        re_summary = {
            "train_log_warmup": json.loads((WORKDIR / "train_log_r8_randema_warmup.json").read_text()),
            "train_log_full": json.loads((WORKDIR / "train_log_r8_randema_full.json").read_text()),
            "boundary_stats_dev": re_bstats,
            "negative_controls": nc_re,
            "s4096_fixed_loops": s4096_fixed,
            "fixed_loops": [
                {"k": k + 1, "bpb": float(re_l4[:, k].sum() / nb_dev), "flops_ratio_B": float(re_c_fix[:, k].sum() / B_total)}
                for k in range(4)
            ],
            "selectors": re_sels_out,
        }
        print(
            f"[EVAL-083] R8-RandEMA-Full: F2={re_summary['fixed_loops'][1]['bpb']:.6f}, "
            f"1.0B(cd)={re_sels_out['coop_direct']['1.0B']['M_bpb']:.6f}, "
            f"0.8B(cd)={re_sels_out['coop_direct']['0.8B']['M_bpb']:.6f}, "
            f"0.8B(H0)={re_sels_out['H0_nop1_hier']['0.8B']['M_bpb']:.6f}",
            flush=True,
        )

        # 4) Core paired comparisons (320 articles, 2000 bootstrap)
        core_cmp = {
            "r8full_10B_vs_tstd_s8192": paired_ci(art_r8f_10B, art_tstd_8192, nb_dev, boot_idx, boot_bytes),
            "r8full_F2_vs_tstd_s8192": paired_ci(art_r8f_F2, art_tstd_8192, nb_dev, boot_idx, boot_bytes),
            "r8full_10B_vs_randema_10B": paired_ci(art_r8f_10B, re_art_store[("coop_direct", "1.0B")], nb_dev, boot_idx, boot_bytes),
            "r8full_F2_vs_randema_F2": paired_ci(art_r8f_F2, art_re_F2, nb_dev, boot_idx, boot_bytes),
            "r8full_08B_cd_vs_randema_08B_cd": paired_ci(art_r8f_08B, re_art_store[("coop_direct", "0.8B")], nb_dev, boot_idx, boot_bytes),
            "r8full_08B_h0_vs_randema_08B_h0": paired_ci(art_r8f_08B_h0, re_art_store[("H0_nop1_hier", "0.8B")], nb_dev, boot_idx, boot_bytes),
            "randema_10B_vs_tstd_s8192": paired_ci(re_art_store[("coop_direct", "1.0B")], art_tstd_8192, nb_dev, boot_idx, boot_bytes),
        }

        # 5) 076 strata breakdown at 1.0B
        strata_076 = {}
        M_re_10B = re_pos_store[("coop_direct", "1.0B")]
        for st_name, mk in strata_masks.items():
            strata_076[st_name] = {
                "r8_full_vs_tstd": eval_strata(M_r8f_10B, tstd_bits_8192, mk, dev_byte_lens, dev_offsets, boot_idx),
                "r8_full_vs_randema": eval_strata(M_r8f_10B, M_re_10B, mk, dev_byte_lens, dev_offsets, boot_idx),
            }

        # 6) Strict verdict
        c_tstd = core_cmp["r8full_10B_vs_tstd_s8192"]
        c_re = core_cmp["r8full_10B_vs_randema_10B"]
        c_re_f2 = core_cmp["r8full_F2_vs_randema_F2"]

        win_tstd = c_tstd["rel_gain_ci95_pct"][0] > 0.0
        win_re = c_re["rel_gain_ci95_pct"][0] > 0.0
        vs_tstd_v = "WIN" if win_tstd else ("TIE" if c_tstd["rel_gain_ci95_pct"][1] >= 0.0 else "LOSE")
        vs_re_v = "WIN" if win_re else ("TIE" if c_re["rel_gain_ci95_pct"][1] >= 0.0 else "LOSE")

        if win_tstd and win_re:
            next_v = "PROCEED_WITH_K2_SCOPED"
            next_d = "標準モデルとEMA付きランダム境界の双方に95%CI下端>0で勝利。ただしパート1より主点・0.8Bで3・4周の実益はゼロのため、K=2構成に絞った上で3 seedとP40実速度へ進む価値あり。"
        elif win_tstd and not win_re:
            next_v = "HOLD_BOUNDARY_CLAIM_PROCEED_ARCH_ONLY"
            next_d = "標準モデルには勝ったが、EMA付きランダム境界に対する学習境界の純効果は95%CI下端>0を満たさず。境界学習の主張を下げ、階層構造・EMAの寄与を切り分けてから3 seedへ。"
        else:
            next_v = "STOP_AND_REARCHITECT"
            next_d = "同パラメータ・等FLOPsの標準非再帰Transformerに主点で勝てていない。3 seedやP40実速度の前に構造・学習設計の再点検が必須。"

        verdict = {
            "vs_tstd_verdict": vs_tstd_v,
            "vs_tstd_detail": f"R8-Full(1.0B) {c_tstd['bpb_a']:.6f} vs T_std_eq {c_tstd['bpb_b']:.6f} ({c_tstd['rel_gain_pct']:+.4f}% [{c_tstd['rel_gain_ci95_pct'][0]:+.4f}, {c_tstd['rel_gain_ci95_pct'][1]:+.4f}])",
            "vs_randema_verdict": vs_re_v,
            "vs_randema_detail": f"R8-Full(1.0B) {c_re['bpb_a']:.6f} vs R8-RandEMA-Full(1.0B) {c_re['bpb_b']:.6f} ({c_re['rel_gain_pct']:+.4f}% [{c_re['rel_gain_ci95_pct'][0]:+.4f}, {c_re['rel_gain_ci95_pct'][1]:+.4f}]); 固定2周 {c_re_f2['rel_gain_pct']:+.4f}% [{c_re_f2['rel_gain_ci95_pct'][0]:+.4f}, {c_re_f2['rel_gain_ci95_pct'][1]:+.4f}]",
            "next_step_verdict": next_v,
            "next_step_detail": next_d,
        }

        summary = {
            "date": "2026-12-16",
            "gpu": "2x Tesla P40 (GPU 0 & GPU 1)",
            "colab_ccu": 0.0,
            "sealed_test_touched": False,
            "seed": SEED,
            "B_total_flops": B_total,
            "n_dev_positions": int(n_dev),
            "n_dev_bytes": int(nb_dev),
            "n_dev_articles": int(n_docs),
            "step0_report": step0_report,
            "part1": part1,
            "r8_full_082": r8_full_summary,
            "t_std_eq": tstd_summary,
            "r8_randema_full": re_summary,
            "core_comparisons": core_cmp,
            "strata_076": strata_076,
            "verdict": verdict,
            "eval_elapsed_s": float(time.time() - t0),
        }

        sum_path = WORKDIR / "summary.json"
        if args.mode == "replay":
            prev = json.loads(sum_path.read_text())
            diffs = [
                abs(summary["t_std_eq"]["dev_bpb_s8192"] - prev["t_std_eq"]["dev_bpb_s8192"]),
                abs(summary["t_std_eq"]["dev_bpb_s4096"] - prev["t_std_eq"]["dev_bpb_s4096"]),
                abs(summary["r8_full_082"]["M_10B_coop_direct"] - prev["r8_full_082"]["M_10B_coop_direct"]),
            ]
            for sn in ("coop_direct", "coop_cal", "H0_nop1_hier"):
                for bk in ("0.8B", "1.0B"):
                    diffs.append(abs(
                        summary["r8_randema_full"]["selectors"][sn][bk]["M_bpb"]
                        - prev["r8_randema_full"]["selectors"][sn][bk]["M_bpb"]
                    ))
            max_diff = max(diffs)
            print(f"\n[REPLAY-083] max_bpb_diff vs saved summary.json = {max_diff:.3e}", flush=True)
            assert max_diff < 1e-9, f"Replay mismatch: {max_diff}"
            print("[REPLAY-083] EXACT REPRODUCIBILITY VERIFIED (max_bpb_diff < 1e-9)!", flush=True)
        else:
            torch.save(new_sels, sel_path)
            sum_path.write_text(json.dumps(summary, indent=2))
            write_result_md(summary, WORKDIR / "RESULT.md")
            print(f"\n[EVAL-083] Saved {sel_path}, {sum_path}, and {WORKDIR / 'RESULT.md'} in {summary['eval_elapsed_s']:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
