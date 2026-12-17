#!/usr/bin/env python3
"""Gate 3 (085) Quiet Exclusive P40 External-Clock ABBA/BAAB Benchmark & Analysis.
- GPU: CUDA_VISIBLE_DEVICES=1 (exclusive, quiet, load1 < 4)
- 0.00 CCU, sealed_test strictly untouched (dev only)
- Modes:
    --full   : 100 convs x (512 prefill + 128 gen) ABBA/BAAB + 10 convs x 4,000-tok long gen (free + fixed)
    --replay : 20 convs x (512 prefill + 128 gen) ABBA/BAAB directional reproduction check
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
import numpy as np

DIR_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
BOOT_N = 2000
BOOT_SEED = 20261216


def get_hygiene_snapshot() -> dict:
    with open("/proc/loadavg") as f:
        la = f.read().strip().split()
    load1, load5, load15 = float(la[0]), float(la[1]), float(la[2])
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw",
         "--format=csv,noheader"],
        text=True
    ).strip().splitlines()
    gpus = []
    for line in smi:
        parts = [x.strip() for x in line.split(",")]
        gpus.append({
            "index": int(parts[0]),
            "name": parts[1],
            "temp_c": parts[2],
            "sm_clock": parts[3],
            "mem_clock": parts[4],
            "gpu_util": parts[5],
            "mem_used": parts[6],
            "power": parts[7],
        })
    ps_out = subprocess.check_output(
        ["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pcpu"], text=True
    ).splitlines()[:8]
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "load1": load1,
        "load5": load5,
        "load15": load15,
        "gpus": gpus,
        "top_procs": ps_out,
    }


def wait_quiet(max_wait_s: int = 120):
    t0 = time.time()
    while True:
        snap = get_hygiene_snapshot()
        g1_util = int(snap["gpus"][1]["gpu_util"].replace("%", "").strip())
        if snap["load1"] < 4.0 and g1_util == 0:
            return snap
        if time.time() - t0 > max_wait_s:
            print(f"[HYGIENE] Warning: load1={snap['load1']:.2f}, gpu1_util={g1_util}% after {max_wait_s}s wait")
            return snap
        print(f"[HYGIENE] Waiting for quiet host (load1={snap['load1']:.2f}, gpu1={g1_util}%)...")
        time.sleep(5)


def paired_ratio_ci(a: np.ndarray, b: np.ndarray, stat_fn, boot_idx: np.ndarray) -> dict:
    """Ratio stat_fn(a) / stat_fn(b) with paired conversation-level cluster bootstrap 95% CI."""
    va = float(stat_fn(a))
    vb = float(stat_fn(b))
    ratio = va / vb
    ra = np.array([stat_fn(a[idx]) for idx in boot_idx], dtype=np.float64)
    rb = np.array([stat_fn(b[idx]) for idx in boot_idx], dtype=np.float64)
    rr = ra / rb
    lo, hi = np.percentile(rr, [2.5, 97.5])
    return {
        "val_a": va,
        "val_b": vb,
        "ratio": float(ratio),
        "ci95": [float(lo), float(hi)],
    }


def summarize_abba(raw: dict) -> dict:
    n_conv = raw["n_conv"]
    pf_len = raw["prefill_len"]
    gen_len = raw["gen_len"]
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n_conv, size=(BOOT_N, n_conv))

    arms = ["T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"]
    pf_tps = {}
    dec_tps = {}
    pf_ms = {}
    dec_ms_tok = {}
    arm_stats = {}

    for arm in arms:
        recs = raw["arms"][arm]
        p_us = np.array([r["pf_us"] for r in recs], dtype=np.float64)
        d_us = np.array([r["dec_us"] for r in recs], dtype=np.float64)
        st1 = np.array([r["stop1_rate"] for r in recs], dtype=np.float64)
        ps = np.array([r["mean_ps"] for r in recs], dtype=np.float64)

        pt = pf_len / (p_us * 1e-6)
        dt = gen_len / (d_us * 1e-6)
        pf_tps[arm] = pt
        dec_tps[arm] = dt
        pf_ms[arm] = p_us * 1e-3
        dec_ms_tok[arm] = (d_us * 1e-3) / gen_len

        arm_stats[arm] = {
            "prefill_p05_tok_s": float(np.percentile(pt, 5)),
            "prefill_p50_tok_s": float(np.percentile(pt, 50)),
            "prefill_mean_tok_s": float(np.mean(pt)),
            "prefill_mean_ms": float(np.mean(pf_ms[arm])),
            "decode_p05_tok_s": float(np.percentile(dt, 5)),
            "decode_p50_tok_s": float(np.percentile(dt, 50)),
            "decode_mean_tok_s": float(np.mean(dt)),
            "decode_mean_ms_per_tok": float(np.mean(dec_ms_tok[arm])),
            "decode_p95_ms_per_tok": float(np.percentile(dec_ms_tok[arm], 95)),
            "stop1_rate_mean": float(np.mean(st1)),
            "stop1_rate_std": float(np.std(st1)),
            "mean_ps_rows": float(np.mean(ps)),
        }

    p05_fn = lambda x: float(np.percentile(x, 5))
    mean_fn = lambda x: float(np.mean(x))

    comps = {
        "Dyn08B_vs_Tstd_prefill_p05": paired_ratio_ci(pf_tps["R8-K2-Dyn08B"], pf_tps["T_std_eq_match"], p05_fn, boot_idx),
        "Dyn08B_vs_Tstd_decode_p05": paired_ratio_ci(dec_tps["R8-K2-Dyn08B"], dec_tps["T_std_eq_match"], p05_fn, boot_idx),
        "Dyn08B_vs_Tstd_decode_mean": paired_ratio_ci(dec_tps["R8-K2-Dyn08B"], dec_tps["T_std_eq_match"], mean_fn, boot_idx),
        "Dyn08B_vs_Fixed2_decode_p05": paired_ratio_ci(dec_tps["R8-K2-Dyn08B"], dec_tps["R8-K2-Fixed2"], p05_fn, boot_idx),
        "Dyn08B_vs_Fixed2_decode_mean": paired_ratio_ci(dec_tps["R8-K2-Dyn08B"], dec_tps["R8-K2-Fixed2"], mean_fn, boot_idx),
        "Fixed2_vs_Tstd_prefill_p05": paired_ratio_ci(pf_tps["R8-K2-Fixed2"], pf_tps["T_std_eq_match"], p05_fn, boot_idx),
        "Fixed2_vs_Tstd_decode_p05": paired_ratio_ci(dec_tps["R8-K2-Fixed2"], dec_tps["T_std_eq_match"], p05_fn, boot_idx),
    }
    return {"n_conv": n_conv, "prefill_len": pf_len, "gen_len": gen_len, "arms": arm_stats, "comparisons": comps}


def summarize_long(raw: dict) -> dict:
    n_conv = raw["n_conv"]
    rng = np.random.default_rng(BOOT_SEED + 1)
    boot_idx = rng.integers(0, n_conv, size=(BOOT_N, n_conv))
    arms = ["T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"]
    out = {"n_conv": n_conv, "prefill_len": raw["prefill_len"], "gen_len": raw["gen_len"], "modes": {}}

    for mode in ["free_gen", "fixed_seq"]:
        m_arms = {}
        wp05 = {}
        mtps = {}
        for arm in arms:
            recs = raw["modes"][mode][arm]
            w05 = np.array([r["win_p05_tok_s"] for r in recs], dtype=np.float64)
            w50 = np.array([r["win_p50_tok_s"] for r in recs], dtype=np.float64)
            mt = np.array([r["mean_tok_s"] for r in recs], dtype=np.float64)
            mg = np.array([r["max_gap_ms"] for r in recs], dtype=np.float64)
            st1 = np.array([r["stop1_rate"] for r in recs], dtype=np.float64)
            ps = np.array([r["mean_ps"] for r in recs], dtype=np.float64)
            nw = int(sum(r["n_windows"] for r in recs))
            zw = int(sum(r["zero_windows"] for r in recs))
            wp05[arm] = w05
            mtps[arm] = mt
            m_arms[arm] = {
                "win_p05_mean_tok_s": float(np.mean(w05)),
                "win_p05_worst_conv_tok_s": float(np.min(w05)),
                "win_p50_mean_tok_s": float(np.mean(w50)),
                "mean_tok_s": float(np.mean(mt)),
                "mean_ms_per_tok": float(1000.0 / np.mean(mt)),
                "max_gap_ms_worst": float(np.max(mg)),
                "max_gap_ms_mean": float(np.mean(mg)),
                "total_windows": nw,
                "zero_windows": zw,
                "stop1_rate_mean": float(np.mean(st1)),
                "mean_ps_rows": float(np.mean(ps)),
            }
        mean_fn = lambda x: float(np.mean(x))
        comps = {
            "Dyn08B_vs_Tstd_win_p05": paired_ratio_ci(wp05["R8-K2-Dyn08B"], wp05["T_std_eq_match"], mean_fn, boot_idx),
            "Dyn08B_vs_Fixed2_win_p05": paired_ratio_ci(wp05["R8-K2-Dyn08B"], wp05["R8-K2-Fixed2"], mean_fn, boot_idx),
            "Fixed2_vs_Tstd_win_p05": paired_ratio_ci(wp05["R8-K2-Fixed2"], wp05["T_std_eq_match"], mean_fn, boot_idx),
        }
        out["modes"][mode] = {"arms": m_arms, "comparisons": comps}
    return out


def build_prompts_and_fixed(cfg: dict, n_abba: int, n_long: int, pf_len: int = 512, long_gen: int = 4000):
    dev_u16 = np.fromfile(DIR_068 / "ranked" / "dev.u16", dtype=np.uint16)
    dev_idx = np.fromfile(DIR_068 / "ranked" / "dev.idx", dtype=np.int32)

    abba_arts = cfg["bench_100_articles"][:n_abba]
    abba_prompts = []
    for aid in abba_arts:
        s0 = int(dev_idx[aid])
        pr = np.empty(pf_len, dtype=np.int32)
        pr[0] = 0
        pr[1:] = dev_u16[s0:s0 + pf_len - 1].astype(np.int32)
        abba_prompts.append(pr)

    long_arts = cfg["bench_10_long_articles"][:n_long]
    long_prompts = []
    long_fixed = []
    n_total = len(dev_u16)
    for aid in long_arts:
        s0 = int(dev_idx[aid])
        pr = np.empty(pf_len, dtype=np.int32)
        pr[0] = 0
        pr[1:] = dev_u16[s0:s0 + pf_len - 1].astype(np.int32)
        long_prompts.append(pr)
        # Fixed sequence of length long_gen starting right after prefill (wrapping safely inside dev_u16 if needed)
        fx = np.empty(long_gen, dtype=np.int32)
        start = s0 + pf_len - 1
        for i in range(long_gen):
            fx[i] = int(dev_u16[(start + i) % n_total])
        long_fixed.append(fx)

    return np.stack(abba_prompts, axis=0), np.stack(long_prompts, axis=0), np.stack(long_fixed, axis=0)


def write_result_md(summary: dict):
    s0 = summary["step0"]
    hyg_b = summary["hygiene_before"]
    hyg_a = summary["hygiene_after"]
    ab = summary["abba_100"]
    lg_f = summary["long_4000"]["modes"]["free_gen"]
    lg_x = summary["long_4000"]["modes"]["fixed_seq"]
    cfg = summary["config"]
    verdict = summary["verdict"]

    bpb_map = {
        "T_std_eq_match": cfg["tstd_eq_match_bpb"],
        "R8-K2-Fixed2": cfg["r8k2_fixed2_bpb"],
        "R8-K2-Dyn08B": cfg["r8k2_dyn08b_5fold_bpb"],
    }

    lines = [
        f"# 085 関門 3：local-gpu-host Tesla P40 単一会話 C++20/CUDA 実推論速度計測（`v3_p40_gate3_speed_085`）【測 {summary['date']}】",
        "",
        f"- **総合判定**: **`{verdict['status']}`**（同品質以上: `{verdict['quality_ok']}`, 出力 `p05` 比 >= 1.10: `{verdict['decode_p05_ok']}`, 入力 `p05` 比 >= 1.00: `{verdict['prefill_p05_ok']}`）",
        f"- **計測環境**: local-gpu-host Tesla P40 (`CUDA_VISIBLE_DEVICES=1` 排他・常駐・`B=1`・思考 0・`nvcc -std=c++20 -O3 -arch=sm_61`, Cooperative Launch 60 blocks × 128 threads = 1 起動/トークン)",
        f"- **衛生・制約**: Colab CCU `0.00 CCU` / `sealed_test` 接触 `false` / `load1`: 開始前 `{hyg_b['load1']:.2f}`・終了後 `{hyg_a['load1']:.2f}` / GPU 1 温度 `{hyg_b['gpus'][1]['temp_c']}°C → {hyg_a['gpus'][1]['temp_c']}°C` / SM クロック `{hyg_b['gpus'][1]['sm_clock']} → {hyg_a['gpus'][1]['sm_clock']}`",
        "",
        "## 1. STEP 0：厳密一致ゲート ＆ 整数 CDF 算術復号（3 記事・512 語 Prefill ＋ 64 語自己回帰自由生成）【測 " + summary["date"] + "】",
        "",
        "| 腕 | 全 logits 最大絶対差 | 境界一致率 | 停止経路一致率 | 自由生成 ID 一致率 | 整数 CDF 算術復号（3 記事全バイト） | 判定 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm in ["T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"]:
        a0 = s0["arms"][arm]
        ac = s0["arithmetic_codec"][arm]
        bm = a0.get("boundary_match", "—")
        sm = a0.get("stop_route_match", "—")
        lines.append(
            f"| `{arm}` | `{a0['max_logits_diff']:.3e}` | {bm} | {sm} | {a0['gen_id_match']} ({a0['gen_id_match_pct']:.1f}%) | "
            f"{ac['exact_articles']}/{ac['n_articles']} 記事・{ac['exact_tokens']}/{ac['total_tokens']} 語 ({ac['byte_exact_pct']:.1f}%) | **PASS** |"
        )
    ff = s0["fast_vs_full_prefill"]
    lines.append(f"\n- **記憶分離 Prefill 最適化 vs フル Prefill 一致**: 最大差 `{ff['fast_vs_full_max_diff']:.3e}`, ID 不一致 `{ff['fast_vs_full_id_mismatch']}` → **PASS**")

    lines += [
        "",
        "## 2. 外時計 ABBA / BAAB 実測（100 会話 × 512 語 Prefill ＋ 128 語自由生成）【測 " + summary["date"] + "】",
        "",
        "| 腕 | 品質 (dev bpb) | 入力 `p05` (tok/s) | 入力 `p50` (tok/s) | 入力平均 (ms) | 出力 `p05` (tok/s) | 出力 `p50` (tok/s) | 出力平均 (ms/語) | 実測 1 周停止率 | 実訪問行数 `P+S` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ["T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"]:
        st = ab["arms"][arm]
        s1_str = f"{100.0 * st['stop1_rate_mean']:.2f}%" if arm != "T_std_eq_match" else "—"
        ps_str = f"{st['mean_ps_rows']:.2f}" if arm != "T_std_eq_match" else "—"
        lines.append(
            f"| `{arm}` | {bpb_map[arm]:.6f} | **{st['prefill_p05_tok_s']:.1f}** | {st['prefill_p50_tok_s']:.1f} | {st['prefill_mean_ms']:.3f} | "
            f"**{st['decode_p05_tok_s']:.1f}** | {st['decode_p50_tok_s']:.1f} | {st['decode_mean_ms_per_tok']:.3f} | {s1_str} | {ps_str} |"
        )

    c_pf = ab["comparisons"]["Dyn08B_vs_Tstd_prefill_p05"]
    c_dc = ab["comparisons"]["Dyn08B_vs_Tstd_decode_p05"]
    c_dy = ab["comparisons"]["Dyn08B_vs_Fixed2_decode_p05"]
    c_f2 = ab["comparisons"]["Fixed2_vs_Tstd_decode_p05"]
    lines += [
        "",
        "### 会話単位 2,000 回対応付きブートストラップ 95% CI（100 会話 ABBA / BAAB）",
        "",
        f"- **`R8-K2-Dyn08B` vs `T_std_eq_match`（関門 3 主比較）**:",
        f"  - 品質：`1.860071` vs `1.869543 bpb`（**`+0.51%` 優位**、単一固定価格 $\\lambda={cfg['lambda_08b']:.4e}$ で `1.860064 bpb`）",
        f"  - 入力 `p05` 比：**`{c_pf['ratio']:.4f}x`** 95% CI `[{c_pf['ci95'][0]:.4f}, {c_pf['ci95'][1]:.4f}]`（基準 `>= 1.00`）",
        f"  - 出力 `p05` 比：**`{c_dc['ratio']:.4f}x`** 95% CI `[{c_dc['ci95'][0]:.4f}, {c_dc['ci95'][1]:.4f}]`（基準 `>= 1.10`）",
        f"- **`R8-K2-Dyn08B` vs `R8-K2-Fixed2`（動的停止単独の実時間加速率）**:",
        f"  - 出力 `p05` 比：**`{c_dy['ratio']:.4f}x`** 95% CI `[{c_dy['ci95'][0]:.4f}, {c_dy['ci95'][1]:.4f}]`",
        f"- **`R8-K2-Fixed2` vs `T_std_eq_match`**:",
        f"  - 出力 `p05` 比：**`{c_f2['ratio']:.4f}x`** 95% CI `[{c_f2['ci95'][0]:.4f}, {c_f2['ci95'][1]:.4f}]`",
    ]

    lines += [
        "",
        "## 3. 長文出力（最大 4,000 語・512 語ウィンドウリセット共通方針 × 10 会話・1 秒窓 10 ms 刻み）【測 " + summary["date"] + "】",
        "",
        "### 3.1 自由生成（10 会話 × 4,000 語）",
        "",
        "| 腕 | 1 秒窓 `p05` 平均 (tok/s) | 最悪会話 `p05` (tok/s) | 平均 (tok/s) | 平均 (ms/語) | 最大空白 (ms) | 無出力窓 | 実測 1 周停止率 | 実訪問 `P+S` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ["T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"]:
        st = lg_f["arms"][arm]
        s1_str = f"{100.0 * st['stop1_rate_mean']:.2f}%" if arm != "T_std_eq_match" else "—"
        ps_str = f"{st['mean_ps_rows']:.2f}" if arm != "T_std_eq_match" else "—"
        lines.append(
            f"| `{arm}` | **{st['win_p05_mean_tok_s']:.1f}** | {st['win_p05_worst_conv_tok_s']:.1f} | {st['mean_tok_s']:.1f} | "
            f"{st['mean_ms_per_tok']:.3f} | {st['max_gap_ms_worst']:.3f} | {st['zero_windows']}/{st['total_windows']} | {s1_str} | {ps_str} |"
        )
    lf_dc = lg_f["comparisons"]["Dyn08B_vs_Tstd_win_p05"]
    lf_dy = lg_f["comparisons"]["Dyn08B_vs_Fixed2_win_p05"]
    lines += [
        f"- 自由生成 1 秒窓 `p05` 比（`Dyn08B / T_std`）：**`{lf_dc['ratio']:.4f}x`** 95% CI `[{lf_dc['ci95'][0]:.4f}, {lf_dc['ci95'][1]:.4f}]`",
        f"- 自由生成 1 秒窓 `p05` 比（`Dyn08B / Fixed2` 動的停止単独）：**`{lf_dy['ratio']:.4f}x`** 95% CI `[{lf_dy['ci95'][0]:.4f}, {lf_dy['ci95'][1]:.4f}]`",
        "",
        "### 3.2 固定列（教師強制・10 会話 × 4,000 語）",
        "",
        "| 腕 | 1 秒窓 `p05` 平均 (tok/s) | 最悪会話 `p05` (tok/s) | 平均 (tok/s) | 平均 (ms/語) | 最大空白 (ms) | 無出力窓 | 実測 1 周停止率 | 実訪問 `P+S` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ["T_std_eq_match", "R8-K2-Fixed2", "R8-K2-Dyn08B"]:
        st = lg_x["arms"][arm]
        s1_str = f"{100.0 * st['stop1_rate_mean']:.2f}%" if arm != "T_std_eq_match" else "—"
        ps_str = f"{st['mean_ps_rows']:.2f}" if arm != "T_std_eq_match" else "—"
        lines.append(
            f"| `{arm}` | **{st['win_p05_mean_tok_s']:.1f}** | {st['win_p05_worst_conv_tok_s']:.1f} | {st['mean_tok_s']:.1f} | "
            f"{st['mean_ms_per_tok']:.3f} | {st['max_gap_ms_worst']:.3f} | {st['zero_windows']}/{st['total_windows']} | {s1_str} | {ps_str} |"
        )
    lx_dc = lg_x["comparisons"]["Dyn08B_vs_Tstd_win_p05"]
    lx_dy = lg_x["comparisons"]["Dyn08B_vs_Fixed2_win_p05"]
    lines += [
        f"- 固定列 1 秒窓 `p05` 比（`Dyn08B / T_std`）：**`{lx_dc['ratio']:.4f}x`** 95% CI `[{lx_dc['ci95'][0]:.4f}, {lx_dc['ci95'][1]:.4f}]`",
        f"- 固定列 1 秒窓 `p05` 比（`Dyn08B / Fixed2` 動的停止単独）：**`{lx_dy['ratio']:.4f}x`** 95% CI `[{lx_dy['ci95'][0]:.4f}, {lx_dy['ci95'][1]:.4f}]`",
        "",
        f"## 4. 関門 3 判定：**`{verdict['status']}`**",
    ]
    with open(WORKDIR / "RESULT.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], default="full")
    ap.add_argument("--gpu", default="1")
    args = ap.parse_args()

    with open(WORKDIR / "config_085.json") as f:
        cfg = json.load(f)
    lam = float(cfg["lambda_08b"])
    engine = str(WORKDIR / "engine_gate3_085")
    w_ts = str(WORKDIR / "tstd_s67.bin")
    w_r8 = str(WORKDIR / "r8k2_s67.bin")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

    if args.mode == "replay":
        print("[REPLAY-085] Running shortened 20-conv ABBA/BAAB verification on GPU", args.gpu)
        abba_p, _, _ = build_prompts_and_fixed(cfg, n_abba=20, n_long=1)
        with tempfile.TemporaryDirectory(prefix="replay_085_") as td:
            tdp = Path(td)
            pr_bin = tdp / "abba_prompts.i32"
            out_j = tdp / "abba_replay.json"
            abba_p.tofile(pr_bin)
            subprocess.run(
                [engine, "--bench-abba", w_ts, w_r8, f"{lam:.12e}", str(pr_bin), "20", "512", "128", str(out_j)],
                env=env, check=True
            )
            with open(out_j) as f:
                raw = json.load(f)
        rep = summarize_abba(raw)
        c_pf = rep["comparisons"]["Dyn08B_vs_Tstd_prefill_p05"]
        c_dc = rep["comparisons"]["Dyn08B_vs_Tstd_decode_p05"]
        c_dy = rep["comparisons"]["Dyn08B_vs_Fixed2_decode_p05"]
        c_dym = rep["comparisons"]["Dyn08B_vs_Fixed2_decode_mean"]
        print(f"[REPLAY-085] Prefill p05 ratio (Dyn08B/T_std): {c_pf['ratio']:.4f}x {c_pf['ci95']}")
        print(f"[REPLAY-085] Decode  p05 ratio (Dyn08B/T_std): {c_dc['ratio']:.4f}x {c_dc['ci95']}")
        print(f"[REPLAY-085] Decode  p05 ratio (Dyn08B/Fix2) : {c_dy['ratio']:.4f}x {c_dy['ci95']}")
        print(f"[REPLAY-085] Decode mean ratio (Dyn08B/Fix2) : {c_dym['ratio']:.4f}x {c_dym['ci95']}")
        ok = (c_pf["ratio"] >= 1.00) and (c_dc["ratio"] >= 1.10) and (c_dym["ratio"] > 1.01)
        if not ok:
            print("[REPLAY-085] FAILED directional check!", file=sys.stderr)
            sys.exit(1)
        print("[REPLAY-085] PASS (same direction & Gate 3 criteria confirmed)")
        return

    # Full Gate 3 benchmark
    with open(WORKDIR / "step0_report_085.json") as f:
        step0 = json.load(f)
    assert step0["all_pass"], "STEP 0 must pass before Gate 3 benchmark!"

    hyg_before = wait_quiet(max_wait_s=120)
    print(f"[BENCH-085] Hygiene before: load1={hyg_before['load1']:.2f}, GPU1={hyg_before['gpus'][1]}")

    abba_p, long_p, long_fx = build_prompts_and_fixed(cfg, n_abba=100, n_long=10, pf_len=512, long_gen=4000)

    with tempfile.TemporaryDirectory(prefix="bench_085_") as td:
        tdp = Path(td)
        abba_bin = tdp / "abba_prompts.i32"
        abba_json = tdp / "abba_raw.json"
        abba_p.tofile(abba_bin)

        print("[BENCH-085] Running 100-conv x (512 prefill + 128 gen) ABBA/BAAB on GPU", args.gpu)
        t0 = time.time()
        subprocess.run(
            [engine, "--bench-abba", w_ts, w_r8, f"{lam:.12e}", str(abba_bin), "100", "512", "128", str(abba_json)],
            env=env, check=True
        )
        print(f"[BENCH-085] 100-conv ABBA done in {time.time() - t0:.1f}s")

        long_p_bin = tdp / "long_prompts.i32"
        long_fx_bin = tdp / "long_fixed.i32"
        long_json = tdp / "long_raw.json"
        long_p.tofile(long_p_bin)
        long_fx.tofile(long_fx_bin)

        print("[BENCH-085] Running 10-conv x 4,000-tok long gen (free + fixed, 1s/10ms windows) on GPU", args.gpu)
        t1 = time.time()
        subprocess.run(
            [engine, "--bench-long", w_ts, w_r8, f"{lam:.12e}", str(long_p_bin), str(long_fx_bin), "10", "512", "4000", str(long_json)],
            env=env, check=True
        )
        print(f"[BENCH-085] 10-conv x 4000-tok long gen done in {time.time() - t1:.1f}s")

        with open(abba_json) as f:
            raw_abba = json.load(f)
        with open(long_json) as f:
            raw_long = json.load(f)

    hyg_after = get_hygiene_snapshot()
    print(f"[BENCH-085] Hygiene after : load1={hyg_after['load1']:.2f}, GPU1={hyg_after['gpus'][1]}")

    sum_abba = summarize_abba(raw_abba)
    sum_long = summarize_long(raw_long)

    # Gate 3 Verdict
    quality_ok = bool(cfg["r8k2_dyn08b_5fold_bpb"] <= cfg["tstd_eq_match_bpb"])
    pf_ratio = sum_abba["comparisons"]["Dyn08B_vs_Tstd_prefill_p05"]["ratio"]
    pf_ci_lo = sum_abba["comparisons"]["Dyn08B_vs_Tstd_prefill_p05"]["ci95"][0]
    dc_ratio = sum_abba["comparisons"]["Dyn08B_vs_Tstd_decode_p05"]["ratio"]
    dc_ci_lo = sum_abba["comparisons"]["Dyn08B_vs_Tstd_decode_p05"]["ci95"][0]
    lg_ratio = sum_long["modes"]["free_gen"]["comparisons"]["Dyn08B_vs_Tstd_win_p05"]["ratio"]
    lg_ci_lo = sum_long["modes"]["free_gen"]["comparisons"]["Dyn08B_vs_Tstd_win_p05"]["ci95"][0]

    prefill_p05_ok = bool(pf_ratio >= 1.00 and pf_ci_lo >= 1.00)
    decode_p05_ok = bool(dc_ratio >= 1.10 and dc_ci_lo >= 1.10 and lg_ratio >= 1.10 and lg_ci_lo >= 1.10)
    status = "GATE3_PASS" if (quality_ok and prefill_p05_ok and decode_p05_ok) else "GATE3_FAIL"

    summary = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "experiment": "v3_p40_gate3_speed_085",
        "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=1 exclusive)",
        "colab_ccu": 0.0,
        "sealed_test_touched": False,
        "config": cfg,
        "hygiene_before": hyg_before,
        "hygiene_after": hyg_after,
        "step0": step0,
        "abba_100": sum_abba,
        "long_4000": sum_long,
        "verdict": {
            "status": status,
            "quality_ok": quality_ok,
            "prefill_p05_ok": prefill_p05_ok,
            "decode_p05_ok": decode_p05_ok,
        },
    }

    with open(WORKDIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    write_result_md(summary)
    print(f"[BENCH-085] VERDICT = {status}")
    print(json.dumps({
        "verdict": summary["verdict"],
        "abba_comps": sum_abba["comparisons"],
        "long_free_comps": sum_long["modes"]["free_gen"]["comparisons"],
    }, indent=2))


if __name__ == "__main__":
    main()
