#!/usr/bin/env python3
"""Part 1 (No training, frozen 082 weights):
  1. 2-exit {1,2} vs 4-exit {1,2,3,4} Pareto comparison across 0.6B, 0.8B, 1.0B, 1.2B & fixed-2 actual cost.
     - Both re-calibrated (5-fold doc CV on other 4 folds) and same-price restriction.
     - Fixed 1..4, Fmix, pre-randomized mixture closed-loop run, H0_nop1_hier, coop_direct, coop_cal.
     - Exact depth-wise decomposition of M - F2 = sum_t (ell[t, k_t] - ell[t, 2]) / total_bytes.
     - Direct 4-exit vs 2-exit table on R8-Full: changed positions, actual FLOPs, recovered bits, paired 95% CI.
  2. 0.8 B cross-article same-band swap (1st-loop entropy x history length x cost band) content-dependence check.
  3. Frozen inference intervention: R8-Full with identical boundary sequence but EMA smoothing turned off (gamma=0).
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
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
SELS_082_PT = DIR_082 / "selectors_082.pt"

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_080, DIR_082, WORKDIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import model_r8_082 as m8  # noqa: E402
import model_planbc as mpbc  # noqa: E402

D_MODEL = 256
SEED = 67
BOOT_N = 2000
BOOT_SEED = 20261216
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


def run_extract(arm: str, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str, gpu_id: str = "0"):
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


def run_eval_mj(arm: str, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str, gpu_id: str = "0"):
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


def fmix_allowed(l4: np.ndarray, c_mat: np.ndarray, budget: float, max_exits: int = 4):
    """Best convex combination of fixed exits within allowed set {0..max_exits-1}."""
    x = c_mat[:, :max_exits].sum(axis=0)
    y = l4[:, :max_exits].sum(axis=0)
    pts = [(float(y[i]), i + 1, i + 1, 0.0, float(x[i])) for i in range(max_exits) if x[i] <= budget]
    for i in range(max_exits):
        for j in range(i + 1, max_exits):
            if x[i] <= budget < x[j]:
                w = (budget - x[i]) / (x[j] - x[i])
                pts.append((float((1.0 - w) * y[i] + w * y[j]), i + 1, j + 1, float(w), float(budget)))
    if not pts:
        return None
    best = min(pts, key=lambda t: t[0])
    return best  # (bits, k_lo_1idx, k_hi_1idx, w_hi, flops_total)


def calibrate_5fold_allowed(
    g_hat: np.ndarray,
    c_arm: np.ndarray,
    target_budget_total: float,
    doc_ids: np.ndarray,
    max_exits: int = 4,
    fixed_fold_prices: list[float] | None = None,
):
    """5-fold doc CV calibration restricting allowed exits to {0..max_exits-1} before selection.
    Selector cost c_arm is kept identical (no fake discount).
    If fixed_fold_prices is provided, reuse those fold prices directly (for same-price comparison).
    """
    n_tok = len(doc_ids)
    min_possible = float(c_arm[:, 0].sum())
    if min_possible > target_budget_total:
        return None, {
            "feasible": False,
            "min_possible_flops": min_possible,
            "target_flops": float(target_budget_total),
            "actual_flops": min_possible,
            "flops_ratio": float(min_possible / target_budget_total),
            "within_1pct": False,
            "fold_prices": [],
        }

    g_use = g_hat[:, :max_exits]
    c_use = c_arm[:, :max_exits]
    depths = np.zeros(n_tok, dtype=np.int64)
    prices = []
    for fold in range(5):
        val_mask = (doc_ids % 5) == fold
        tr_mask = ~val_mask
        if fixed_fold_prices is not None:
            price = float(fixed_fold_prices[fold])
        else:
            tr_frac = float(tr_mask.sum()) / float(n_tok)
            tr_budget = target_budget_total * tr_frac
            if float(c_use[tr_mask, 0].sum()) > tr_budget:
                price = 1e9
            else:
                price, _, _ = gates.choose(g_use[tr_mask], c_use[tr_mask], tr_budget, equalize=False)
                price = float(price)
        prices.append(price)
        val_util = g_use[val_mask] - price * c_use[val_mask]
        depths[val_mask] = np.argmax(val_util, axis=1)

    actual_flops = float(c_arm[np.arange(n_tok), depths].sum())
    ratio = actual_flops / target_budget_total
    return depths, {
        "feasible": True,
        "target_flops": float(target_budget_total),
        "actual_flops": actual_flops,
        "flops_ratio": float(ratio),
        "within_1pct": bool(abs(ratio - 1.0) <= 0.01),
        "fold_prices": prices,
    }


def decompose_m_minus_f2(
    depths: np.ndarray,
    dev_l4: np.ndarray,
    c_sel: np.ndarray,
    nb_dev: int,
    B_total: float,
) -> dict:
    """Exact decomposition of M - F2 = sum_t (ell[t, k_t] - ell[t, 2]) / total_bytes by depth k in {1,2,3,4}."""
    f2_ell = dev_l4[:, 1]
    f2_cost = c_sel[:, 1]
    out = {}
    total_delta_bits = 0.0
    total_delta_flops = 0.0
    for k in range(4):
        mk = (depths == k)
        cnt = int(mk.sum())
        delta_bits = float((dev_l4[mk, k] - f2_ell[mk]).sum()) if cnt > 0 else 0.0
        delta_flops = float((c_sel[mk, k] - f2_cost[mk]).sum()) if cnt > 0 else 0.0
        total_delta_bits += delta_bits
        total_delta_flops += delta_flops
        out[f"k{k+1}"] = {
            "count": cnt,
            "frac": float(cnt / len(depths)),
            "delta_bits_vs_f2": delta_bits,          # negative = recovered bits (better than F2)
            "recovered_bits_vs_f2": -delta_bits,     # positive = saved bits relative to F2
            "delta_bpb_vs_f2": float(delta_bits / nb_dev),
            "delta_flops_vs_f2": delta_flops,        # negative = saved FLOPs relative to F2
            "saved_flops_vs_f2": -delta_flops,
            "delta_flops_ratio_B": float(delta_flops / B_total),
        }
    out["total_delta_bits"] = total_delta_bits
    out["total_delta_bpb"] = float(total_delta_bits / nb_dev)
    out["total_delta_flops"] = total_delta_flops
    out["k34_extra_flops"] = float(out["k3"]["delta_flops_vs_f2"] + out["k4"]["delta_flops_vs_f2"])
    out["k34_extra_flops_ratio_B"] = float(out["k34_extra_flops"] / B_total)
    out["k34_recovered_bits"] = float(out["k3"]["recovered_bits_vs_f2"] + out["k4"]["recovered_bits_vs_f2"])
    out["k34_recovered_bpb"] = float(out["k34_recovered_bits"] / nb_dev)
    out["k1_saved_flops"] = float(out["k1"]["saved_flops_vs_f2"])
    out["k1_saved_flops_ratio_B"] = float(out["k1_saved_flops"] / B_total)
    out["k1_cost_bits"] = float(out["k1"]["delta_bits_vs_f2"])
    return out


def match_same_band_08b(
    ent: np.ndarray,
    hist_len: np.ndarray,
    cost_delta: np.ndarray,
    doc_ids: np.ndarray,
) -> np.ndarray:
    """Cross-article same-band swap matching on:
      - 1st-loop entropy decile (10 bands)
      - exact history length (w_rows)
      - cost band (decile of c[t, 1] - c[t, 0], or exact rounded cost band)
      - different articles (doc_ids[i] != doc_ids[j])
    """
    ent_edges = np.quantile(ent, np.arange(1, 10) / 10.0)
    cost_edges = np.quantile(cost_delta, np.arange(1, 10) / 10.0)
    e_bin = np.searchsorted(ent_edges, ent)
    c_bin = np.searchsorted(cost_edges, cost_delta)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for i, key in enumerate(zip(e_bin.tolist(), hist_len.tolist(), c_bin.tolist())):
        groups.setdefault(key, []).append(i)
    pairs = []
    for grp in groups.values():
        ids = sorted(grp, key=lambda idx: ent[idx])
        while len(ids) > 1:
            i = ids.pop()
            for p in range(len(ids) - 1, -1, -1):
                if doc_ids[ids[p]] != doc_ids[i]:
                    pairs.append((i, ids.pop(p)))
                    break
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def paired_diff_ci(art_a: np.ndarray, art_b: np.ndarray, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray) -> dict:
    """Compare a vs b (positive rel_gain_pct means a has LOWER bpb than b, i.e., a beats b)."""
    bpb_a = float(art_a.sum() / nb_dev)
    bpb_b = float(art_b.sum() / nb_dev)
    diff_bits = float(art_b.sum() - art_a.sum())  # positive = a recovers bits over b
    diff_bpb = bpb_b - bpb_a
    rel_pct = 100.0 * (bpb_b - bpb_a) / bpb_b
    ba = art_a[boot_idx].sum(axis=1) / boot_bytes
    bb = art_b[boot_idx].sum(axis=1) / boot_bytes
    br = 100.0 * (bb - ba) / bb
    bd = bb - ba
    r_lo, r_hi = np.percentile(br, [2.5, 97.5])
    d_lo, d_hi = np.percentile(bd, [2.5, 97.5])
    return {
        "bpb_a": bpb_a,
        "bpb_b": bpb_b,
        "recovered_bits": diff_bits,
        "bpb_gain": float(diff_bpb),
        "bpb_gain_ci95": [float(d_lo), float(d_hi)],
        "rel_gain_pct": float(rel_pct),
        "rel_gain_ci95_pct": [float(r_lo), float(r_hi)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", default=str(WORKDIR / "part1_audit_083.json"))
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    saved_sels = torch.load(SELS_082_PT, weights_only=True, map_location="cpu")

    tmp_dir = Path(tempfile.mkdtemp(prefix="r8_part1_083_"))
    try:
        # 1) Exact B = R3 fixed-2 total FLOPs on dev
        net_r3 = mpbc.R3().float().eval()
        net_r3.load_state_dict(torch.load(MODEL_R3_PT, weights_only=True, map_location="cpu"), strict=True)
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        r3_dev_pfx = p73.run_extract("r3", w_r3, pe_r3, "dev", tmp_dir)
        _, _, _, _, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)
        c_r3_fixed = p73.cost_exact("r3", r3_lens, 0, 0, 0)
        B_total = float(c_r3_fixed[:, 1].sum())
        print(f"[PART1] B_total (R3 fixed-2) = {B_total:,.0f} FLOPs ({B_total / n_dev:,.2f}/pos)", flush=True)

        arms_out = {}
        r8_full_store = {}  # for direct 4-exit vs 2-exit table & EMA-off intervention

        for arm in ("r8_base", "r8_full"):
            pt_path = DIR_082 / f"model_{arm}_s8192_seed{SEED}.pt"
            w_bin, pe_bin = export_r8_weights(pt_path, tmp_dir, arm)
            dev_l4, dev_h1, dev_sc, dev_ent, dev_rows, dev_cls, dev_spred = run_extract(
                arm, w_bin, pe_bin, "dev", n_dev, tmp_dir, arm, gpu_id=args.gpu
            )
            w_rows, p_rows, s_rows = dev_rows[:, 0], dev_rows[:, 1], dev_rows[:, 2]
            c_fixed = m8.cost_r8(w_rows, p_rows, s_rows, stopper_mode="none")
            c_coop1 = m8.cost_r8(w_rows, p_rows, s_rows, stopper_mode="coop1")
            c_h0 = m8.cost_r8(w_rows, p_rows, s_rows, stopper_mode="h0")

            fixed_loops = []
            for k in range(4):
                fixed_loops.append({
                    "k": k + 1,
                    "bpb": float(dev_l4[:, k].sum() / nb_dev),
                    "flops_total": float(c_fixed[:, k].sum()),
                    "flops_ratio_B": float(c_fixed[:, k].sum() / B_total),
                })
            f2_actual_flops = float(c_fixed[:, 1].sum())
            print(f"\n[PART1-{arm}] Fixed loops: " + " | ".join(
                f"k={x['k']}:{x['bpb']:.6f} ({x['flops_ratio_B']:.4f}B)" for x in fixed_loops
            ), flush=True)

            # Build frozen selector score tables from 082
            sel_tables = {}
            if arm == "r8_full":
                sel_tables["coop_direct"] = (dev_spred.astype(np.float64), c_coop1)
                cal_params = saved_sels["r8_full__coop_cal"]
                sel_tables["coop_cal"] = (e78.apply_affine_calibration(dev_spred, cal_params), c_coop1)
            mlp = p73.SelectorMLP(H0_SPEC["in_dim"], H0_SPEC["hidden"])
            mlp.load_state_dict(saved_sels[f"{arm}__H0_nop1_hier"])
            mlp.eval()
            x_dev_h0 = np.concatenate([dev_h1, dev_sc[:, H0_SPEC["sc_cols"]]], axis=1).astype(np.float32, copy=False)
            g_h0 = p73.infer_gains(mlp, x_dev_h0).astype(np.float64)
            del x_dev_h0
            sel_tables["H0_nop1_hier"] = (g_h0, c_h0)

            budget_grid = {
                "0.6B": 0.6 * B_total,
                "0.8B": 0.8 * B_total,
                "1.0B": 1.0 * B_total,
                "1.2B": 1.2 * B_total,
                "fixed2_actual": f2_actual_flops,
            }

            # Evaluate Fmix & pre-randomized mixture closed-loop run at each budget
            budgets_meta = {}
            for bk, tb in budget_grid.items():
                fm4 = fmix_allowed(dev_l4, c_fixed, tb, max_exits=4)
                fm2 = fmix_allowed(dev_l4, c_fixed, tb, max_exits=2)
                bm = {
                    "target_flops": float(tb),
                    "target_ratio_B": float(tb / B_total),
                }
                for tag_m, fm in [("exit4", fm4), ("exit2", fm2)]:
                    if fm is None:
                        bm[f"fmix_{tag_m}"] = {"feasible": False}
                        bm[f"rand_mix_{tag_m}"] = {"feasible": False}
                    else:
                        bits_fm, k_lo, k_hi, w_hi, fl_fm = fm
                        bm[f"fmix_{tag_m}"] = {
                            "feasible": True,
                            "bpb": float(bits_fm / nb_dev),
                            "k_lo": int(k_lo),
                            "k_hi": int(k_hi),
                            "w_hi": float(w_hi),
                            "flops_total": float(fl_fm),
                            "flops_ratio_B": float(fl_fm / B_total),
                        }
                        # Pre-randomized mixture closed-loop run
                        rng_rm = np.random.default_rng(8300 + (0 if arm == "r8_base" else 100) + len(bm) + (4 if tag_m == "exit4" else 2))
                        u_rm = rng_rm.random(n_dev)
                        d_rm = np.where(u_rm < w_hi, k_hi - 1, k_lo - 1).astype(np.int64)
                        M_rm, J_rm = run_eval_mj(arm, w_bin, pe_bin, d_rm, tmp_dir, f"rm_{arm}_{bk}_{tag_m}", gpu_id=args.gpu)
                        act_fl_rm = float(c_fixed[np.arange(n_dev), d_rm].sum())
                        bm[f"rand_mix_{tag_m}"] = {
                            "feasible": True,
                            "M_bpb": float(M_rm.sum() / nb_dev),
                            "actual_flops": act_fl_rm,
                            "flops_ratio_B": float(act_fl_rm / B_total),
                            "flops_ratio_target": float(act_fl_rm / tb),
                            "max_abs_J_minus_F2": float(np.abs(J_rm - dev_l4[:, 1]).max()),
                        }
                budgets_meta[bk] = bm

            # 0.8 B same-band swap pairs (entropy x history length x cost delta)
            pairs_08b_coop = match_same_band_08b(dev_ent, w_rows, c_coop1[:, 1] - c_coop1[:, 0], dev_doc_ids)
            pairs_08b_h0 = match_same_band_08b(dev_ent, w_rows, c_h0[:, 1] - c_h0[:, 0], dev_doc_ids)

            selectors_out = {}
            for sname, (g_dev, c_sel) in sel_tables.items():
                sel_res = {}
                for bk, tb in budget_grid.items():
                    # (A) 4-exit {1,2,3,4}
                    d4, cal4 = calibrate_5fold_allowed(g_dev, c_sel, tb, dev_doc_ids, max_exits=4)
                    # (B) 2-exit {1,2} re-calibrated
                    d2, cal2 = calibrate_5fold_allowed(g_dev, c_sel, tb, dev_doc_ids, max_exits=2)
                    # (C) 2-exit {1,2} with SAME fold prices as 4-exit
                    if cal4["feasible"]:
                        d2_sp, cal2_sp = calibrate_5fold_allowed(
                            g_dev, c_sel, tb, dev_doc_ids, max_exits=2, fixed_fold_prices=cal4["fold_prices"]
                        )
                    else:
                        d2_sp, cal2_sp = None, {"feasible": False}

                    entry = {}
                    art_store_local = {}
                    d_store_local = {}
                    for mode_name, d_arr, cal_d in [
                        ("exit4", d4, cal4),
                        ("exit2_recal", d2, cal2),
                        ("exit2_same_price", d2_sp, cal2_sp),
                    ]:
                        if not cal_d.get("feasible", False) or d_arr is None:
                            entry[mode_name] = {"feasible": False, "calibration": cal_d}
                            continue
                        M_pos, J_pos = run_eval_mj(arm, w_bin, pe_bin, d_arr, tmp_dir, f"{arm}_{sname}_{bk}_{mode_name}", gpu_id=args.gpu)
                        I_pos = dev_l4[np.arange(n_dev), d_arr]
                        max_mi = float(np.abs(M_pos - I_pos).max())
                        max_jf = float(np.abs(J_pos - dev_l4[:, 1]).max())
                        assert max_mi < 1e-5 and max_jf < 1e-5, f"MemSep violation: {max_mi}, {max_jf}"

                        art_M = p73.article_sums(M_pos, dev_offsets)
                        art_store_local[mode_name] = art_M
                        d_store_local[mode_name] = d_arr
                        decomp = decompose_m_minus_f2(d_arr, dev_l4, c_sel, nb_dev, B_total)
                        # Verify exact decomposition identity
                        m_bpb = float(M_pos.sum() / nb_dev)
                        f2_bpb = float(dev_l4[:, 1].sum() / nb_dev)
                        assert abs((m_bpb - f2_bpb) - decomp["total_delta_bpb"]) < 1e-9

                        # Compare vs own Fmix (matching exit4/exit2)
                        fm_key = "fmix_exit4" if mode_name == "exit4" else "fmix_exit2"
                        fm_info = budgets_meta[bk][fm_key]
                        vs_fmix = None
                        if fm_info.get("feasible", False):
                            fmix_pos = (1.0 - fm_info["w_hi"]) * dev_l4[:, fm_info["k_lo"] - 1] + fm_info["w_hi"] * dev_l4[:, fm_info["k_hi"] - 1]
                            art_fm = p73.article_sums(fmix_pos, dev_offsets)
                            vs_fmix = paired_diff_ci(art_M, art_fm, nb_dev, boot_idx, boot_bytes)

                        # 0.8B same-band swap test
                        swap_08b = None
                        if bk == "0.8B" and mode_name in ("exit4", "exit2_recal"):
                            pr = pairs_08b_h0 if sname == "H0_nop1_hier" else pairs_08b_coop
                            sw_d = d_arr.copy()
                            pi, pj = pr[:, 0], pr[:, 1]
                            sw_d[pi] = d_arr[pj]
                            sw_d[pj] = d_arr[pi]
                            M_sw, _ = run_eval_mj(arm, w_bin, pe_bin, sw_d, tmp_dir, f"sw08_{arm}_{sname}_{mode_name}", gpu_id=args.gpu)
                            art_sw = p73.article_sums(M_sw, dev_offsets)
                            sw_ci = paired_diff_ci(art_M, art_sw, nb_dev, boot_idx, boot_bytes)
                            swap_08b = {
                                "n_pairs": int(len(pr)),
                                "n_swapped_positions": int(2 * len(pr)),
                                "n_changed_decisions": int((sw_d != d_arr).sum()),
                                "M_orig_bpb": m_bpb,
                                "M_swap_bpb": float(M_sw.sum() / nb_dev),
                                "swap_degradation_bits": float(M_sw.sum() - M_pos.sum()),
                                "swap_degradation_bpb": float((M_sw.sum() - M_pos.sum()) / nb_dev),
                                "orig_vs_swap_ci": sw_ci,
                            }

                        counts = np.bincount(d_arr, minlength=4)
                        entry[mode_name] = {
                            "feasible": True,
                            "M_bpb": m_bpb,
                            "F2_bpb": f2_bpb,
                            "M_minus_F2_bpb": float(m_bpb - f2_bpb),
                            "actual_flops": float(cal_d["actual_flops"]),
                            "flops_ratio_B": float(cal_d["actual_flops"] / B_total),
                            "flops_ratio_target": float(cal_d["flops_ratio"]),
                            "within_1pct": bool(cal_d["within_1pct"]),
                            "depth_counts": [int(c) for c in counts],
                            "depth_ratios": [float(c / n_dev) for c in counts],
                            "max_abs_M_minus_I": max_mi,
                            "max_abs_J_minus_F2": max_jf,
                            "fold_prices": cal_d["fold_prices"],
                            "vs_own_fmix": vs_fmix,
                            "decomp_M_minus_F2": decomp,
                            "swap_08b": swap_08b,
                        }

                    # Direct 4-exit vs 2-exit comparison (both recal and same_price)
                    if "exit4" in art_store_local and "exit2_recal" in art_store_local:
                        cmp_recal = paired_diff_ci(art_store_local["exit4"], art_store_local["exit2_recal"], nb_dev, boot_idx, boot_bytes)
                        n_chg = int((d_store_local["exit4"] != d_store_local["exit2_recal"]).sum())
                        entry["exit4_vs_exit2_recal"] = {
                            "n_changed_positions": n_chg,
                            "frac_changed": float(n_chg / n_dev),
                            "flops_exit4_B": entry["exit4"]["flops_ratio_B"],
                            "flops_exit2_B": entry["exit2_recal"]["flops_ratio_B"],
                            "delta_flops_B": float(entry["exit4"]["flops_ratio_B"] - entry["exit2_recal"]["flops_ratio_B"]),
                            **cmp_recal,
                        }
                    if "exit4" in art_store_local and "exit2_same_price" in art_store_local:
                        cmp_sp = paired_diff_ci(art_store_local["exit4"], art_store_local["exit2_same_price"], nb_dev, boot_idx, boot_bytes)
                        n_chg_sp = int((d_store_local["exit4"] != d_store_local["exit2_same_price"]).sum())
                        entry["exit4_vs_exit2_same_price"] = {
                            "n_changed_positions": n_chg_sp,
                            "frac_changed": float(n_chg_sp / n_dev),
                            "flops_exit4_B": entry["exit4"]["flops_ratio_B"],
                            "flops_exit2_B": entry["exit2_same_price"]["flops_ratio_B"],
                            "delta_flops_B": float(entry["exit4"]["flops_ratio_B"] - entry["exit2_same_price"]["flops_ratio_B"]),
                            **cmp_sp,
                        }
                    sel_res[bk] = entry

                    if arm == "r8_full" and "exit4_vs_exit2_recal" in entry:
                        c42 = entry["exit4_vs_exit2_recal"]
                        print(
                            f"  [R8-Full/{sname:12s} {bk:13s}] 4ex={entry['exit4']['M_bpb']:.6f}({entry['exit4']['flops_ratio_B']:.4f}B) "
                            f"vs 2ex={entry['exit2_recal']['M_bpb']:.6f}({entry['exit2_recal']['flops_ratio_B']:.4f}B) | "
                            f"chg={c42['n_changed_positions']:,} rec={c42['recovered_bits']:+.1f}bits "
                            f"({c42['rel_gain_pct']:+.4f}% [{c42['rel_gain_ci95_pct'][0]:+.4f},{c42['rel_gain_ci95_pct'][1]:+.4f}])",
                            flush=True,
                        )
                selectors_out[sname] = sel_res

            arms_out[arm] = {
                "fixed_loops": fixed_loops,
                "budgets_meta": budgets_meta,
                "selectors": selectors_out,
            }

            if arm == "r8_full":
                r8_full_store = {
                    "w_bin": w_bin,
                    "pe_bin": pe_bin,
                    "dev_l4": dev_l4,
                    "dev_cls": dev_cls,
                    "dev_rows": dev_rows,
                    "c_fixed": c_fixed,
                    "c_coop1": c_coop1,
                    "c_h0": c_h0,
                }

        # 3) Frozen inference intervention: R8-Full with identical boundary sequence, EMA smoothing OFF (gamma=0.0)
        print("\n[PART1-EMA-OFF] Running frozen R8-Full with EMA smoothing OFF (gamma=0.0)...", flush=True)
        w_bin = r8_full_store["w_bin"]
        pe_bin = r8_full_store["pe_bin"]
        noema_l4, noema_h1, noema_sc, _, noema_rows, noema_cls, noema_spred = run_extract(
            "r8_full_noema", w_bin, pe_bin, "dev", n_dev, tmp_dir, "r8_full_noema", gpu_id=args.gpu
        )
        # Verify boundary sequence is 100% identical (0 bit-diff)
        cls_diff = int((noema_cls != r8_full_store["dev_cls"]).sum())
        rows_diff = int((noema_rows != r8_full_store["dev_rows"]).sum())
        assert cls_diff == 0 and rows_diff == 0, f"Boundary mismatch on EMA-off: cls={cls_diff}, rows={rows_diff}"
        print(f"  [EMA-OFF] Verified identical boundary sequence: cls_diff={cls_diff}, rows_diff={rows_diff}", flush=True)

        ema_off_out = {
            "boundary_cls_diff": cls_diff,
            "boundary_rows_diff": rows_diff,
            "fixed_loops_ema_on": [float(r8_full_store["dev_l4"][:, k].sum() / nb_dev) for k in range(4)],
            "fixed_loops_ema_off": [float(noema_l4[:, k].sum() / nb_dev) for k in range(4)],
        }
        # Paired CI for fixed-2 EMA-on vs EMA-off
        art_f2_on = p73.article_sums(r8_full_store["dev_l4"][:, 1], dev_offsets)
        art_f2_off = p73.article_sums(noema_l4[:, 1], dev_offsets)
        ema_off_out["fixed2_ema_on_vs_off"] = paired_diff_ci(art_f2_on, art_f2_off, nb_dev, boot_idx, boot_bytes)

        # Real-run M at 1.0B and 0.8B with coop_direct (re-calibrated on EMA-off scores, and also using EMA-on depths)
        c_coop1 = r8_full_store["c_coop1"]
        ema_off_budgets = {}
        for bk, tb in [("1.0B", 1.0 * B_total), ("0.8B", 0.8 * B_total)]:
            d_off, cal_off = calibrate_5fold_allowed(noema_spred.astype(np.float64), c_coop1, tb, dev_doc_ids, max_exits=4)
            M_off, _ = run_eval_mj("r8_full_noema", w_bin, pe_bin, d_off, tmp_dir, f"noema_{bk}", gpu_id=args.gpu)
            art_M_off = p73.article_sums(M_off, dev_offsets)

            # Reconstruct EMA-on M at same budget for exact paired CI
            d_on, _ = calibrate_5fold_allowed(
                arms_out["r8_full"]["selectors"]["coop_direct"][bk]["exit4"]["fold_prices"] and np.zeros((1, 1)),
                c_coop1, tb, dev_doc_ids, max_exits=4
            ) if False else (None, None)
            # Get EMA-on depths directly by running calibrate_5fold_allowed on dev_spred
            # Wait: we can re-derive from r8_full_store
            _, _, _, _, _, _, on_spred = run_extract("r8_full", w_bin, pe_bin, "dev", n_dev, tmp_dir, f"r8on_{bk}", gpu_id=args.gpu)
            d_on, _ = calibrate_5fold_allowed(on_spred.astype(np.float64), c_coop1, tb, dev_doc_ids, max_exits=4)
            M_on, _ = run_eval_mj("r8_full", w_bin, pe_bin, d_on, tmp_dir, f"on_{bk}", gpu_id=args.gpu)
            art_M_on = p73.article_sums(M_on, dev_offsets)

            ema_off_budgets[bk] = {
                "ema_on_M_bpb": float(M_on.sum() / nb_dev),
                "ema_off_M_bpb": float(M_off.sum() / nb_dev),
                "ema_off_flops_ratio_B": float(cal_off["actual_flops"] / B_total),
                "ema_on_vs_off_ci": paired_diff_ci(art_M_on, art_M_off, nb_dev, boot_idx, boot_bytes),
            }
        ema_off_out["coop_direct_budgets"] = ema_off_budgets
        print(
            f"  [EMA-OFF] Fixed-2: ON={ema_off_out['fixed_loops_ema_on'][1]:.6f} -> OFF={ema_off_out['fixed_loops_ema_off'][1]:.6f} "
            f"(ON vs OFF: {ema_off_out['fixed2_ema_on_vs_off']['rel_gain_pct']:+.4f}% "
            f"[{ema_off_out['fixed2_ema_on_vs_off']['rel_gain_ci95_pct'][0]:+.4f}, {ema_off_out['fixed2_ema_on_vs_off']['rel_gain_ci95_pct'][1]:+.4f}])",
            flush=True,
        )
        for bk, bd in ema_off_budgets.items():
            ci = bd["ema_on_vs_off_ci"]
            print(
                f"  [EMA-OFF {bk}] coop_direct M: ON={bd['ema_on_M_bpb']:.6f} -> OFF={bd['ema_off_M_bpb']:.6f} "
                f"(ON vs OFF: {ci['rel_gain_pct']:+.4f}% [{ci['rel_gain_ci95_pct'][0]:+.4f}, {ci['rel_gain_ci95_pct'][1]:+.4f}])",
                flush=True,
            )

        out = {
            "date": "2026-12-16",
            "B_total_flops": B_total,
            "n_dev_positions": int(n_dev),
            "n_dev_bytes": int(nb_dev),
            "n_dev_articles": int(n_docs),
            "arms": arms_out,
            "ema_off_intervention": ema_off_out,
            "elapsed_s": float(time.time() - t0),
        }
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"\n[PART1] Saved {args.out} in {out['elapsed_s']:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
