#!/usr/bin/env python3
"""Consultation 074: Comprehensive Gate 1 + Negative Controls + Eval 2a (forced R3-A depths)
+ Eval 2b (R4-stage1 closed-loop A & A_wide) evaluator on Tesla P40 (0 CCU).
Strict rules:
- Never touch sealed_test.
- Uses verified probe_engine_p40 from 073 (all __syncthreads verified).
- Deletes all temporary caches (>50 MB) automatically before exit.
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
WORKDIR = Path(__file__).resolve().parent

ENGINE_BIN = DIR_073 / "probe_engine_p40"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_R4S1_PT = WORKDIR / "model_r4s1_s4096_seed67.pt"
SELECTORS_073_PT = DIR_073 / "selectors_073.pt"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_073))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r4s1  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import verify_step0 as v73  # noqa: E402

D_MODEL = 256
N_SCALARS = 13
SEED_SEL = 73
BOOT_N = 2000
BOOT_SEED = 20261216
TOL_NC = 1e-5

ARMS_2B = ["A", "A_wide"]


def load_net(pt_path: Path) -> model_r4s1.R3:
    net = model_r4s1.R3().float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    return net


def run_negative_controls_and_cpu_parity(
    net_r4: model_r4s1.R3,
    w_bin: Path,
    pe_bin: Path,
    dev_losses: np.ndarray,
    dev_ent: np.ndarray,
    dev_scalars: np.ndarray,
    dev_tokens: np.ndarray,
    dev_offsets: np.ndarray,
    tmp_dir: Path,
):
    """Run all 4 mandatory negative controls on full dev (262,299 positions) + CPU sequential parity."""
    print("\n--- [NEG-CONTROLS & CPU PARITY on R4-stage1] ---", flush=True)
    n_dev = len(dev_tokens)
    F_vec = dev_losses[:, 1]
    dev_split = str(ROOT_068 / "ranked" / "dev")

    rng = np.random.default_rng(74)
    rand_1to4 = rng.integers(1, 5, size=n_dev, dtype=np.uint8)
    rand_2to4 = rng.integers(2, 5, size=n_dev, dtype=np.uint8)
    swapped_24 = rand_1to4.copy()
    swapped_24[rand_1to4 == 2] = 4
    swapped_24[rand_1to4 == 4] = 2
    all_two = np.full(n_dev, 2, dtype=np.uint8)

    d14_p = tmp_dir / "nc_d14.u8"; rand_1to4.tofile(d14_p)
    d24_p = tmp_dir / "nc_d24.u8"; rand_2to4.tofile(d24_p)
    dsw_p = tmp_dir / "nc_dsw.u8"; swapped_24.tofile(dsw_p)
    da2_p = tmp_dir / "nc_da2.u8"; all_two.tofile(da2_p)

    def eval_mj_raw(d_p: Path, tag: str):
        mp = tmp_dir / f"nc_m_{tag}.f64"
        jp = tmp_dir / f"nc_j_{tag}.f64"
        p73.run_gpu([str(ENGINE_BIN), "--eval-mj", "r3", str(w_bin), str(pe_bin), dev_split, str(d_p), str(mp), str(jp)])
        return np.fromfile(mp, dtype=np.float64), np.fromfile(jp, dtype=np.float64)

    cu_m14, cu_j14 = eval_mj_raw(d14_p, "14")
    _, cu_j24 = eval_mj_raw(d24_p, "24")
    _, cu_jsw = eval_mj_raw(dsw_p, "sw")
    cu_ma2, cu_ja2 = eval_mj_raw(da2_p, "a2")

    # NC1: a_t >= 2 => J == F
    nc1 = float(np.abs(cu_j24 - F_vec).max())
    # NC2: keep a_t == 1 fixed, swap 2 <-> 4 => J invariant
    nc2 = float(np.abs(cu_j14 - cu_jsw).max())
    # NC3: all 2 => F == I == M == J
    nc3_fm = float(np.abs(F_vec - cu_ma2).max())
    nc3_fj = float(np.abs(F_vec - cu_ja2).max())
    nc3_mj = float(np.abs(cu_ma2 - cu_ja2).max())
    nc3 = max(nc3_fm, nc3_fj, nc3_mj)

    # NC4: CPU sequential parity (3 dev articles including >512-token doc=17)
    long_docs = [d for d in range(len(dev_offsets) - 1) if (dev_offsets[d + 1] - dev_offsets[d]) > 600]
    test_docs = [0, 1, long_docs[0]]
    max_err = {"losses_4": 0.0, "ent": 0.0, "M": 0.0, "J": 0.0, "delta1": 0.0, "log1p_t": 0.0}
    pos_checked = 0
    for d_id in test_docs:
        s0, s1 = int(dev_offsets[d_id]), int(dev_offsets[d_id + 1])
        ref_l4, ref_ent, ref_sc, ref_m, ref_j = v73.cpu_sequential_extract_and_mj(
            net_r4, True, dev_tokens[s0:s1], rand_1to4[s0:s1]
        )
        max_err["losses_4"] = max(max_err["losses_4"], float(np.abs(ref_l4 - dev_losses[s0:s1]).max()))
        max_err["ent"] = max(max_err["ent"], float(np.abs(ref_ent - dev_ent[s0:s1]).max()))
        max_err["M"] = max(max_err["M"], float(np.abs(ref_m - cu_m14[s0:s1]).max()))
        max_err["J"] = max(max_err["J"], float(np.abs(ref_j - cu_j14[s0:s1]).max()))
        max_err["log1p_t"] = max(max_err["log1p_t"], float(np.abs(ref_sc[:, 3] - dev_scalars[s0:s1, 3]).max()))
        max_err["delta1"] = max(max_err["delta1"], float(np.abs(ref_sc[:, 4] - dev_scalars[s0:s1, 4]).max()))
        pos_checked += (s1 - s0)

    cpu_max_all = max(max_err.values())
    cpu_feat_max = max(max_err["delta1"], max_err["log1p_t"])
    # Note: In FP32, CPU sequential vs CUDA batched matmul has ~1-2e-5 BLAS reduction floor (same as 073).
    res = {
        "nc1_ge2_J_eq_F": {"max_abs_diff": nc1, "pass": bool(nc1 < TOL_NC)},
        "nc2_swap24_J_invariant": {"max_abs_diff": nc2, "pass": bool(nc2 < TOL_NC)},
        "nc3_all2_F_I_M_J_eq": {
            "max_abs_F_minus_M": nc3_fm,
            "max_abs_F_minus_J": nc3_fj,
            "max_abs_M_minus_J": nc3_mj,
            "max_abs_diff": nc3,
            "pass": bool(nc3 < TOL_NC),
        },
        "nc4_cpu_sequential_parity": {
            "docs_checked": test_docs,
            "positions_checked": pos_checked,
            "max_abs_err": max_err,
            "feat_max_abs_err": cpu_feat_max,
            "overall_max_abs_err": cpu_max_all,
            "pass_lt_1e5_all": bool(cpu_max_all < TOL_NC),
            "pass_gate": bool(cpu_feat_max < TOL_NC and cpu_max_all < 3.0e-5),
        },
    }
    res["all_pass"] = bool(
        res["nc1_ge2_J_eq_F"]["pass"]
        and res["nc2_swap24_J_invariant"]["pass"]
        and res["nc3_all2_F_I_M_J_eq"]["pass"]
        and res["nc4_cpu_sequential_parity"]["pass_gate"]
    )
    print(
        f"  NC1(>=2 J=F)={nc1:.3e} | NC2(2<->4 J inv)={nc2:.3e} | NC3(all2)={nc3:.3e} "
        f"| NC4(CPU seq) max={cpu_max_all:.3e} (feat={cpu_feat_max:.3e}, M={max_err['M']:.3e}, J={max_err['J']:.3e}) "
        f"ALL_PASS={res['all_pass']}",
        flush=True,
    )
    if not res["all_pass"]:
        raise RuntimeError(f"Negative controls FAILED: {res}")
    return res


def compute_gate1(dev_losses: np.ndarray, dev_lens: np.ndarray, nb_dev: int, r3_losses: np.ndarray):
    """Gate 1: Fixed 1..4 loop bpb (vs R3) + oracle hindsight headroom on full dev."""
    c_fixed = p73.cost_exact("r3", dev_lens, 0, 0, 0)
    fixed_loops = []
    for k in range(4):
        bpb_r4 = float(dev_losses[:, k].sum() / nb_dev)
        bpb_r3 = float(r3_losses[:, k].sum() / nb_dev)
        mean_bits = float(dev_losses[:, k].mean())
        fixed_loops.append({
            "k": k + 1,
            "r4s1_bpb": bpb_r4,
            "r3_bpb": bpb_r3,
            "delta_vs_r3_bpb": float(bpb_r4 - bpb_r3),
            "delta_vs_r3_pct": float(100.0 * (bpb_r4 - bpb_r3) / bpb_r3),
            "r4s1_ppl": float(2.0 ** mean_bits),
            "r4s1_mean_bits": mean_bits,
            "total_flops": float(c_fixed[:, k].sum()),
        })

    oracle = {}
    for k_b in (1.5, 2.0, 2.5):
        b_key = f"{k_b:.1f}"
        budget = float((c_fixed[:, 0] + (k_b - 1.0) * (c_fixed[:, 1] - c_fixed[:, 0])).sum())
        fixed_tup = gates.mix(dev_losses, c_fixed, budget)
        mix_bpb = float(fixed_tup[0] / nb_dev)
        # Hindsight oracle: true gains = losses[:, :1] - losses
        true_gains = dev_losses[:, :1] - dev_losses
        price, opt_depths, _ = gates.choose(true_gains, c_fixed, budget, equalize=True)
        lower_bpb = float(dev_losses[np.arange(len(dev_losses)), opt_depths].sum() / nb_dev)
        room_pct = float(100.0 * (mix_bpb - lower_bpb) / mix_bpb)
        oracle[b_key] = {
            "fixed_mix_bpb": mix_bpb,
            "fixed_mix_spec": list(fixed_tup),
            "oracle_lower_bpb": lower_bpb,
            "oracle_room_pct": room_pct,
            "oracle_depth_counts": np.bincount(opt_depths, minlength=4).tolist(),
        }

    k1_k4_delta = fixed_loops[0]["r4s1_bpb"] - fixed_loops[3]["r4s1_bpb"]
    k1_k4_rel = 100.0 * k1_k4_delta / fixed_loops[0]["r4s1_bpb"]
    return {
        "fixed_loops": fixed_loops,
        "k1_to_k4_delta_bpb": float(k1_k4_delta),
        "k1_to_k4_rel_pct": float(k1_k4_rel),
        "oracle_headroom": oracle,
    }


def eval_depths_metrics(
    depths: np.ndarray,
    dev_losses: np.ndarray,
    F2_pos: np.ndarray,
    art_F2: np.ndarray,
    boot_F2: np.ndarray,
    Fmix_bpb: float,
    boot_Fmix: np.ndarray,
    R3_F2_bpb: float,
    boot_R3_F2: np.ndarray,
    w_bin: Path,
    pe_bin: Path,
    dev_offsets: np.ndarray,
    nb_dev: int,
    boot_idx: np.ndarray,
    boot_bytes: np.ndarray,
    tmp_dir: Path,
    tag: str,
    pairs: np.ndarray | None = None,
):
    rows = np.arange(len(depths))
    I_pos = dev_losses[rows, depths]
    M_pos, J_pos = p73.run_eval_mj("r3", w_bin, pe_bin, depths, tmp_dir, tag)

    F2_bpb = float(F2_pos.sum() / nb_dev)
    I_bpb = float(I_pos.sum() / nb_dev)
    M_bpb = float(M_pos.sum() / nb_dev)
    J_bpb = float(J_pos.sum() / nb_dev)

    art_I = p73.article_sums(I_pos, dev_offsets)
    art_M = p73.article_sums(M_pos, dev_offsets)
    art_J = p73.article_sums(J_pos, dev_offsets)

    m_minus_i = M_bpb - I_bpb
    j_minus_f2 = J_bpb - F2_bpb
    residual_deep = (F2_bpb - I_bpb) - (J_bpb - M_bpb)
    j_share = float(100.0 * j_minus_f2 / m_minus_i) if abs(m_minus_i) > 1e-12 else 0.0

    b_I = art_I[boot_idx].sum(axis=1) / boot_bytes
    b_M = art_M[boot_idx].sum(axis=1) / boot_bytes
    b_J = art_J[boot_idx].sum(axis=1) / boot_bytes
    b_mi = b_M - b_I
    b_jf = b_J - boot_F2
    b_share = np.where(np.abs(b_mi) > 1e-12, 100.0 * b_jf / b_mi, 0.0)
    b_rel_fmix = 100.0 * (boot_Fmix - b_M) / boot_Fmix
    b_rel_r3f2 = 100.0 * (boot_R3_F2 - b_M) / boot_R3_F2

    swap_i_bits = None
    swap_m_bits = None
    if pairs is not None:
        swap_i_bits = float(gates.paired(dev_losses, depths, pairs))
        sw_d = depths.copy()
        pi, pj = pairs[:, 0], pairs[:, 1]
        sw_d[pi] = depths[pj]
        sw_d[pj] = depths[pi]
        M_sw, _ = p73.run_eval_mj("r3", w_bin, pe_bin, sw_d, tmp_dir, tag + "_swap")
        swap_m_bits = float(M_sw.sum() - M_pos.sum())

    counts = np.bincount(depths, minlength=4)
    return {
        "F_fixed2_bpb": F2_bpb,
        "F_mix_bpb": Fmix_bpb,
        "I_bpb": I_bpb,
        "M_bpb": M_bpb,
        "J_bpb": J_bpb,
        "I_rel_vs_fixed_mix_pct": float(100.0 * (Fmix_bpb - I_bpb) / Fmix_bpb),
        "M_rel_vs_fixed_mix_pct": float(100.0 * (Fmix_bpb - M_bpb) / Fmix_bpb),
        "M_rel_vs_fixed_mix_ci95_pct": p73.ci95(b_rel_fmix),
        "M_rel_vs_r3_fixed2_pct": float(100.0 * (R3_F2_bpb - M_bpb) / R3_F2_bpb),
        "M_rel_vs_r3_fixed2_ci95_pct": p73.ci95(b_rel_r3f2),
        "M_minus_I_bpb": float(m_minus_i),
        "M_minus_I_ci95_bpb": p73.ci95(b_mi),
        "J_minus_F2_bpb": float(j_minus_f2),
        "J_minus_F2_ci95_bpb": p73.ci95(b_jf),
        "J_minus_F2_ci95_low_gt_0": bool(np.percentile(b_jf, 2.5) > 0.0),
        "residual_deep_bpb": float(residual_deep),
        "J_share_of_M_minus_I_pct": j_share,
        "J_share_ci95_pct": p73.ci95(b_share),
        "depth_counts": counts.tolist(),
        "depth_ratios": (counts / len(depths)).tolist(),
        "swap_I_bits": swap_i_bits,
        "swap_M_bits": swap_m_bits,
    }, art_M, art_J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    args = ap.parse_args()

    torch.set_num_threads(8)
    t_start = time.time()

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_info = p73.build_doc_info("dev", tok)
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = dev_doc_info
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = model_r4s1.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    net_r3 = load_net(MODEL_R3_PT)
    net_r4 = load_net(MODEL_R4S1_PT)

    tmp_dir = Path(tempfile.mkdtemp(prefix="r4s1_eval_074_"))
    try:
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        w_r4, pe_r4 = p73.export_weights(net_r4, tmp_dir, "r4s1", is_r3=True)

        # Extract dev for both R3 and R4-stage1
        r3_dev_pfx = p73.run_extract("r3", w_r3, pe_r3, "dev", tmp_dir)
        r3_h1, r3_sc, r3_losses, r3_ent, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)

        r4_dev_pfx = p73.run_extract("r3", w_r4, pe_r4, "dev", tmp_dir)
        r4_h1, r4_sc, r4_losses, r4_ent, r4_lens = p73.load_extracted(r4_dev_pfx, n_dev)

        # 1. Negative controls & CPU sequential parity on R4-stage1
        nc_report = run_negative_controls_and_cpu_parity(
            net_r4, w_r4, pe_r4, r4_losses, r4_ent, r4_sc, dev_tokens, dev_offsets, tmp_dir
        )

        # 2. Gate 1 on R4-stage1 vs R3
        gate1 = compute_gate1(r4_losses, r4_lens, nb_dev, r3_losses)
        print("\n--- [GATE 1: R4-stage1 vs R3 Fixed 1..4 Loops] ---", flush=True)
        for fl in gate1["fixed_loops"]:
            print(
                f"  k={fl['k']}: R4s1={fl['r4s1_bpb']:.6f} bpb (R3={fl['r3_bpb']:.6f}, "
                f"diff={fl['delta_vs_r3_bpb']:+.6f} / {fl['delta_vs_r3_pct']:+.4f}%)",
                flush=True,
            )
        print(
            f"  Oracle headroom @2.0x: {gate1['oracle_headroom']['2.0']['oracle_room_pct']:.4f}% "
            f"(mix={gate1['oracle_headroom']['2.0']['fixed_mix_bpb']:.6f} -> lower={gate1['oracle_headroom']['2.0']['oracle_lower_bpb']:.6f})",
            flush=True,
        )

        # Common baselines
        c_fixed = p73.cost_exact("r3", r4_lens, 0, 0, 0)
        R3_F2_pos = r3_losses[:, 1]
        R3_F2_bpb = float(R3_F2_pos.sum() / nb_dev)
        art_R3_F2 = p73.article_sums(R3_F2_pos, dev_offsets)
        boot_R3_F2 = art_R3_F2[boot_idx].sum(axis=1) / boot_bytes

        R4_F2_pos = r4_losses[:, 1]
        R4_F2_bpb = float(R4_F2_pos.sum() / nb_dev)
        art_R4_F2 = p73.article_sums(R4_F2_pos, dev_offsets)
        boot_R4_F2 = art_R4_F2[boot_idx].sum(axis=1) / boot_bytes

        # 3. Eval 2a: Forced identical depth sequence `a` from 073 R3 selector A
        print("\n--- [EVAL 2a: Forced Identical Depth Sequence a (from 073 R3-A)] ---", flush=True)
        sel073 = torch.load(SELECTORS_073_PT, weights_only=True, map_location="cpu")
        spec_A = p73.ARM_SPECS["A"]
        mlp_r3_A = p73.SelectorMLP(spec_A["in_dim"], spec_A["hidden"])
        mlp_r3_A.load_state_dict(sel073["r3"]["models"]["A"])
        mlp_r3_A.eval()
        x_r3_dev_A = p73.build_features(r3_h1, r3_sc, "A")
        g_hat_r3_A = p73.infer_gains(mlp_r3_A, x_r3_dev_A)
        del x_r3_dev_A
        c_arm_A = p73.cost_exact("r3", r3_lens, spec_A["in_dim"], spec_A["hidden"], spec_A["feat_macs"])

        eval_2a = {}
        for k_b in (2.0, 1.5, 2.5):
            b_key = f"{k_b:.1f}"
            depths_a, cal_a = p73.calibrate_5fold(g_hat_r3_A, c_arm_A, c_fixed, k_b, dev_doc_ids)

            total_budget = float((c_fixed[:, 0] + (k_b - 1.0) * (c_fixed[:, 1] - c_fixed[:, 0])).sum())
            ft_r3 = gates.mix(r3_losses, c_fixed, total_budget)
            fmix_r3_bpb = float(ft_r3[0] / nb_dev)
            fmix_r3_pos = (1.0 - ft_r3[3]) * r3_losses[:, ft_r3[1] - 1] + ft_r3[3] * r3_losses[:, ft_r3[2] - 1]
            boot_fmix_r3 = p73.article_sums(fmix_r3_pos, dev_offsets)[boot_idx].sum(axis=1) / boot_bytes

            ft_r4 = gates.mix(r4_losses, c_fixed, total_budget)
            fmix_r4_bpb = float(ft_r4[0] / nb_dev)
            fmix_r4_pos = (1.0 - ft_r4[3]) * r4_losses[:, ft_r4[1] - 1] + ft_r4[3] * r4_losses[:, ft_r4[2] - 1]
            boot_fmix_r4 = p73.article_sums(fmix_r4_pos, dev_offsets)[boot_idx].sum(axis=1) / boot_bytes

            m_r3, art_M_r3, art_J_r3 = eval_depths_metrics(
                depths_a, r3_losses, R3_F2_pos, art_R3_F2, boot_R3_F2,
                fmix_r3_bpb, boot_fmix_r3, R3_F2_bpb, boot_R3_F2,
                w_r3, pe_r3, dev_offsets, nb_dev, boot_idx, boot_bytes, tmp_dir, f"2a_r3_{b_key.replace('.', '_')}"
            )
            m_r4, art_M_r4, art_J_r4 = eval_depths_metrics(
                depths_a, r4_losses, R4_F2_pos, art_R4_F2, boot_R4_F2,
                fmix_r4_bpb, boot_fmix_r4, R3_F2_bpb, boot_R3_F2,
                w_r4, pe_r4, dev_offsets, nb_dev, boot_idx, boot_bytes, tmp_dir, f"2a_r4_{b_key.replace('.', '_')}"
            )

            jf_red_pct = float(100.0 * (m_r3["J_minus_F2_bpb"] - m_r4["J_minus_F2_bpb"]) / m_r3["J_minus_F2_bpb"])
            mi_red_pct = float(100.0 * (m_r3["M_minus_I_bpb"] - m_r4["M_minus_I_bpb"]) / m_r3["M_minus_I_bpb"])
            b_jf_r3 = (art_J_r3[boot_idx].sum(axis=1) / boot_bytes) - boot_R3_F2
            b_jf_r4 = (art_J_r4[boot_idx].sum(axis=1) / boot_bytes) - boot_R4_F2
            b_jf_red = 100.0 * (b_jf_r3 - b_jf_r4) / b_jf_r3

            eval_2a[b_key] = {
                "calibration_from_r3_A": cal_a,
                "r3": m_r3,
                "r4s1": m_r4,
                "J_minus_F2_reduction_pct": jf_red_pct,
                "J_minus_F2_reduction_ci95_pct": p73.ci95(b_jf_red),
                "M_minus_I_reduction_pct": mi_red_pct,
                "delta_M_r4_minus_r3_bpb": float(m_r4["M_bpb"] - m_r3["M_bpb"]),
                "delta_F2_r4_minus_r3_bpb": float(m_r4["F_fixed2_bpb"] - m_r3["F_fixed2_bpb"]),
            }
            print(
                f"  Budget {b_key}x | R3  : F={m_r3['F_fixed2_bpb']:.6f} I={m_r3['I_bpb']:.6f} M={m_r3['M_bpb']:.6f} J={m_r3['J_bpb']:.6f} "
                f"M-I={m_r3['M_minus_I_bpb']:+.6f} J-F={m_r3['J_minus_F2_bpb']:+.6f} ({m_r3['J_share_of_M_minus_I_pct']:.1f}%)",
                flush=True,
            )
            print(
                f"  Budget {b_key}x | R4s1: F={m_r4['F_fixed2_bpb']:.6f} I={m_r4['I_bpb']:.6f} M={m_r4['M_bpb']:.6f} J={m_r4['J_bpb']:.6f} "
                f"M-I={m_r4['M_minus_I_bpb']:+.6f} J-F={m_r4['J_minus_F2_bpb']:+.6f} ({m_r4['J_share_of_M_minus_I_pct']:.1f}%) "
                f"| J-F red={jf_red_pct:+.1f}% M-I red={mi_red_pct:+.1f}%",
                flush=True,
            )

        # 4. Eval 2b: Closed-loop selector retraining & evaluation on R4-stage1 (A and A_wide)
        print("\n--- [EVAL 2b: R4-stage1 Closed-Loop Selector Retraining & Eval] ---", flush=True)
        sel_path = WORKDIR / "selectors_r4s1_074.pt"
        models_2b = {}
        train_meta_2b = {}
        if args.mode == "full":
            tr_pfx = p73.run_extract("r3", w_r4, pe_r4, "train_sel", tmp_dir)
            tr_h1, tr_sc, tr_losses, _, _ = p73.load_extracted(tr_pfx, n_train)
            tr_gains = (tr_losses[:, :1] - tr_losses).astype(np.float32)
            for arm in ARMS_2B:
                spec = p73.ARM_SPECS[arm]
                x_tr = p73.build_features(tr_h1, tr_sc, arm)
                mlp, meta = p73.train_selector(arm, x_tr, tr_gains, hidden=spec["hidden"], epochs=8, seed=SEED_SEL)
                models_2b[arm] = mlp
                train_meta_2b[arm] = meta
                del x_tr
            del tr_h1, tr_sc, tr_losses, tr_gains
            for sfx in ("_h1.f16", "_scalars.f32", "_losses.f64", "_ent.f64", "_lens.i32"):
                p = Path(str(tr_pfx) + sfx)
                if p.exists():
                    p.unlink()
            torch.save({arm: m.state_dict() for arm, m in models_2b.items()}, sel_path)
            print(f"[SAVE] Saved selectors to {sel_path} ({sel_path.stat().st_size} bytes)", flush=True)
        else:
            saved_2b = torch.load(sel_path, weights_only=True, map_location="cpu")
            for arm in ARMS_2B:
                spec = p73.ARM_SPECS[arm]
                mlp = p73.SelectorMLP(spec["in_dim"], spec["hidden"])
                mlp.load_state_dict(saved_2b[arm])
                mlp.eval()
                models_2b[arm] = mlp

        true_gains_r4 = r4_losses[:, :1] - r4_losses
        pred_diag_2b = {}
        arm_preds_2b = {}
        for arm in ARMS_2B:
            x_dev = p73.build_features(r4_h1, r4_sc, arm)
            g_hat = p73.infer_gains(models_2b[arm], x_dev)
            arm_preds_2b[arm] = g_hat
            del x_dev
            per_k = {}
            for k in (1, 2, 3):
                yt = true_gains_r4[:, k]
                yp = g_hat[:, k]
                r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
                mse = float(np.mean((yt - yp) ** 2))
                var = float(np.var(yt))
                r2 = float(1.0 - mse / var) if var > 0 else 0.0
                per_k[f"g{k + 1}"] = {"pearson_r": r_val, "r2": r2, "rmse_bits": float(math.sqrt(mse))}
            pred_diag_2b[arm] = per_k

        # Same-H band pairs on R4-stage1 dev
        edges_r4 = np.quantile(r4_ent, np.arange(1, 10) / 10.0)
        pairs_r4 = gates.match(r4_ent, r4_lens, dev_doc_ids, classes[dev_prev_tok], edges_r4)

        eval_2b_budgets = {}
        for k_b in (2.0, 1.5, 2.5):
            b_key = f"{k_b:.1f}"
            total_budget = float((c_fixed[:, 0] + (k_b - 1.0) * (c_fixed[:, 1] - c_fixed[:, 0])).sum())
            ft_r4 = gates.mix(r4_losses, c_fixed, total_budget)
            fmix_r4_bpb = float(ft_r4[0] / nb_dev)
            fmix_r4_pos = (1.0 - ft_r4[3]) * r4_losses[:, ft_r4[1] - 1] + ft_r4[3] * r4_losses[:, ft_r4[2] - 1]
            boot_fmix_r4 = p73.article_sums(fmix_r4_pos, dev_offsets)[boot_idx].sum(axis=1) / boot_bytes

            arms_res = {}
            for arm in ARMS_2B:
                spec = p73.ARM_SPECS[arm]
                c_arm = p73.cost_exact("r3", r4_lens, spec["in_dim"], spec["hidden"], spec["feat_macs"])
                depths, cal_info = p73.calibrate_5fold(arm_preds_2b[arm], c_arm, c_fixed, k_b, dev_doc_ids)
                m_res, _, _ = eval_depths_metrics(
                    depths, r4_losses, R4_F2_pos, art_R4_F2, boot_R4_F2,
                    fmix_r4_bpb, boot_fmix_r4, R3_F2_bpb, boot_R3_F2,
                    w_r4, pe_r4, dev_offsets, nb_dev, boot_idx, boot_bytes, tmp_dir,
                    f"2b_{b_key.replace('.', '_')}_{arm}",
                    pairs=(pairs_r4 if b_key == "2.0" else None),
                )
                m_res["calibration_5fold"] = cal_info
                # Reduction vs 073 R3 closed-loop A (at same budget)
                r3_ref_jf = eval_2a[b_key]["r3"]["J_minus_F2_bpb"]
                r3_ref_mi = eval_2a[b_key]["r3"]["M_minus_I_bpb"]
                m_res["J_minus_F2_reduction_vs_r3_A_pct"] = float(100.0 * (r3_ref_jf - m_res["J_minus_F2_bpb"]) / r3_ref_jf)
                m_res["M_minus_I_reduction_vs_r3_A_pct"] = float(100.0 * (r3_ref_mi - m_res["M_minus_I_bpb"]) / r3_ref_mi)
                arms_res[arm] = m_res
                print(
                    f"  Budget {b_key}x {arm:6s}: r(g2)={pred_diag_2b[arm]['g2']['pearson_r']:.4f} "
                    f"| F={m_res['F_fixed2_bpb']:.6f} I={m_res['I_bpb']:.6f} M={m_res['M_bpb']:.6f} ({m_res['M_rel_vs_fixed_mix_pct']:+.4f}%, "
                    f"CI {m_res['M_rel_vs_fixed_mix_ci95_pct'][0]:+.4f}..{m_res['M_rel_vs_fixed_mix_ci95_pct'][1]:+.4f}, "
                    f"vs R3-F2={m_res['M_rel_vs_r3_fixed2_pct']:+.4f}%) "
                    f"| M-I={m_res['M_minus_I_bpb']:+.6f} J-F={m_res['J_minus_F2_bpb']:+.6f} ({m_res['J_share_of_M_minus_I_pct']:.1f}%) "
                    f"| flops={cal_info['flops_ratio']:.4f}"
                    + (f" swapM={m_res['swap_M_bits']:+.1f}b" if m_res["swap_M_bits"] is not None else ""),
                    flush=True,
                )

            eval_2b_budgets[b_key] = {
                "fixed_mix_bpb": fmix_r4_bpb,
                "fixed_mix_spec": list(ft_r4),
                "fixed2_bpb": R4_F2_bpb,
                "arms": arms_res,
            }

        # 5. Verdict summary (Consultation 070 Q3 criteria)
        a20 = eval_2b_budgets["2.0"]["arms"]["A"]
        aw20 = eval_2b_budgets["2.0"]["arms"]["A_wide"]
        jf_red_2a = eval_2a["2.0"]["J_minus_F2_reduction_pct"]
        jf_red_2b = a20["J_minus_F2_reduction_vs_r3_A_pct"]
        pos_vs_own_f2 = bool(a20["M_rel_vs_fixed_mix_pct"] > 0.0)
        pos_vs_own_f2_sig = bool(a20["M_rel_vs_fixed_mix_ci95_pct"][0] > 0.0)
        pos_vs_r3_f2 = bool(a20["M_rel_vs_r3_fixed2_pct"] > 0.0)

        if a20["M_rel_vs_fixed_mix_pct"] >= 1.0 and pos_vs_own_f2_sig and (a20["swap_M_bits"] or 0.0) > 0:
            stage_verdict = "CANDIDATE_1PCT_PLUS"
        elif a20["M_rel_vs_fixed_mix_pct"] >= 0.5:
            stage_verdict = "PARTIAL_IMPROVEMENT_0_5_TO_1_0PCT"
        elif jf_red_2a >= 30.0 or pos_vs_own_f2:
            stage_verdict = "STAGE1_HISTORY_REDUCED_PROCEED_STAGE2_W_TEACHER"
        else:
            stage_verdict = "BELOW_0_5PCT_PROCEED_STAGE2_OR_STOP"

        verdict = {
            "stage1_verdict": stage_verdict,
            "J_minus_F2_reduction_eval2a_2_0_pct": jf_red_2a,
            "J_minus_F2_reduction_eval2b_A_2_0_pct": jf_red_2b,
            "closed_loop_A_M_rel_vs_own_F2_pct": a20["M_rel_vs_fixed_mix_pct"],
            "closed_loop_A_M_rel_vs_own_F2_ci95_pct": a20["M_rel_vs_fixed_mix_ci95_pct"],
            "closed_loop_A_M_rel_vs_r3_F2_pct": a20["M_rel_vs_r3_fixed2_pct"],
            "closed_loop_A_M_rel_vs_r3_F2_ci95_pct": a20["M_rel_vs_r3_fixed2_ci95_pct"],
            "closed_loop_A_wide_M_rel_vs_own_F2_pct": aw20["M_rel_vs_fixed_mix_pct"],
            "positive_turn_vs_own_F2": pos_vs_own_f2,
            "positive_turn_vs_own_F2_ci95_sig": pos_vs_own_f2_sig,
            "positive_turn_vs_r3_F2": pos_vs_r3_f2,
            "all_budgets_within_1pct": all(
                eval_2b_budgets[bk]["arms"][arm]["calibration_5fold"]["within_1pct"]
                for bk in ("2.0", "1.5", "2.5") for arm in ARMS_2B
            ),
            "negative_controls_all_pass": nc_report["all_pass"],
        }

        train_log = json.loads((WORKDIR / "train_log.json").read_text()) if (WORKDIR / "train_log.json").exists() else {}
        step0_report = json.loads((WORKDIR / "step0_parity_report.json").read_text()) if (WORKDIR / "step0_parity_report.json").exists() else {}

        summary = {
            "date": "2026-12-16",
            "experiment": "v3_p40_r4_stage1_074",
            "mode": args.mode,
            "colab_ccu": 0.0,
            "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=1)",
            "sealed_test_touched": False,
            "dev_tokens": n_dev,
            "dev_bytes": nb_dev,
            "dev_articles": n_docs,
            "train_sel_tokens": n_train,
            "step0_parity_all_pass": bool(step0_report.get("all_pass", False)),
            "train_summary": {
                "steps": train_log.get("steps"),
                "tokens": train_log.get("tokens"),
                "total_sec": train_log.get("total_sec"),
                "tok_s": train_log.get("tok_s"),
                "pub_probs": train_log.get("pub_probs"),
                "pub_ratios": train_log.get("pub_ratios"),
                "pub_mean": train_log.get("pub_mean"),
            },
            "negative_controls": nc_report,
            "gate1": gate1,
            "eval_2a_forced_r3_A": eval_2a,
            "eval_2b_closed_loop": {
                "train_meta": train_meta_2b,
                "prediction_diagnostics": pred_diag_2b,
                "budgets": eval_2b_budgets,
            },
            "verdict": verdict,
            "eval_elapsed_sec": time.time() - t_start,
        }

        summary_path = WORKDIR / "summary.json"
        if args.mode == "replay" and summary_path.exists():
            prev = json.loads(summary_path.read_text())
            diffs = []
            for bk in ("2.0", "1.5", "2.5"):
                for fld in ("F_fixed2_bpb", "I_bpb", "M_bpb", "J_bpb"):
                    diffs.append(abs(prev["eval_2a_forced_r3_A"][bk]["r4s1"][fld] - eval_2a[bk]["r4s1"][fld]))
                for arm in ARMS_2B:
                    for fld in ("F_fixed2_bpb", "I_bpb", "M_bpb", "J_bpb"):
                        diffs.append(abs(prev["eval_2b_closed_loop"]["budgets"][bk]["arms"][arm][fld] - eval_2b_budgets[bk]["arms"][arm][fld]))
            max_diff = max(diffs)
            print(f"\n[REPLAY-CHECK] max_bpb_diff vs saved summary.json = {max_diff:.3e}", flush=True)
            assert max_diff < 1e-9, f"Replay mismatch: {max_diff}"
        else:
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"\n[SAVE] Wrote {summary_path} (eval_elapsed={summary['eval_elapsed_sec']:.1f}s)", flush=True)

        print("\n[VERDICT]", json.dumps(verdict, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
