#!/usr/bin/env python3
"""Consultation 076 (R5 Stage 1 Mandatory Controls):
Part 1: Language-boundary ablation (R5-HierParent vs R5-HierRand) on full dev (320 articles, 262,299 pos)
        including fixed 1..4 loops, equal-FLOPs (eq_r3_f2), Gate 1 headroom, paired 95% CI,
        mandatory negative controls, and 071 Q3 stratified analyses (para==1 vs >=2, sent==1 vs >=2,
        no-period/long-open-sentence vs normal).
Part 2: p1-free zero-tax dynamic selectors on R5-HierParent & R5-HierRand:
        - A_p1         (ref: in=261, h=64, needs_p1=True)
        - H0_nop1      (in=258, h=64, needs_p1=False)
        - H0_nop1_wide (in=258, h=128, needs_p1=False)
        - H0_nop1_hier (in=260, h=64, needs_p1=False, +2 loop-1 hier attn entropy scalars O(P+S))
        vs own fixed-mix (Fmix), same-frequency random control, and original R3 fixed-2-loop (2.076840).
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

BIN_076 = WORKDIR / "train_r5_076"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_HIERPARENT_PT = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"
MODEL_HIERRAND_PT = WORKDIR / "model_r5_hierrand_s4096_seed67.pt"
RAND_TPL_BIN = WORKDIR / "rand_templates_train_main.bin"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_073))
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r5  # noqa: E402
import model_r5_076 as m76  # noqa: E402
import run_probe_073 as p73  # noqa: E402

D_MODEL = 256
SEED_SEL = 76
BOOT_N = 2000
BOOT_SEED = 20261216
TOL_NC = 1e-5
SEL_EPOCHS = 8

SELECTOR_SPECS = [
    ("A_p1",         {"in_dim": 261, "hidden": 64,  "needs_p1": True,  "needs_hier_ent": False, "sc_cols": [0, 1, 2, 3, 4]}),
    ("H0_nop1",      {"in_dim": 258, "hidden": 64,  "needs_p1": False, "needs_hier_ent": False, "sc_cols": [3, 4]}),
    ("H0_nop1_wide", {"in_dim": 258, "hidden": 128, "needs_p1": False, "needs_hier_ent": False, "sc_cols": [3, 4]}),
    ("H0_nop1_hier", {"in_dim": 260, "hidden": 64,  "needs_p1": False, "needs_hier_ent": True,  "sc_cols": [3, 4, 5, 6]}),
]


def load_net(pt_path: Path) -> m76.R3:
    net = m76.R3().float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    return net


def export_r5_weights(net: m76.R3, out_dir: Path, tag: str) -> tuple[Path, Path]:
    w_bin = out_dir / f"{tag}_w.bin"
    pe_bin = out_dir / f"{tag}_pe.bin"
    flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])
    assert len(flat) == m76.TOTAL_PARAMS
    flat.tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_gpu(cmd: list[str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run(cmd, env=env, check=True)


def run_r5_extract(mode: str, aux_bin: Path, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(str(pfx) + "_l4.f64")
    p_h1 = Path(str(pfx) + "_h1.f32")
    p_sc = Path(str(pfx) + "_sc.f32")
    p_ent = Path(str(pfx) + "_ent.f64")
    p_rows = Path(str(pfx) + "_rows.i32")
    run_gpu([
        str(BIN_076), "--extract", mode, str(aux_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(p_h1, dtype=np.float32).reshape(n_tok, D_MODEL)
    sc = np.fromfile(p_sc, dtype=np.float32).reshape(n_tok, 7)
    ent = np.fromfile(p_ent, dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows):
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows


def run_r5_eval_mj(mode: str, aux_bin: Path, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str):
    d_u8 = (depths_0idx.astype(np.uint8) + 1)
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    d_u8.tofile(p_dep)
    run_gpu([
        str(BIN_076), "--eval-mj", mode, str(aux_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(p_dep), str(p_m), str(p_j),
    ])
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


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


def paired_diff_summary(art_a: np.ndarray, art_b: np.ndarray, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray):
    bpb_a = float(art_a.sum() / nb_dev)
    bpb_b = float(art_b.sum() / nb_dev)
    ba = art_a[boot_idx].sum(axis=1) / boot_bytes
    bb = art_b[boot_idx].sum(axis=1) / boot_bytes
    diff_bpb = ba - bb
    rel_pct = 100.0 * (bb - ba) / bb
    return {
        "a_bpb": bpb_a,
        "b_bpb": bpb_b,
        "diff_a_minus_b_bpb": float(bpb_a - bpb_b),
        "diff_a_minus_b_ci95_bpb": p73.ci95(diff_bpb),
        "rel_gain_a_over_b_pct": float(100.0 * (bpb_b - bpb_a) / bpb_b),
        "rel_gain_a_over_b_ci95_pct": p73.ci95(rel_pct),
        "sig_a_better_than_b": bool(np.percentile(diff_bpb, 97.5) < 0.0),
    }


def stratified_paired_diff(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    mask: np.ndarray,
    dev_byte_lens: np.ndarray,
    dev_offsets: np.ndarray,
    boot_idx: np.ndarray,
) -> dict:
    """Paired 320-article bootstrap for a position subset defined by boolean mask."""
    n_pos = int(mask.sum())
    tot_bytes = int(dev_byte_lens[mask].sum())
    n_docs = len(dev_offsets) - 1
    art_a = np.zeros(n_docs, dtype=np.float64)
    art_b = np.zeros(n_docs, dtype=np.float64)
    art_by = np.zeros(n_docs, dtype=np.float64)
    for d in range(n_docs):
        s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
        m = mask[s0:s1]
        if m.any():
            art_a[d] = float(loss_a[s0:s1][m].sum())
            art_b[d] = float(loss_b[s0:s1][m].sum())
            art_by[d] = float(dev_byte_lens[s0:s1][m].sum())

    bpb_a = float(art_a.sum() / tot_bytes)
    bpb_b = float(art_b.sum() / tot_bytes)
    b_by = art_by[boot_idx].sum(axis=1)
    valid = b_by > 0
    ba = art_a[boot_idx][valid].sum(axis=1) / b_by[valid]
    bb = art_b[boot_idx][valid].sum(axis=1) / b_by[valid]
    diff_bpb = ba - bb
    rel_pct = 100.0 * (bb - ba) / bb
    return {
        "n_positions": n_pos,
        "pos_fraction": float(n_pos / len(mask)),
        "n_bytes": tot_bytes,
        "hierparent_bpb": bpb_a,
        "hierrand_bpb": bpb_b,
        "diff_hp_minus_hr_bpb": float(bpb_a - bpb_b),
        "diff_hp_minus_hr_ci95_bpb": p73.ci95(diff_bpb),
        "rel_gain_hp_over_hr_pct": float(100.0 * (bpb_b - bpb_a) / bpb_b),
        "rel_gain_hp_over_hr_ci95_pct": p73.ci95(rel_pct),
        "sig_hp_better": bool(np.percentile(diff_bpb, 97.5) < 0.0),
    }


def run_negative_controls_076(
    mode: str,
    net: m76.R3,
    vb: list[bytes],
    rt: dict,
    aux_bin: Path,
    w_bin: Path,
    pe_bin: Path,
    dev_l4: np.ndarray,
    dev_sc: np.ndarray,
    dev_tokens: np.ndarray,
    dev_offsets: np.ndarray,
    tmp_dir: Path,
) -> dict:
    n_dev = len(dev_tokens)
    F2 = dev_l4[:, 1]
    rng = np.random.default_rng(760 + (2 if mode == "hierparent" else 3))
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = dev_l4[np.arange(n_dev), rand_d0]
    M_rand, J_rand = run_r5_eval_mj(mode, aux_bin, w_bin, pe_bin, rand_d0, tmp_dir, f"nc_{mode}_rand")
    max_jf = float(np.abs(J_rand - F2).max())
    max_mi = float(np.abs(M_rand - I_rand).max())

    d_a = np.ones(n_dev, dtype=np.int64)
    d_b = np.ones(n_dev, dtype=np.int64)
    flip_pos = []
    for doc in range(len(dev_offsets) - 1):
        s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
        if s1 - s0 > 20:
            fp = s0 + min(10, (s1 - s0) // 4)
            d_a[fp] = 0
            d_b[fp] = 3
            flip_pos.append((doc, fp, s1))
    M_a, _ = run_r5_eval_mj(mode, aux_bin, w_bin, pe_bin, d_a, tmp_dir, f"nc_{mode}_wa")
    M_b, _ = run_r5_eval_mj(mode, aux_bin, w_bin, pe_bin, d_b, tmp_dir, f"nc_{mode}_wb")
    max_wt = 0.0
    for _, fp, s1 in flip_pos:
        wt = abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum()))
        max_wt = max(max_wt, wt)

    # CPU sequential parity on 3 dev articles (including >600-token doc) + hier entropy parity
    long_doc = next(d for d in range(len(dev_offsets) - 1) if (dev_offsets[d + 1] - dev_offsets[d]) > 600)
    test_docs = [0, 1, long_doc]
    max_cpu_l4 = 0.0
    max_ent_diff = 0.0
    pos_checked = 0
    inv_ln2 = 1.0 / math.log(2.0)
    with torch.no_grad():
        for d_id in test_docs:
            s0, s1 = int(dev_offsets[d_id]), int(dev_offsets[d_id + 1])
            doc_len = s1 - s0
            for ck_i, c0 in enumerate(range(0, doc_len, 512)):
                T = min(512, doc_len - c0)
                g0 = s0 + c0
                x_arr = [0 if (g0 + t == s0) else int(dev_tokens[g0 + t - 1]) for t in range(T)]
                y_arr = [int(dev_tokens[g0 + t]) for t in range(T)]
                x_t = torch.tensor([x_arr], dtype=torch.long)
                seg_t = torch.zeros((1, T), dtype=torch.long)
                pos_t = torch.arange(T, dtype=torch.long).unsqueeze(0)
                if mode == "hierrand":
                    skey = np.full((1, T), d_id * 1024 + ck_i, dtype=np.int64)
                    logits_b, ep, es = m76.forward_r5_rand_sequential(net, x_t, seg_t, pos_t, rt, seg_keys=skey, return_ent=True)
                    logits = logits_b[0]
                    max_ent_diff = max(
                        max_ent_diff,
                        float(np.abs(ep[0] - dev_sc[g0:g0 + T, 5]).max()),
                        float(np.abs(es[0] - dev_sc[g0:g0 + T, 6]).max()),
                    )
                else:
                    logits = model_r5.forward_r5_sequential(net, x_t, seg_t, pos_t, mode, vb)[0]
                lse = torch.logsumexp(logits.double(), dim=-1)
                y_t = torch.tensor(y_arr, dtype=torch.long)
                tgt_l = logits.double()[torch.arange(T), :, y_t]
                ref_bits = ((lse - tgt_l) * inv_ln2).numpy()
                err = float(np.abs(ref_bits - dev_l4[g0:g0 + T]).max())
                max_cpu_l4 = max(max_cpu_l4, err)
                pos_checked += T

    passed = bool(max_jf < TOL_NC and max_mi < TOL_NC and max_wt < TOL_NC and max_cpu_l4 < 3.0e-5 and max_ent_diff < 1e-4)
    print(
        f"  [NC-{mode:10s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} "
        f"|CPU_l4({pos_checked} pos)|={max_cpu_l4:.3e} |H_ent_diff|={max_ent_diff:.3e} PASS={passed}",
        flush=True,
    )
    return {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt_downstream": max_wt,
        "wt_articles_tested": len(flip_pos),
        "cpu_seq_docs": test_docs,
        "cpu_seq_positions": pos_checked,
        "cpu_seq_max_abs_err_l4_bits": max_cpu_l4,
        "cpu_seq_max_abs_err_hier_ent_bits": max_ent_diff,
        "pass": passed,
    }


def eval_selector_budget(
    mode: str,
    sel_name: str,
    b_name: str,
    depths: np.ndarray,
    cal_info: dict,
    dev_l4: np.ndarray,
    c_fixed: np.ndarray,
    c_arm: np.ndarray,
    target_budget: float,
    aux_bin: Path,
    w_bin: Path,
    pe_bin: Path,
    dev_offsets: np.ndarray,
    nb_dev: int,
    boot_idx: np.ndarray,
    boot_bytes: np.ndarray,
    R3_F2_bpb: float,
    boot_R3_F2: np.ndarray,
    tmp_dir: Path,
    pairs: np.ndarray | None = None,
):
    n_dev = len(depths)
    rows = np.arange(n_dev)
    F2_pos = dev_l4[:, 1]
    I_pos = dev_l4[rows, depths]
    M_pos, J_pos = run_r5_eval_mj(mode, aux_bin, w_bin, pe_bin, depths, tmp_dir, f"{mode}_{sel_name}_{b_name}")

    ft = gates.mix(dev_l4, c_fixed, target_budget)
    fmix_bpb = float(ft[0] / nb_dev)
    fmix_pos = (1.0 - ft[3]) * dev_l4[:, ft[1] - 1] + ft[3] * dev_l4[:, ft[2] - 1]
    art_fmix = p73.article_sums(fmix_pos, dev_offsets)
    boot_fmix = art_fmix[boot_idx].sum(axis=1) / boot_bytes

    F2_bpb = float(F2_pos.sum() / nb_dev)
    I_bpb = float(I_pos.sum() / nb_dev)
    M_bpb = float(M_pos.sum() / nb_dev)
    J_bpb = float(J_pos.sum() / nb_dev)

    art_M = p73.article_sums(M_pos, dev_offsets)
    boot_M = art_M[boot_idx].sum(axis=1) / boot_bytes
    b_rel_fmix = 100.0 * (boot_fmix - boot_M) / boot_fmix
    b_rel_r3f2 = 100.0 * (boot_R3_F2 - boot_M) / boot_R3_F2

    # Same-frequency random control (exact mean over 5 permutations; M==I holds structurally!)
    rng_rf = np.random.default_rng(7600 + abs(hash((mode, sel_name, b_name))) % 100000)
    rf_bpbs = []
    for _ in range(5):
        perm_d = rng_rf.permutation(depths)
        rf_bpbs.append(float(dev_l4[rows, perm_d].sum() / nb_dev))
    rand_freq_bpb = float(np.mean(rf_bpbs))

    # Selector FLOPs overhead fraction
    sel_overhead_flops = float((c_arm[rows, depths] - c_fixed[rows, depths]).sum())
    sel_overhead_pct = float(100.0 * sel_overhead_flops / cal_info["actual_flops"])

    swap_m_bits = None
    if pairs is not None:
        sw_d = depths.copy()
        pi, pj = pairs[:, 0], pairs[:, 1]
        sw_d[pi] = depths[pj]
        sw_d[pj] = depths[pi]
        M_sw, _ = run_r5_eval_mj(mode, aux_bin, w_bin, pe_bin, sw_d, tmp_dir, f"{mode}_{sel_name}_{b_name}_swap")
        swap_m_bits = float(M_sw.sum() - M_pos.sum())

    counts = np.bincount(depths, minlength=4)
    res = {
        "fixed_mix_bpb": fmix_bpb,
        "fixed_mix_spec": list(ft),
        "F_fixed2_bpb": F2_bpb,
        "I_bpb": I_bpb,
        "M_bpb": M_bpb,
        "J_bpb": J_bpb,
        "M_minus_I_bpb": float(M_bpb - I_bpb),
        "J_minus_F2_bpb": float(J_bpb - F2_bpb),
        "same_freq_rand_bpb": rand_freq_bpb,
        "M_rel_vs_same_freq_rand_pct": float(100.0 * (rand_freq_bpb - M_bpb) / rand_freq_bpb),
        "M_rel_vs_fixed_mix_pct": float(100.0 * (fmix_bpb - M_bpb) / fmix_bpb),
        "M_rel_vs_fixed_mix_ci95_pct": p73.ci95(b_rel_fmix),
        "sig_beats_own_fmix": bool(np.percentile(b_rel_fmix, 2.5) > 0.0),
        "M_rel_vs_r3_fixed2_pct": float(100.0 * (R3_F2_bpb - M_bpb) / R3_F2_bpb),
        "M_rel_vs_r3_fixed2_ci95_pct": p73.ci95(b_rel_r3f2),
        "sig_beats_r3_fixed2": bool(np.percentile(b_rel_r3f2, 2.5) > 0.0),
        "mean_depth": float((depths + 1).mean()),
        "depth_counts": counts.tolist(),
        "depth_ratios": (counts / float(n_dev)).tolist(),
        "selector_overhead_flops": sel_overhead_flops,
        "selector_overhead_pct": sel_overhead_pct,
        "swap_M_bits": swap_m_bits,
        "calibration_5fold": cal_info,
    }
    return res, art_M, art_fmix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    args = ap.parse_args()

    torch.set_num_threads(8)
    t_start = time.time()

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = m76.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    vb = m76.load_vocab_bytes()
    rt = m76.load_rand_templates(RAND_TPL_BIN)
    tmp_dir = Path(tempfile.mkdtemp(prefix="r5_eval_076_"))

    try:
        vocab_bin = m76.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        # 1. Reference R3 on dev
        net_r3 = load_net(MODEL_R3_PT)
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        r3_dev_pfx = p73.run_extract("r3", w_r3, pe_r3, "dev", tmp_dir)
        _, _, r3_losses, _, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)
        c_r3_fixed = p73.cost_exact("r3", r3_lens, 0, 0, 0)
        r3_fixed2_flops_total = float(c_r3_fixed[:, 1].sum())
        R3_F2_pos = r3_losses[:, 1]
        R3_F2_bpb = float(R3_F2_pos.sum() / nb_dev)
        art_R3_F2 = p73.article_sums(R3_F2_pos, dev_offsets)
        boot_R3_F2 = art_R3_F2[boot_idx].sum(axis=1) / boot_bytes
        r3_fixed_bpb = [float(r3_losses[:, k].sum() / nb_dev) for k in range(4)]
        print(f"[REF-R3] fixed 1..4 bpb = {[round(x, 6) for x in r3_fixed_bpb]} | F2_flops = {r3_fixed2_flops_total:.4e}", flush=True)

        sel_path = WORKDIR / "selectors_076.pt"
        saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu") if args.mode == "replay" else {}
        new_sels = {}

        arms_out = {}
        art_store = {}
        dev_l4_store = {}
        dev_rows_store = {}

        arm_configs = [
            ("hierparent", MODEL_HIERPARENT_PT, vocab_bin, DIR_075 / "train_log_hierparent.json"),
            ("hierrand",   MODEL_HIERRAND_PT,   RAND_TPL_BIN, WORKDIR / "train_log_hierrand.json"),
        ]

        for mode, pt_path, aux_bin, tlog_p in arm_configs:
            print(f"\n==================== Evaluating Backbone: R5-{mode} ====================", flush=True)
            net = load_net(pt_path)
            w_bin, pe_bin = export_r5_weights(net, tmp_dir, mode)

            dev_l4, dev_h1, dev_sc, dev_ent, dev_rows = run_r5_extract(
                mode, aux_bin, w_bin, pe_bin, "dev", n_dev, tmp_dir, mode
            )
            dev_l4_store[mode] = dev_l4
            dev_rows_store[mode] = dev_rows
            w_rows, p_rows, s_rows, n_sopen = dev_rows[:, 0], dev_rows[:, 1], dev_rows[:, 2], dev_rows[:, 3]
            l1_row_red = float(1.0 - (p_rows.sum() + s_rows.sum()) / (2.0 * w_rows.sum()))

            nc_res = run_negative_controls_076(
                mode, net, vb, rt, aux_bin, w_bin, pe_bin, dev_l4, dev_sc, dev_tokens, dev_offsets, tmp_dir
            )
            if not nc_res["pass"]:
                raise RuntimeError(f"Negative control FAILED on R5-{mode}: {nc_res}")

            c_fixed = m76.cost_r5_076(mode, w_rows, p_rows, s_rows, 0, 0, False, False)

            fixed_loops = []
            for k in range(4):
                bpb = float(dev_l4[:, k].sum() / nb_dev)
                mb = float(dev_l4[:, k].mean())
                fixed_loops.append({
                    "k": k + 1,
                    "bpb": bpb,
                    "ppl": float(2.0 ** mb),
                    "delta_vs_r3_bpb": float(bpb - r3_fixed_bpb[k]),
                    "delta_vs_r3_pct": float(100.0 * (bpb - r3_fixed_bpb[k]) / r3_fixed_bpb[k]),
                    "total_flops": float(c_fixed[:, k].sum()),
                    "flops_ratio_vs_r3_same_k": float(c_fixed[:, k].sum() / c_r3_fixed[:, k].sum()),
                })
                print(
                    f"  [FIXED k={k+1}] bpb={bpb:.6f} (vs R3={bpb - r3_fixed_bpb[k]:+.6f}) "
                    f"flops_ratio={fixed_loops[-1]['flops_ratio_vs_r3_same_k']:.4f}",
                    flush=True,
                )

            oracle = {}
            budget_list = [
                ("1.5", float((c_fixed[:, 0] + 0.5 * (c_fixed[:, 1] - c_fixed[:, 0])).sum())),
                ("2.0", float(c_fixed[:, 1].sum())),
                ("2.5", float((c_fixed[:, 1] + 0.5 * (c_fixed[:, 2] - c_fixed[:, 1])).sum())),
                ("eq_r3_f2", r3_fixed2_flops_total),
            ]
            for b_label, budget_val in budget_list:
                ft = gates.mix(dev_l4, c_fixed, budget_val)
                mix_bpb = float(ft[0] / nb_dev)
                true_gains = dev_l4[:, :1] - dev_l4
                _, opt_d, _ = gates.choose(true_gains, c_fixed, budget_val, equalize=True)
                lower_bpb = float(dev_l4[np.arange(n_dev), opt_d].sum() / nb_dev)
                room_pct = float(100.0 * (mix_bpb - lower_bpb) / mix_bpb)
                oracle[b_label] = {
                    "budget_flops": budget_val,
                    "fixed_mix_bpb": mix_bpb,
                    "fixed_mix_spec": list(ft),
                    "oracle_lower_bpb": lower_bpb,
                    "oracle_room_pct": room_pct,
                }
            print(
                f"  [GATE1] oracle@2.0x={oracle['2.0']['oracle_room_pct']:.4f}% "
                f"| eq_r3_f2 fixed_mix={oracle['eq_r3_f2']['fixed_mix_bpb']:.6f} (R3 F2={R3_F2_bpb:.6f})",
                flush=True,
            )

            # Extract train_sel once per backbone if full mode
            tr_l4 = tr_h1 = tr_sc = tr_gains = None
            if args.mode == "full":
                tr_l4, tr_h1, tr_sc, _, _ = run_r5_extract(
                    mode, aux_bin, w_bin, pe_bin, "train_sel", n_train, tmp_dir, mode
                )
                tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)

            edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
            pairs = gates.match(dev_ent, w_rows, dev_doc_ids, classes[dev_prev_tok], edges)
            true_gains_dev = dev_l4[:, :1] - dev_l4

            art_arm = {
                "fixed1": p73.article_sums(dev_l4[:, 0], dev_offsets),
                "fixed2": p73.article_sums(dev_l4[:, 1], dev_offsets),
                "fixed3": p73.article_sums(dev_l4[:, 2], dev_offsets),
                "fixed4": p73.article_sums(dev_l4[:, 3], dev_offsets),
            }
            ft_eq = oracle["eq_r3_f2"]["fixed_mix_spec"]
            fmix_eq_pos = (1.0 - ft_eq[3]) * dev_l4[:, ft_eq[1] - 1] + ft_eq[3] * dev_l4[:, ft_eq[2] - 1]
            art_arm["fmix_eq_r3_f2"] = p73.article_sums(fmix_eq_pos, dev_offsets)

            selectors_out = {}
            for s_idx, (sel_name, spec) in enumerate(SELECTOR_SPECS):
                sel_key = f"{mode}__{sel_name}"
                sc_cols = spec["sc_cols"]
                train_meta = {}
                if args.mode == "full":
                    x_tr = np.concatenate([tr_h1, tr_sc[:, sc_cols]], axis=1).astype(np.float32, copy=False)
                    assert x_tr.shape[1] == spec["in_dim"]
                    mlp, train_meta = p73.train_selector(
                        sel_key, x_tr, tr_gains, hidden=spec["hidden"], epochs=SEL_EPOCHS, seed=SEED_SEL + s_idx
                    )
                    del x_tr
                    new_sels[sel_key] = mlp.state_dict()
                else:
                    mlp = p73.SelectorMLP(spec["in_dim"], spec["hidden"])
                    mlp.load_state_dict(saved_sels[sel_key])
                    mlp.eval()

                x_dev = np.concatenate([dev_h1, dev_sc[:, sc_cols]], axis=1).astype(np.float32, copy=False)
                g_hat = p73.infer_gains(mlp, x_dev)
                del x_dev

                pred_diag = {}
                for k in (1, 2, 3):
                    yt, yp = true_gains_dev[:, k], g_hat[:, k]
                    r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
                    mse = float(np.mean((yt - yp) ** 2))
                    var = float(np.var(yt))
                    pred_diag[f"g{k+1}"] = {"pearson_r": r_val, "r2": float(1.0 - mse / var) if var > 0 else 0.0, "rmse_bits": float(math.sqrt(mse))}

                c_sel = m76.cost_r5_076(
                    mode, w_rows, p_rows, s_rows,
                    spec["in_dim"], spec["hidden"], spec["needs_p1"], spec["needs_hier_ent"]
                )
                budgets_res = {}
                for b_label, budget_val in budget_list:
                    depths, cal_info = calibrate_5fold_budget(g_hat, c_sel, budget_val, dev_doc_ids)
                    bres, art_M, _ = eval_selector_budget(
                        mode, sel_name, b_label, depths, cal_info, dev_l4, c_fixed, c_sel, budget_val,
                        aux_bin, w_bin, pe_bin, dev_offsets, nb_dev, boot_idx, boot_bytes,
                        R3_F2_bpb, boot_R3_F2, tmp_dir,
                        pairs=(pairs if b_label in ("2.0", "eq_r3_f2") else None),
                    )
                    budgets_res[b_label] = bres
                    art_arm[f"M_{sel_name}_{b_label}"] = art_M
                    print(
                        f"  [{mode:10s}|{sel_name:12s}|{b_label:8s}] r2={pred_diag['g2']['pearson_r']:.4f} "
                        f"M={bres['M_bpb']:.6f} vsFmix={bres['M_rel_vs_fixed_mix_pct']:+.4f}% "
                        f"[{bres['M_rel_vs_fixed_mix_ci95_pct'][0]:+.4f},{bres['M_rel_vs_fixed_mix_ci95_pct'][1]:+.4f}] "
                        f"vsR3={bres['M_rel_vs_r3_fixed2_pct']:+.4f}% "
                        f"[{bres['M_rel_vs_r3_fixed2_ci95_pct'][0]:+.4f},{bres['M_rel_vs_r3_fixed2_ci95_pct'][1]:+.4f}] "
                        f"mk={bres['mean_depth']:.3f} selOH={bres['selector_overhead_pct']:.3f}% "
                        f"fR={cal_info['flops_ratio']:.4f}"
                        + (f" swap={bres['swap_M_bits']:+.0f}b" if bres["swap_M_bits"] is not None else ""),
                        flush=True,
                    )

                selectors_out[sel_name] = {
                    "spec": {k: v for k, v in spec.items() if k != "sc_cols"},
                    "train_meta": train_meta,
                    "prediction_diagnostics": pred_diag,
                    "budgets": budgets_res,
                }

            if tr_l4 is not None:
                del tr_l4, tr_h1, tr_sc, tr_gains

            tlog = json.loads(tlog_p.read_text()) if tlog_p.exists() else {}
            arms_out[mode] = {
                "train_log": {
                    "steps": tlog.get("steps"),
                    "tokens": tlog.get("tokens"),
                    "elapsed_s": tlog.get("elapsed_s"),
                    "tok_per_s": tlog.get("tok_per_s"),
                    "final_obj": tlog.get("final_obj"),
                },
                "loop1_row_reduction_dev": l1_row_red,
                "avg_rows_dev": {
                    "word": float(w_rows.mean()),
                    "para": float(p_rows.mean()),
                    "sent": float(s_rows.mean()),
                },
                "negative_controls": nc_res,
                "fixed_loops": fixed_loops,
                "oracle_headroom": oracle,
                "selectors": selectors_out,
            }
            art_store[mode] = art_arm
            del dev_h1, dev_sc, dev_ent

        if args.mode == "full":
            torch.save(new_sels, sel_path)
            print(f"\n[SAVE] Saved all selectors to {sel_path} ({sel_path.stat().st_size:,} bytes)", flush=True)

        # 2. Part 1 Paired Comparisons: R5-HierParent vs R5-HierRand
        print("\n==================== Part 1: R5-HierParent vs R5-HierRand (320 dev articles, 95% CI) ====================", flush=True)
        part1_comp = {
            "fixed1": paired_diff_summary(art_store["hierparent"]["fixed1"], art_store["hierrand"]["fixed1"], nb_dev, boot_idx, boot_bytes),
            "fixed2": paired_diff_summary(art_store["hierparent"]["fixed2"], art_store["hierrand"]["fixed2"], nb_dev, boot_idx, boot_bytes),
            "fixed3": paired_diff_summary(art_store["hierparent"]["fixed3"], art_store["hierrand"]["fixed3"], nb_dev, boot_idx, boot_bytes),
            "fixed4": paired_diff_summary(art_store["hierparent"]["fixed4"], art_store["hierrand"]["fixed4"], nb_dev, boot_idx, boot_bytes),
            "fmix_eq_r3_f2": paired_diff_summary(art_store["hierparent"]["fmix_eq_r3_f2"], art_store["hierrand"]["fmix_eq_r3_f2"], nb_dev, boot_idx, boot_bytes),
            "M_H0_nop1_eq_r3_f2": paired_diff_summary(art_store["hierparent"]["M_H0_nop1_eq_r3_f2"], art_store["hierrand"]["M_H0_nop1_eq_r3_f2"], nb_dev, boot_idx, boot_bytes),
            "hierrand_vs_r3_f2_eq_fmix": paired_diff_summary(art_store["hierrand"]["fmix_eq_r3_f2"], art_R3_F2, nb_dev, boot_idx, boot_bytes),
            "hierparent_vs_r3_f2_eq_fmix": paired_diff_summary(art_store["hierparent"]["fmix_eq_r3_f2"], art_R3_F2, nb_dev, boot_idx, boot_bytes),
        }
        for cname, cdict in part1_comp.items():
            print(
                f"  {cname:30s}: A={cdict['a_bpb']:.6f} B={cdict['b_bpb']:.6f} "
                f"diff={cdict['diff_a_minus_b_bpb']:+.6f} ({cdict['rel_gain_a_over_b_pct']:+.4f}%, "
                f"CI {cdict['rel_gain_a_over_b_ci95_pct'][0]:+.4f}..{cdict['rel_gain_a_over_b_ci95_pct'][1]:+.4f}%) "
                f"sig={cdict['sig_a_better_than_b']}",
                flush=True,
            )

        # 3. Part 1 Stratified Analysis (071 Q3 Mandatory) on fixed-2-loop (and fixed-1-loop)
        print("\n==================== Part 1 Stratified Analysis (071 Q3, Language-Boundary Strata, Fixed-2) ====================", flush=True)
        hp_rows = dev_rows_store["hierparent"]
        hp_w, hp_p, hp_s, hp_sopen = hp_rows[:, 0], hp_rows[:, 1], hp_rows[:, 2], hp_rows[:, 3]
        hp_f2 = dev_l4_store["hierparent"][:, 1]
        hr_f2 = dev_l4_store["hierrand"][:, 1]

        strata_masks = {
            "para_eq_1": (hp_p == 1),
            "para_ge_2": (hp_p >= 2),
            "sent_eq_1": (hp_s == 1),
            "sent_ge_2": (hp_s >= 2),
            "long_open_sent_ge64": (hp_sopen >= 64),
            "normal_open_sent_lt64": (hp_sopen < 64),
            "no_period_chunk_sent1_wge32": (hp_s == 1) & (hp_w >= 32),
            "other_than_no_period_chunk": ~((hp_s == 1) & (hp_w >= 32)),
        }
        stratified = {}
        for sname, smask in strata_masks.items():
            st = stratified_paired_diff(hp_f2, hr_f2, smask, dev_byte_lens, dev_offsets, boot_idx)
            stratified[sname] = st
            print(
                f"  [STRAT {sname:28s}] n={st['n_positions']:6d} ({st['pos_fraction']*100:5.2f}%) "
                f"HP={st['hierparent_bpb']:.6f} HR={st['hierrand_bpb']:.6f} "
                f"diff={st['diff_hp_minus_hr_bpb']:+.6f} ({st['rel_gain_hp_over_hr_pct']:+.4f}%, "
                f"CI {st['rel_gain_hp_over_hr_ci95_pct'][0]:+.4f}..{st['rel_gain_hp_over_hr_ci95_pct'][1]:+.4f}%) "
                f"sig={st['sig_hp_better']}",
                flush=True,
            )

        step0_rep = json.loads((WORKDIR / "step0_report_076.json").read_text()) if (WORKDIR / "step0_report_076.json").exists() else {}
        summary = {
            "date": "2026-12-16",
            "experiment": "v3_p40_r5_ctrl_076",
            "mode": args.mode,
            "colab_ccu": 0.0,
            "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=1)",
            "sealed_test_touched": False,
            "dev_tokens": n_dev,
            "dev_bytes": nb_dev,
            "dev_articles": n_docs,
            "train_sel_tokens": n_train,
            "step0_all_pass": bool(step0_rep.get("all_pass", False)),
            "ref_r3": {
                "fixed_bpb": r3_fixed_bpb,
                "fixed2_bpb": R3_F2_bpb,
                "fixed2_flops_total": r3_fixed2_flops_total,
            },
            "arms": arms_out,
            "part1_comparisons": part1_comp,
            "part1_stratified_fixed2": stratified,
            "eval_elapsed_s": round(time.time() - t_start, 2),
        }

        summary_path = WORKDIR / "summary.json"
        if args.mode == "replay" and summary_path.exists():
            prev = json.loads(summary_path.read_text())
            diffs = []
            for mode in ("hierparent", "hierrand"):
                for k in range(4):
                    diffs.append(abs(prev["arms"][mode]["fixed_loops"][k]["bpb"] - arms_out[mode]["fixed_loops"][k]["bpb"]))
                for sel_name, _ in SELECTOR_SPECS:
                    for bk in ("1.5", "2.0", "2.5", "eq_r3_f2"):
                        for fld in ("fixed_mix_bpb", "I_bpb", "M_bpb", "J_bpb"):
                            diffs.append(abs(
                                prev["arms"][mode]["selectors"][sel_name]["budgets"][bk][fld]
                                - arms_out[mode]["selectors"][sel_name]["budgets"][bk][fld]
                            ))
            max_diff = max(diffs)
            print(f"\n[REPLAY-CHECK] max_bpb_diff vs saved summary.json = {max_diff:.3e}", flush=True)
            assert max_diff < 1e-9, f"Replay mismatch: {max_diff}"
        else:
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"\n[SAVE] Wrote {summary_path} (elapsed={summary['eval_elapsed_s']}s)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
