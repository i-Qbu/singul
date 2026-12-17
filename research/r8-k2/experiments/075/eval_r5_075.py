#!/usr/bin/env python3
"""Consultation 075 (Astra 071 R5 Stage 1):
Comprehensive Evaluator for all 3 R5 arms (R5-FlatSep, R5-HierCount, R5-HierParent)
vs original R3 on full dev (320 articles, 262,299 positions) on Tesla P40 (0.00 CCU).

Evaluates:
1. Mandatory negative controls on ALL 3 arms (arbitrary depth seq => |J-F|<1e-5, |M-I|<1e-5, |w_t|<1e-5)
   + CPU sequential parity on 3 dev articles (including >512-token doc=17).
2. Gate 1: Fixed 1..4 loop bpb, oracle hindsight headroom, exact effective FLOPs (incl. loop-1 P+S reduction).
3. Selector A (hidden=64, 8 epochs, train_sel 1.05M) with 5-fold article-level lambda calibration (+-1% FLOPs)
   at own budgets (1.5x, 2.0x, 2.5x) AND equal-FLOPs budget matching original R3 fixed-2-loop (eq_r3_f2).
4. Paired 320-article bootstrap (2,000 resamples) 95% CIs for:
   - R5-HierParent vs R5-HierCount (pure parent-weight propagation effect)
   - R5-HierParent vs R5-FlatSep   (pure hierarchy effect under memory separation)
   - All 3 R5 arms vs original R3 fixed-2-loop (2.076840 bpb) at fixed-2 and equal-FLOPs.
5. --mode replay verifies exact reproducibility (<1e-9 bpb diff vs saved summary.json).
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

R5_BIN = WORKDIR / "train_r5_p40"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_073))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r5  # noqa: E402
import run_probe_073 as p73  # noqa: E402

D_MODEL = 256
SEED_SEL = 75
BOOT_N = 2000
BOOT_SEED = 20261216
TOL_NC = 1e-5
SEL_IN_DIM = 261   # H1 (256) + 5 scalars [H1_ent, maxp1, margin1, log1p_t, delta1]
SEL_HIDDEN = 64
SEL_EPOCHS = 8


def load_net(pt_path: Path) -> model_r5.R3:
    net = model_r5.R3().float().eval()
    net.load_state_dict(torch.load(pt_path, weights_only=True, map_location="cpu"), strict=True)
    return net


def export_r5_weights(net: model_r5.R3, out_dir: Path, tag: str) -> tuple[Path, Path]:
    w_bin = out_dir / f"{tag}_w.bin"
    pe_bin = out_dir / f"{tag}_pe.bin"
    flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])
    assert len(flat) == model_r5.TOTAL_PARAMS
    flat.tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def run_gpu(cmd: list[str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run(cmd, env=env, check=True)


def run_r5_extract(mode: str, vocab_bin: Path, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(str(pfx) + "_l4.f64")
    p_h1 = Path(str(pfx) + "_h1.f32")
    p_sc = Path(str(pfx) + "_sc.f32")
    p_ent = Path(str(pfx) + "_ent.f64")
    p_rows = Path(str(pfx) + "_rows.i32")
    run_gpu([
        str(R5_BIN), "--extract", mode, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(p_h1, dtype=np.float32).reshape(n_tok, D_MODEL)
    sc = np.fromfile(p_sc, dtype=np.float32).reshape(n_tok, 5)
    ent = np.fromfile(p_ent, dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 3)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows):
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows


def run_r5_eval_mj(mode: str, vocab_bin: Path, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str):
    d_u8 = (depths_0idx.astype(np.uint8) + 1)
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    d_u8.tofile(p_dep)
    run_gpu([
        str(R5_BIN), "--eval-mj", mode, str(vocab_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(p_dep), str(p_m), str(p_j),
    ])
    m = np.fromfile(p_m, dtype=np.float64)
    j = np.fromfile(p_j, dtype=np.float64)
    for p in (p_dep, p_m, p_j):
        p.unlink(missing_ok=True)
    return m, j


def calibrate_5fold_budget(
    g_hat: np.ndarray,
    c_arm: np.ndarray,
    target_budget_total: float,
    doc_ids: np.ndarray,
):
    """5-fold article-level lambda calibration matching target_budget_total (+-1% FLOPs)."""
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


def build_selector_features(h1: np.ndarray, sc5: np.ndarray) -> np.ndarray:
    return np.concatenate([h1, sc5], axis=1).astype(np.float32, copy=False)


def run_negative_controls_arm(
    mode: str,
    net: model_r5.R3,
    vb: list[bytes],
    vocab_bin: Path,
    w_bin: Path,
    pe_bin: Path,
    dev_l4: np.ndarray,
    dev_tokens: np.ndarray,
    dev_offsets: np.ndarray,
    tmp_dir: Path,
) -> dict:
    """Verify structural memory separation on full dev (262,299 positions):
    1. Arbitrary random depth sequence a_t in {1,2,3,4}: |J - F| < 1e-5 AND |M - I| < 1e-5.
    2. Single-position depth flip w_t: flip 1 position per article (1->4), downstream sum diff |w_t| < 1e-5.
    3. CPU sequential parity on 3 dev articles (including >512-token doc).
    """
    n_dev = len(dev_tokens)
    F2 = dev_l4[:, 1]
    rng = np.random.default_rng(750 + model_r5.MODE_TO_INT[mode])
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = dev_l4[np.arange(n_dev), rand_d0]
    M_rand, J_rand = run_r5_eval_mj(mode, vocab_bin, w_bin, pe_bin, rand_d0, tmp_dir, f"nc_{mode}_rand")
    max_jf = float(np.abs(J_rand - F2).max())
    max_mi = float(np.abs(M_rand - I_rand).max())

    # w_t test: all positions at depth=2 (idx 1), except 1 chosen position per article flipped 1 (idx 0) vs 4 (idx 3)
    d_a = np.ones(n_dev, dtype=np.int64)
    d_b = np.ones(n_dev, dtype=np.int64)
    flip_pos = []
    for doc in range(len(dev_offsets) - 1):
        s0, s1 = int(dev_offsets[doc]), int(dev_offsets[doc + 1])
        if s1 - s0 > 20:
            fp = s0 + min(10, (s1 - s0) // 4)
            d_a[fp] = 0  # depth 1
            d_b[fp] = 3  # depth 4
            flip_pos.append((doc, fp, s1))
    M_a, _ = run_r5_eval_mj(mode, vocab_bin, w_bin, pe_bin, d_a, tmp_dir, f"nc_{mode}_wa")
    M_b, _ = run_r5_eval_mj(mode, vocab_bin, w_bin, pe_bin, d_b, tmp_dir, f"nc_{mode}_wb")
    max_wt = 0.0
    for _, fp, s1 in flip_pos:
        # Downstream tokens strictly after fp within same article
        wt = abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum()))
        max_wt = max(max_wt, wt)

    # CPU sequential parity on 3 dev articles (including long doc > 600 tokens)
    long_doc = next(d for d in range(len(dev_offsets) - 1) if (dev_offsets[d + 1] - dev_offsets[d]) > 600)
    test_docs = [0, 1, long_doc]
    max_cpu_l4 = 0.0
    pos_checked = 0
    inv_ln2 = 1.0 / math.log(2.0)
    with torch.no_grad():
        for d_id in test_docs:
            s0, s1 = int(dev_offsets[d_id]), int(dev_offsets[d_id + 1])
            doc_len = s1 - s0
            for c0 in range(0, doc_len, 512):
                T = min(512, doc_len - c0)
                g0 = s0 + c0
                x_arr = [0 if (g0 + t == s0) else int(dev_tokens[g0 + t - 1]) for t in range(T)]
                y_arr = [int(dev_tokens[g0 + t]) for t in range(T)]
                x_t = torch.tensor([x_arr], dtype=torch.long)
                seg_t = torch.zeros((1, T), dtype=torch.long)
                pos_t = torch.arange(T, dtype=torch.long).unsqueeze(0)
                logits = model_r5.forward_r5_sequential(net, x_t, seg_t, pos_t, mode, vb)[0]  # (T, 4, V)
                lse = torch.logsumexp(logits.double(), dim=-1)  # (T, 4)
                y_t = torch.tensor(y_arr, dtype=torch.long)
                tgt_l = logits.double()[torch.arange(T), :, y_t]  # (T, 4)
                ref_bits = ((lse - tgt_l) * inv_ln2).numpy()
                err = float(np.abs(ref_bits - dev_l4[g0:g0 + T]).max())
                max_cpu_l4 = max(max_cpu_l4, err)
                pos_checked += T

    passed = bool(max_jf < TOL_NC and max_mi < TOL_NC and max_wt < TOL_NC and max_cpu_l4 < 3.0e-5)
    print(
        f"  [NC-{mode:10s}] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} "
        f"|CPU_seq(3 docs, {pos_checked} pos)|={max_cpu_l4:.3e} PASS={passed}",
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
        "pass": passed,
    }


def eval_budget_point(
    mode: str,
    b_name: str,
    depths: np.ndarray,
    cal_info: dict,
    dev_l4: np.ndarray,
    c_fixed: np.ndarray,
    target_budget: float,
    vocab_bin: Path,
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
    M_pos, J_pos = run_r5_eval_mj(mode, vocab_bin, w_bin, pe_bin, depths, tmp_dir, f"{mode}_{b_name}")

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

    swap_m_bits = None
    if pairs is not None:
        sw_d = depths.copy()
        pi, pj = pairs[:, 0], pairs[:, 1]
        sw_d[pi] = depths[pj]
        sw_d[pj] = depths[pi]
        M_sw, _ = run_r5_eval_mj(mode, vocab_bin, w_bin, pe_bin, sw_d, tmp_dir, f"{mode}_{b_name}_swap")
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
        "M_rel_vs_fixed_mix_pct": float(100.0 * (fmix_bpb - M_bpb) / fmix_bpb),
        "M_rel_vs_fixed_mix_ci95_pct": p73.ci95(b_rel_fmix),
        "M_rel_vs_r3_fixed2_pct": float(100.0 * (R3_F2_bpb - M_bpb) / R3_F2_bpb),
        "M_rel_vs_r3_fixed2_ci95_pct": p73.ci95(b_rel_r3f2),
        "mean_depth": float((depths + 1).mean()),
        "depth_counts": counts.tolist(),
        "depth_ratios": (counts / float(n_dev)).tolist(),
        "swap_M_bits": swap_m_bits,
        "calibration_5fold": cal_info,
    }
    return res, art_M, art_fmix


def paired_diff_summary(art_a: np.ndarray, art_b: np.ndarray, nb_dev: int, boot_idx: np.ndarray, boot_bytes: np.ndarray):
    """Return A - B in bpb and relative % improvement of A over B: 100*(B - A)/B with 95% CI."""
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

    tr_tokens_t, _ = model_r5.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    vb = model_r5.load_vocab_bytes()
    tmp_dir = Path(tempfile.mkdtemp(prefix="r5_eval_075_"))
    try:
        vocab_bin = model_r5.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        # 1. Extract reference R3 on dev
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

        sel_path = WORKDIR / "selectors_r5_075.pt"
        saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu") if args.mode == "replay" else {}
        new_sels = {}

        arms_out = {}
        art_store = {}  # arm -> dict of article sums for paired comparisons

        for mode in model_r5.VALID_MODES:
            print(f"\n==================== Evaluating Arm: R5-{mode} ====================", flush=True)
            pt_path = WORKDIR / f"model_r5_{mode}_s4096_seed67.pt"
            net = load_net(pt_path)
            w_bin, pe_bin = export_r5_weights(net, tmp_dir, mode)

            # Extract dev
            dev_l4, dev_h1, dev_sc, dev_ent, dev_rows = run_r5_extract(
                mode, vocab_bin, w_bin, pe_bin, "dev", n_dev, tmp_dir, mode
            )
            w_rows = dev_rows[:, 0]
            p_rows = dev_rows[:, 1]
            s_rows = dev_rows[:, 2]
            l1_row_red = float(1.0 - (p_rows.sum() + s_rows.sum()) / (2.0 * w_rows.sum())) if mode != "flatsep" else 0.0

            # Mandatory negative controls + CPU sequential parity
            nc_res = run_negative_controls_arm(
                mode, net, vb, vocab_bin, w_bin, pe_bin, dev_l4, dev_tokens, dev_offsets, tmp_dir
            )
            if not nc_res["pass"]:
                raise RuntimeError(f"Negative control FAILED on R5-{mode}: {nc_res}")

            # Exact FLOPs tables
            c_fixed = model_r5.cost_r5(mode, w_rows, p_rows, s_rows, 0, 0, False)
            c_selA = model_r5.cost_r5(mode, w_rows, p_rows, s_rows, SEL_IN_DIM, SEL_HIDDEN, True)

            # Gate 1: Fixed 1..4 loops + oracle headroom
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
            for b_label, budget_val in [
                ("1.5", float((c_fixed[:, 0] + 0.5 * (c_fixed[:, 1] - c_fixed[:, 0])).sum())),
                ("2.0", float(c_fixed[:, 1].sum())),
                ("2.5", float((c_fixed[:, 1] + 0.5 * (c_fixed[:, 2] - c_fixed[:, 1])).sum())),
                ("eq_r3_f2", r3_fixed2_flops_total),
            ]:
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

            # Selector A training (full) or loading (replay)
            train_meta = {}
            if args.mode == "full":
                tr_l4, tr_h1, tr_sc, _, _ = run_r5_extract(
                    mode, vocab_bin, w_bin, pe_bin, "train_sel", n_train, tmp_dir, mode
                )
                tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)
                x_tr = build_selector_features(tr_h1, tr_sc)
                mlp, train_meta = p73.train_selector(f"A_{mode}", x_tr, tr_gains, hidden=SEL_HIDDEN, epochs=SEL_EPOCHS, seed=SEED_SEL)
                del tr_l4, tr_h1, tr_sc, tr_gains, x_tr
                new_sels[mode] = mlp.state_dict()
            else:
                mlp = p73.SelectorMLP(SEL_IN_DIM, SEL_HIDDEN)
                mlp.load_state_dict(saved_sels[mode])
                mlp.eval()

            x_dev = build_selector_features(dev_h1, dev_sc)
            g_hat = p73.infer_gains(mlp, x_dev)
            del x_dev

            true_gains_dev = dev_l4[:, :1] - dev_l4
            pred_diag = {}
            for k in (1, 2, 3):
                yt, yp = true_gains_dev[:, k], g_hat[:, k]
                r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
                mse = float(np.mean((yt - yp) ** 2))
                var = float(np.var(yt))
                pred_diag[f"g{k+1}"] = {"pearson_r": r_val, "r2": float(1.0 - mse / var) if var > 0 else 0.0, "rmse_bits": float(math.sqrt(mse))}

            edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
            pairs = gates.match(dev_ent, w_rows, dev_doc_ids, classes[dev_prev_tok], edges)

            budgets_res = {}
            art_arm = {
                "fixed1": p73.article_sums(dev_l4[:, 0], dev_offsets),
                "fixed2": p73.article_sums(dev_l4[:, 1], dev_offsets),
                "fixed3": p73.article_sums(dev_l4[:, 2], dev_offsets),
                "fixed4": p73.article_sums(dev_l4[:, 3], dev_offsets),
            }
            for b_label, budget_val in [
                ("1.5", oracle["1.5"]["budget_flops"]),
                ("2.0", oracle["2.0"]["budget_flops"]),
                ("2.5", oracle["2.5"]["budget_flops"]),
                ("eq_r3_f2", r3_fixed2_flops_total),
            ]:
                depths, cal_info = calibrate_5fold_budget(g_hat, c_selA, budget_val, dev_doc_ids)
                bres, art_M, art_fmix = eval_budget_point(
                    mode, b_label, depths, cal_info, dev_l4, c_fixed, budget_val,
                    vocab_bin, w_bin, pe_bin, dev_offsets, nb_dev, boot_idx, boot_bytes,
                    R3_F2_bpb, boot_R3_F2, tmp_dir,
                    pairs=(pairs if b_label in ("2.0", "eq_r3_f2") else None),
                )
                budgets_res[b_label] = bres
                art_arm[f"M_{b_label}"] = art_M
                art_arm[f"fmix_{b_label}"] = art_fmix
                print(
                    f"  [SEL-A {b_label:8s}] r(g2)={pred_diag['g2']['pearson_r']:.4f} "
                    f"| Fmix={bres['fixed_mix_bpb']:.6f} M={bres['M_bpb']:.6f} "
                    f"({bres['M_rel_vs_fixed_mix_pct']:+.4f}% vs own Fmix, CI {bres['M_rel_vs_fixed_mix_ci95_pct'][0]:+.4f}..{bres['M_rel_vs_fixed_mix_ci95_pct'][1]:+.4f}; "
                    f"{bres['M_rel_vs_r3_fixed2_pct']:+.4f}% vs R3-F2) "
                    f"| flops={cal_info['flops_ratio']:.4f} mean_k={bres['mean_depth']:.3f}"
                    + (f" swapM={bres['swap_M_bits']:+.1f}b" if bres["swap_M_bits"] is not None else ""),
                    flush=True,
                )

            tlog_p = WORKDIR / f"train_log_{mode}.json"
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
                "selector_A": {
                    "train_meta": train_meta,
                    "prediction_diagnostics": pred_diag,
                    "budgets": budgets_res,
                },
            }
            art_store[mode] = art_arm
            del dev_l4, dev_h1, dev_sc, dev_ent, dev_rows

        if args.mode == "full":
            torch.save(new_sels, sel_path)
            print(f"\n[SAVE] Saved all 3 arm selectors to {sel_path} ({sel_path.stat().st_size:,} bytes)", flush=True)

        # 2. Core Paired Comparisons (95% CI across 320 dev articles)
        print("\n==================== Core Paired Comparisons (320 dev articles, 95% CI) ====================", flush=True)
        comp = {
            "hierparent_vs_hiercount": {
                "fixed1": paired_diff_summary(art_store["hierparent"]["fixed1"], art_store["hiercount"]["fixed1"], nb_dev, boot_idx, boot_bytes),
                "fixed2": paired_diff_summary(art_store["hierparent"]["fixed2"], art_store["hiercount"]["fixed2"], nb_dev, boot_idx, boot_bytes),
                "fixed3": paired_diff_summary(art_store["hierparent"]["fixed3"], art_store["hiercount"]["fixed3"], nb_dev, boot_idx, boot_bytes),
                "fixed4": paired_diff_summary(art_store["hierparent"]["fixed4"], art_store["hiercount"]["fixed4"], nb_dev, boot_idx, boot_bytes),
                "closed_loop_M_2_0": paired_diff_summary(art_store["hierparent"]["M_2.0"], art_store["hiercount"]["M_2.0"], nb_dev, boot_idx, boot_bytes),
                "closed_loop_M_eq_r3_f2": paired_diff_summary(art_store["hierparent"]["M_eq_r3_f2"], art_store["hiercount"]["M_eq_r3_f2"], nb_dev, boot_idx, boot_bytes),
            },
            "hierparent_vs_flatsep": {
                "fixed1": paired_diff_summary(art_store["hierparent"]["fixed1"], art_store["flatsep"]["fixed1"], nb_dev, boot_idx, boot_bytes),
                "fixed2": paired_diff_summary(art_store["hierparent"]["fixed2"], art_store["flatsep"]["fixed2"], nb_dev, boot_idx, boot_bytes),
                "fmix_eq_r3_f2": paired_diff_summary(art_store["hierparent"]["fmix_eq_r3_f2"], art_store["flatsep"]["fmix_eq_r3_f2"], nb_dev, boot_idx, boot_bytes),
                "closed_loop_M_2_0": paired_diff_summary(art_store["hierparent"]["M_2.0"], art_store["flatsep"]["M_2.0"], nb_dev, boot_idx, boot_bytes),
                "closed_loop_M_eq_r3_f2": paired_diff_summary(art_store["hierparent"]["M_eq_r3_f2"], art_store["flatsep"]["M_eq_r3_f2"], nb_dev, boot_idx, boot_bytes),
            },
            "vs_r3_fixed2": {
                mode: {
                    "fixed2": paired_diff_summary(art_store[mode]["fixed2"], art_R3_F2, nb_dev, boot_idx, boot_bytes),
                    "fmix_eq_r3_f2": paired_diff_summary(art_store[mode]["fmix_eq_r3_f2"], art_R3_F2, nb_dev, boot_idx, boot_bytes),
                    "closed_loop_M_eq_r3_f2": paired_diff_summary(art_store[mode]["M_eq_r3_f2"], art_R3_F2, nb_dev, boot_idx, boot_bytes),
                }
                for mode in model_r5.VALID_MODES
            },
        }
        for cname, cdict in [
            ("HierParent vs HierCount (F2)", comp["hierparent_vs_hiercount"]["fixed2"]),
            ("HierParent vs HierCount (M@2.0)", comp["hierparent_vs_hiercount"]["closed_loop_M_2_0"]),
            ("HierParent vs HierCount (M@eqR3F2)", comp["hierparent_vs_hiercount"]["closed_loop_M_eq_r3_f2"]),
            ("HierParent vs FlatSep (F2)", comp["hierparent_vs_flatsep"]["fixed2"]),
            ("HierParent vs FlatSep (M@eqR3F2)", comp["hierparent_vs_flatsep"]["closed_loop_M_eq_r3_f2"]),
            ("HierParent vs R3-F2 (M@eqR3F2)", comp["vs_r3_fixed2"]["hierparent"]["closed_loop_M_eq_r3_f2"]),
            ("FlatSep vs R3-F2 (M@eqR3F2)", comp["vs_r3_fixed2"]["flatsep"]["closed_loop_M_eq_r3_f2"]),
        ]:
            print(
                f"  {cname:36s}: A={cdict['a_bpb']:.6f} B={cdict['b_bpb']:.6f} "
                f"diff={cdict['diff_a_minus_b_bpb']:+.6f} ({cdict['rel_gain_a_over_b_pct']:+.4f}%, "
                f"CI {cdict['rel_gain_a_over_b_ci95_pct'][0]:+.4f}..{cdict['rel_gain_a_over_b_ci95_pct'][1]:+.4f}%) "
                f"sig={cdict['sig_a_better_than_b']}",
                flush=True,
            )

        step0_report = json.loads((WORKDIR / "step0_parity_report.json").read_text()) if (WORKDIR / "step0_parity_report.json").exists() else {}
        summary = {
            "date": "2026-12-16",
            "experiment": "v3_p40_r5_stage1_075",
            "mode": args.mode,
            "colab_ccu": 0.0,
            "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=1)",
            "sealed_test_touched": False,
            "dev_tokens": n_dev,
            "dev_bytes": nb_dev,
            "dev_articles": n_docs,
            "train_sel_tokens": n_train,
            "step0_all_pass": bool(step0_report.get("all_pass", False)),
            "ref_r3": {
                "fixed_bpb": r3_fixed_bpb,
                "fixed2_bpb": R3_F2_bpb,
                "fixed2_flops_total": r3_fixed2_flops_total,
            },
            "arms": arms_out,
            "comparisons": comp,
            "eval_elapsed_s": round(time.time() - t_start, 2),
        }

        summary_path = WORKDIR / "summary.json"
        if args.mode == "replay" and summary_path.exists():
            prev = json.loads(summary_path.read_text())
            diffs = []
            for mode in model_r5.VALID_MODES:
                for k in range(4):
                    diffs.append(abs(prev["arms"][mode]["fixed_loops"][k]["bpb"] - arms_out[mode]["fixed_loops"][k]["bpb"]))
                for bk in ("1.5", "2.0", "2.5", "eq_r3_f2"):
                    for fld in ("fixed_mix_bpb", "I_bpb", "M_bpb", "J_bpb"):
                        diffs.append(abs(
                            prev["arms"][mode]["selector_A"]["budgets"][bk][fld]
                            - arms_out[mode]["selector_A"]["budgets"][bk][fld]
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
