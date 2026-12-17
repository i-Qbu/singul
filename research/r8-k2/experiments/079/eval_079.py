#!/usr/bin/env python3
"""079 (R7-HNet) Full Dev 320-Article Evaluation & Replay on P40 GPU 0 (CUDA_VISIBLE_DEVICES=0):
- Evaluates R7-HNet (universal causal learned boundaries via H-Net adjacent similarity + EMA smoothing)
  against R5-HierRand (076), R5-HierParent (075), R6a-fix (077), and original R3 fixed-2-loop (2.076840 bpb).
- Uses EXACT 076 post-hoc strata labels (derived from R5-HierParent boundary mask).
- Measures loop-1 row reduction, fixed 1..4 loops, equal-FLOPs (eq_r3_f2) with exact H-Net boundary-head
  & EMA FLOPs included, H0_nop1_hier closed-loop M, and negative controls.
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

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
DIR_073 = Path(__file__).resolve().parent.parent / "073"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_076 = Path(__file__).resolve().parent.parent / "076"
DIR_077 = Path(__file__).resolve().parent.parent / "077"
WORKDIR = Path(__file__).resolve().parent

BIN_076 = DIR_076 / "train_r5_076"
BIN_077 = DIR_077 / "train_r6a_077"
BIN_079 = WORKDIR / "train_r7_hnet_079"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"
MODEL_HIERPARENT_PT = DIR_075 / "model_r5_hierparent_s4096_seed67.pt"
MODEL_HIERRAND_PT = DIR_076 / "model_r5_hierrand_s4096_seed67.pt"
MODEL_R6A_FIX_PT = DIR_077 / "model_r6a_fix_s4096_seed67.pt"
RAND_TPL_BIN = DIR_076 / "rand_templates_train_main.bin"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
sys.path.insert(0, str(DIR_073))
sys.path.insert(0, str(DIR_075))
sys.path.insert(0, str(DIR_076))
sys.path.insert(0, str(DIR_077))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import model_r5_076 as m76  # noqa: E402
import model_r6a_077 as m77  # noqa: E402
import model_r7_hnet_079 as m79  # noqa: E402
import run_probe_073 as p73  # noqa: E402
import eval_076 as e76  # noqa: E402

D_MODEL = 256
SEED_SEL = 79
BOOT_N = 2000
BOOT_SEED = 20261216
SEL_EPOCHS = 8
H0_HIER_SPEC = {"in_dim": 260, "hidden": 64, "needs_p1": False, "needs_hier_ent": True, "sc_cols": [3, 4, 5, 6]}


def run_gpu0(cmd: list[str]):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run(cmd, env=env, check=True)


def run_r3_extract_gpu0(w_bin: Path, pe_bin: Path, split_name: str, out_dir: Path):
    assert split_name in ("train_sel", "dev"), f"Forbidden split: {split_name}"
    out_pfx = out_dir / f"r3_{split_name}"
    run_gpu0([
        str(p73.ENGINE_BIN), "--extract", "r3",
        str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split_name),
        str(out_pfx),
    ])
    return out_pfx


def run_r5_extract_gpu0(mode: str, aux_bin: Path, w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(str(pfx) + "_l4.f64")
    p_h1 = Path(str(pfx) + "_h1.f32")
    p_sc = Path(str(pfx) + "_sc.f32")
    p_ent = Path(str(pfx) + "_ent.f64")
    p_rows = Path(str(pfx) + "_rows.i32")
    run_gpu0([
        str(BIN_076), "--extract", mode, str(aux_bin), str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows):
        p.unlink(missing_ok=True)
    return l4, rows


def run_r6a_extract_gpu0(w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(str(pfx) + "_l4.f64")
    p_h1 = Path(str(pfx) + "_h1.f32")
    p_sc = Path(str(pfx) + "_sc.f32")
    p_ent = Path(str(pfx) + "_ent.f64")
    p_rows = Path(str(pfx) + "_rows.i32")
    p_cls = Path(str(pfx) + "_cls.u8")
    run_gpu0([
        str(BIN_077), "--extract-r6a", str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_cls),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows, p_cls):
        p.unlink(missing_ok=True)
    return l4, rows


def run_r7_extract(w_bin: Path, pe_bin: Path, split: str, n_tok: int, tmp_dir: Path, tag: str):
    pfx = tmp_dir / f"ext_{tag}_{split}"
    p_l4 = Path(str(pfx) + "_l4.f64")
    p_h1 = Path(str(pfx) + "_h1.f32")
    p_sc = Path(str(pfx) + "_sc.f32")
    p_ent = Path(str(pfx) + "_ent.f64")
    p_rows = Path(str(pfx) + "_rows.i32")
    p_cls = Path(str(pfx) + "_cls.u8")
    run_gpu0([
        str(BIN_079), "--extract-r7", str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split),
        str(p_l4), str(p_h1), str(p_sc), str(p_ent), str(p_rows), str(p_cls),
    ])
    l4 = np.fromfile(p_l4, dtype=np.float64).reshape(n_tok, 4)
    h1 = np.fromfile(p_h1, dtype=np.float32).reshape(n_tok, D_MODEL)
    sc = np.fromfile(p_sc, dtype=np.float32).reshape(n_tok, 7)
    ent = np.fromfile(p_ent, dtype=np.float64).reshape(n_tok)
    rows = np.fromfile(p_rows, dtype=np.int32).reshape(n_tok, 4)
    cls = np.fromfile(p_cls, dtype=np.uint8).reshape(n_tok)
    for p in (p_l4, p_h1, p_sc, p_ent, p_rows, p_cls):
        p.unlink(missing_ok=True)
    return l4, h1, sc, ent, rows, cls


def run_r7_eval_mj(w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, tmp_dir: Path, tag: str):
    p_dep = tmp_dir / f"dep_{tag}.u8"
    p_m = tmp_dir / f"m_{tag}.f64"
    p_j = tmp_dir / f"j_{tag}.f64"
    (depths_0idx.astype(np.uint8) + 1).tofile(p_dep)
    run_gpu0([
        str(BIN_079), "--eval-mj-r7", str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(p_dep), str(p_m), str(p_j),
    ])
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


def run_negative_controls_r7(
    net: m79.R7HNet, w_bin: Path, pe_bin: Path, dev_l4: np.ndarray,
    dev_tokens: np.ndarray, dev_offsets: np.ndarray, tmp_dir: Path,
) -> dict:
    n_dev = len(dev_tokens)
    F2 = dev_l4[:, 1]
    rng = np.random.default_rng(7909)
    rand_d0 = rng.integers(0, 4, size=n_dev, dtype=np.int64)
    I_rand = dev_l4[np.arange(n_dev), rand_d0]
    M_rand, J_rand = run_r7_eval_mj(w_bin, pe_bin, rand_d0, tmp_dir, "nc_rand")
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
    M_a, _ = run_r7_eval_mj(w_bin, pe_bin, d_a, tmp_dir, "nc_wa")
    M_b, _ = run_r7_eval_mj(w_bin, pe_bin, d_b, tmp_dir, "nc_wb")
    max_wt = max(abs(float(M_a[fp + 1:s1].sum() - M_b[fp + 1:s1].sum())) for _, fp, s1 in flip_pos)

    # CPU sequential parity on 3 dev articles (including >600-token doc)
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
                z_bot, p1, p2, pf, pc, wk, wv = m79.forward_r7_bottom_and_head(net, x_t, seg_t, pos_t)
                cls_np = m79.hard_close_from_probs(p1, p2)
                logits = m79.forward_r7_upper_sequential(net, z_bot, wk, wv, seg_t, pf, pc, cls_np)[0]
                lse = torch.logsumexp(logits.double(), dim=-1)
                y_t = torch.tensor(y_arr, dtype=torch.long)
                tgt_l = logits.double()[torch.arange(T), :, y_t]
                ref_bits = ((lse - tgt_l) * inv_ln2).numpy()
                max_cpu_l4 = max(max_cpu_l4, float(np.abs(ref_bits - dev_l4[g0:g0 + T]).max()))
                pos_checked += T

    passed = bool(max_jf == 0.0 and max_mi == 0.0 and max_wt == 0.0 and max_cpu_l4 < 1e-4)
    print(
        f"  [NC-r7] |J-F|={max_jf:.3e} |M-I|={max_mi:.3e} |w_t|={max_wt:.3e} "
        f"|CPU_l4({pos_checked} pos)|={max_cpu_l4:.3e} PASS={passed}",
        flush=True,
    )
    return {
        "max_abs_J_minus_F": max_jf,
        "max_abs_M_minus_I": max_mi,
        "max_abs_wt_downstream": max_wt,
        "cpu_seq_docs": test_docs,
        "cpu_seq_positions": pos_checked,
        "cpu_seq_max_abs_err_l4_bits": max_cpu_l4,
        "pass": passed,
    }


def stratified_pair(loss_a, loss_b, mask, dev_byte_lens, dev_offsets, boot_idx):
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
    rel_pct = 100.0 * (bb - ba) / bb
    return {
        "n_positions": n_pos,
        "pos_fraction": float(n_pos / len(mask)),
        "n_bytes": tot_bytes,
        "a_bpb": bpb_a,
        "b_bpb": bpb_b,
        "diff_a_minus_b_bpb": float(bpb_a - bpb_b),
        "rel_gain_a_over_b_pct": float(100.0 * (bpb_b - bpb_a) / bpb_b),
        "rel_gain_a_over_b_ci95_pct": p73.ci95(rel_pct),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "replay"], required=True)
    ap.add_argument("--model-pt", type=str, default=str(WORKDIR / "model_r7_hnet_s4096_seed67.pt"))
    ap.add_argument("--train-log", type=str, default=str(WORKDIR / "train_log_r7_hnet.json"))
    ap.add_argument("--out-summary", type=str, default=str(WORKDIR / "summary.json"))
    ap.add_argument("--sel-pt", type=str, default=str(WORKDIR / "selectors_079.pt"))
    args = ap.parse_args()

    torch.set_num_threads(8)
    t_start = time.time()

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    tr_tokens_t, _ = m79.read(ROOT_068 / "ranked", "train_sel")
    n_train = len(tr_tokens_t)
    del tr_tokens_t

    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    vb = m76.load_vocab_bytes()
    tmp_dir = Path(tempfile.mkdtemp(prefix="r7_eval_079_"))

    try:
        vocab_bin = m76.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)

        # 1. Reference R3 on dev (GPU 0)
        net_r3 = e76.load_net(MODEL_R3_PT)
        w_r3, pe_r3 = p73.export_weights(net_r3, tmp_dir, "r3", is_r3=True)
        r3_dev_pfx = run_r3_extract_gpu0(w_r3, pe_r3, "dev", tmp_dir)
        _, _, r3_losses, _, r3_lens = p73.load_extracted(r3_dev_pfx, n_dev)
        c_r3_fixed = p73.cost_exact("r3", r3_lens, 0, 0, 0)
        r3_fixed2_flops_total = float(c_r3_fixed[:, 1].sum())
        R3_F2_bpb = float(r3_losses[:, 1].sum() / nb_dev)
        art_R3_F2 = p73.article_sums(r3_losses[:, 1], dev_offsets)
        boot_R3_F2 = art_R3_F2[boot_idx].sum(axis=1) / boot_bytes
        r3_fixed_bpb = [float(r3_losses[:, k].sum() / nb_dev) for k in range(4)]

        # 2. Reference R5-HierParent, R5-HierRand, R6a-fix on dev (GPU 0)
        net_hp = e76.load_net(MODEL_HIERPARENT_PT)
        w_hp, pe_hp = e76.export_r5_weights(net_hp, tmp_dir, "hp")
        hp_l4, hp_rows = run_r5_extract_gpu0("hierparent", vocab_bin, w_hp, pe_hp, "dev", n_dev, tmp_dir, "hp")
        c_hp = m76.cost_r5_076("hierparent", hp_rows[:, 0], hp_rows[:, 1], hp_rows[:, 2], 0, 0, False, False)
        ft_hp = gates.mix(hp_l4, c_hp, r3_fixed2_flops_total)
        hp_fmix_pos = (1.0 - ft_hp[3]) * hp_l4[:, ft_hp[1] - 1] + ft_hp[3] * hp_l4[:, ft_hp[2] - 1]

        net_hr = e76.load_net(MODEL_HIERRAND_PT)
        w_hr, pe_hr = e76.export_r5_weights(net_hr, tmp_dir, "hr")
        hr_l4, hr_rows = run_r5_extract_gpu0("hierrand", RAND_TPL_BIN, w_hr, pe_hr, "dev", n_dev, tmp_dir, "hr")
        c_hr = m76.cost_r5_076("hierrand", hr_rows[:, 0], hr_rows[:, 1], hr_rows[:, 2], 0, 0, False, False)
        ft_hr = gates.mix(hr_l4, c_hr, r3_fixed2_flops_total)
        hr_fmix_pos = (1.0 - ft_hr[3]) * hr_l4[:, ft_hr[1] - 1] + ft_hr[3] * hr_l4[:, ft_hr[2] - 1]

        net_r6a = m77.R6a(seed=67).float().eval()
        net_r6a.load_state_dict(torch.load(MODEL_R6A_FIX_PT, weights_only=True, map_location="cpu"), strict=True)
        w_r6a = tmp_dir / "r6a_w.bin"
        pe_r6a = tmp_dir / "r6a_pe.bin"
        net_r6a.flat_params_np().tofile(w_r6a)
        net_r6a.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_r6a)
        r6a_l4, r6a_rows = run_r6a_extract_gpu0(w_r6a, pe_r6a, "dev", n_dev, tmp_dir, "r6afix")
        c_r6a = m77.cost_r6a(r6a_rows[:, 0], r6a_rows[:, 1], r6a_rows[:, 2], 0, 0, False, False)
        ft_r6a = gates.mix(r6a_l4, c_r6a, r3_fixed2_flops_total)
        r6a_fmix_pos = (1.0 - ft_r6a[3]) * r6a_l4[:, ft_r6a[1] - 1] + ft_r6a[3] * r6a_l4[:, ft_r6a[2] - 1]

        # 3. Extract R7-HNet on dev (GPU 0)
        model_pt = Path(args.model_pt)
        net_r7 = m79.R7HNet(seed=67).float().eval()
        net_r7.load_state_dict(torch.load(model_pt, weights_only=True, map_location="cpu"), strict=True)
        w_r7 = tmp_dir / "r7_w.bin"
        pe_r7 = tmp_dir / "r7_pe.bin"
        net_r7.flat_params_np().tofile(w_r7)
        net_r7.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_r7)

        r7_l4, r7_h1, r7_sc, r7_ent, r7_rows, r7_cls = run_r7_extract(w_r7, pe_r7, "dev", n_dev, tmp_dir, "r7")
        bstats = compute_boundary_stats_from_cls(r7_cls, dev_offsets, r7_rows)
        print(
            f"[R7-HNET-DEV-BOUNDARY] fine={bstats['fine_rate']*100:.2f}% coarse={bstats['coarse_rate']*100:.2f}% "
            f"fine_only={bstats['fine_only_rate']*100:.2f}% P+S={bstats['avg_P_plus_S']:.2f} "
            f"row_red={bstats['loop1_row_reduction']*100:.2f}% maxF={bstats['max_span_fine']} p95F={bstats['p95_span_fine']:.0f} "
            f"maxC={bstats['max_span_coarse']} p95C={bstats['p95_span_coarse']:.0f}",
            flush=True,
        )

        nc_res = run_negative_controls_r7(net_r7, w_r7, pe_r7, r7_l4, dev_tokens, dev_offsets, tmp_dir)
        if not nc_res["pass"]:
            raise RuntimeError(f"Negative control FAILED on R7-HNet: {nc_res}")

        w_rows, p_rows, s_rows = r7_rows[:, 0], r7_rows[:, 1], r7_rows[:, 2]
        c_fixed = m79.cost_r7_hnet(w_rows, p_rows, s_rows, 0, 0, False, False)

        fixed_loops = []
        for k in range(4):
            bpb = float(r7_l4[:, k].sum() / nb_dev)
            fixed_loops.append({
                "k": k + 1,
                "bpb": bpb,
                "ppl": float(2.0 ** float(r7_l4[:, k].mean())),
                "delta_vs_r3_bpb": float(bpb - r3_fixed_bpb[k]),
                "delta_vs_r3_pct": float(100.0 * (bpb - r3_fixed_bpb[k]) / r3_fixed_bpb[k]),
                "total_flops": float(c_fixed[:, k].sum()),
                "flops_ratio_vs_r3_same_k": float(c_fixed[:, k].sum() / c_r3_fixed[:, k].sum()),
            })
            print(f"  [R7 FIXED k={k+1}] bpb={bpb:.6f} (vs R3={bpb - r3_fixed_bpb[k]:+.6f}) flops_ratio={fixed_loops[-1]['flops_ratio_vs_r3_same_k']:.4f}", flush=True)

        budget_list = [
            ("1.5", float((c_fixed[:, 0] + 0.5 * (c_fixed[:, 1] - c_fixed[:, 0])).sum())),
            ("2.0", float(c_fixed[:, 1].sum())),
            ("2.5", float((c_fixed[:, 1] + 0.5 * (c_fixed[:, 2] - c_fixed[:, 1])).sum())),
            ("eq_r3_f2", r3_fixed2_flops_total),
        ]
        oracle = {}
        for b_label, budget_val in budget_list:
            ft = gates.mix(r7_l4, c_fixed, budget_val)
            mix_bpb = float(ft[0] / nb_dev)
            true_gains = r7_l4[:, :1] - r7_l4
            _, opt_d, _ = gates.choose(true_gains, c_fixed, budget_val, equalize=True)
            lower_bpb = float(r7_l4[np.arange(n_dev), opt_d].sum() / nb_dev)
            oracle[b_label] = {
                "budget_flops": budget_val,
                "fixed_mix_bpb": mix_bpb,
                "fixed_mix_spec": list(ft),
                "oracle_lower_bpb": lower_bpb,
                "oracle_room_pct": float(100.0 * (mix_bpb - lower_bpb) / mix_bpb),
            }
        ft_r7 = oracle["eq_r3_f2"]["fixed_mix_spec"]
        r7_fmix_pos = (1.0 - ft_r7[3]) * r7_l4[:, ft_r7[1] - 1] + ft_r7[3] * r7_l4[:, ft_r7[2] - 1]
        print(
            f"  [R7 EQ_R3_F2] fixed_mix={oracle['eq_r3_f2']['fixed_mix_bpb']:.6f} | "
            f"HP={ft_hp[0]/nb_dev:.6f} | HR={ft_hr[0]/nb_dev:.6f} | R6a-fix={ft_r6a[0]/nb_dev:.6f} | R3={R3_F2_bpb:.6f}",
            flush=True,
        )

        # 4. Paired comparisons (overall fixed-2 & eq_r3_f2)
        art_r7_f2 = p73.article_sums(r7_l4[:, 1], dev_offsets)
        art_hp_f2 = p73.article_sums(hp_l4[:, 1], dev_offsets)
        art_hr_f2 = p73.article_sums(hr_l4[:, 1], dev_offsets)
        art_r6a_f2 = p73.article_sums(r6a_l4[:, 1], dev_offsets)
        art_r7_fmix = p73.article_sums(r7_fmix_pos, dev_offsets)
        art_hp_fmix = p73.article_sums(hp_fmix_pos, dev_offsets)
        art_hr_fmix = p73.article_sums(hr_fmix_pos, dev_offsets)
        art_r6a_fmix = p73.article_sums(r6a_fmix_pos, dev_offsets)

        overall_comp = {
            "r7_vs_hierrand_fixed2": e76.paired_diff_summary(art_r7_f2, art_hr_f2, nb_dev, boot_idx, boot_bytes),
            "r7_vs_hierparent_fixed2": e76.paired_diff_summary(art_r7_f2, art_hp_f2, nb_dev, boot_idx, boot_bytes),
            "r7_vs_r6afix_fixed2": e76.paired_diff_summary(art_r7_f2, art_r6a_f2, nb_dev, boot_idx, boot_bytes),
            "r7_vs_hierrand_fmix_eq_r3_f2": e76.paired_diff_summary(art_r7_fmix, art_hr_fmix, nb_dev, boot_idx, boot_bytes),
            "r7_vs_hierparent_fmix_eq_r3_f2": e76.paired_diff_summary(art_r7_fmix, art_hp_fmix, nb_dev, boot_idx, boot_bytes),
            "r7_vs_r6afix_fmix_eq_r3_f2": e76.paired_diff_summary(art_r7_fmix, art_r6a_fmix, nb_dev, boot_idx, boot_bytes),
            "r7_vs_r3_f2_eq_fmix": e76.paired_diff_summary(art_r7_fmix, art_R3_F2, nb_dev, boot_idx, boot_bytes),
        }
        print("\n==================== Overall Comparisons (320 dev articles, 95% CI) ====================", flush=True)
        for k, v in overall_comp.items():
            ci = v["rel_gain_a_over_b_ci95_pct"]
            print(f"  {k:34s}: A={v['a_bpb']:.6f} B={v['b_bpb']:.6f} rel={v['rel_gain_a_over_b_pct']:+.4f}% [{ci[0]:+.4f}, {ci[1]:+.4f}]", flush=True)

        # 5. Exact 076 Post-hoc Strata
        hp_w, hp_p, hp_s, hp_sopen = hp_rows[:, 0], hp_rows[:, 1], hp_rows[:, 2], hp_rows[:, 3]
        strata_masks = {
            "all": np.ones(n_dev, dtype=bool),
            "normal_open_sent_lt64": (hp_sopen < 64),
            "long_open_sent_ge64": (hp_sopen >= 64),
            "no_period_chunk_sent1_wge32": (hp_s == 1) & (hp_w >= 32),
            "para_ge_2": (hp_p >= 2),
            "para_eq_1": (hp_p == 1),
            "sent_ge_2": (hp_s >= 2),
            "sent_eq_1": (hp_s == 1),
        }
        strata_fixed2 = {}
        print("\n==================== 076 Post-Hoc Strata (Fixed-2 bpb, 95% CI) ====================", flush=True)
        for sname, smask in strata_masks.items():
            vs_hr = stratified_pair(r7_l4[:, 1], hr_l4[:, 1], smask, dev_byte_lens, dev_offsets, boot_idx)
            vs_hp = stratified_pair(r7_l4[:, 1], hp_l4[:, 1], smask, dev_byte_lens, dev_offsets, boot_idx)
            vs_r6 = stratified_pair(r7_l4[:, 1], r6a_l4[:, 1], smask, dev_byte_lens, dev_offsets, boot_idx)
            strata_fixed2[sname] = {
                "n_positions": vs_hr["n_positions"],
                "pos_fraction": vs_hr["pos_fraction"],
                "n_bytes": vs_hr["n_bytes"],
                "r7_bpb": vs_hr["a_bpb"],
                "hierrand_bpb": vs_hr["b_bpb"],
                "hierparent_bpb": vs_hp["b_bpb"],
                "r6afix_bpb": vs_r6["b_bpb"],
                "vs_hierrand_rel_pct": vs_hr["rel_gain_a_over_b_pct"],
                "vs_hierrand_ci95_pct": vs_hr["rel_gain_a_over_b_ci95_pct"],
                "vs_hierparent_rel_pct": vs_hp["rel_gain_a_over_b_pct"],
                "vs_hierparent_ci95_pct": vs_hp["rel_gain_a_over_b_ci95_pct"],
                "vs_r6afix_rel_pct": vs_r6["rel_gain_a_over_b_pct"],
                "vs_r6afix_ci95_pct": vs_r6["rel_gain_a_over_b_ci95_pct"],
            }
            print(
                f"  [{sname:28s}] R7={vs_hr['a_bpb']:.6f} HR={vs_hr['b_bpb']:.6f} HP={vs_hp['b_bpb']:.6f} R6a={vs_r6['b_bpb']:.6f} | "
                f"vsHR={vs_hr['rel_gain_a_over_b_pct']:+.4f}% [{vs_hr['rel_gain_a_over_b_ci95_pct'][0]:+.4f},{vs_hr['rel_gain_a_over_b_ci95_pct'][1]:+.4f}] | "
                f"vsHP={vs_hp['rel_gain_a_over_b_pct']:+.4f}% [{vs_hp['rel_gain_a_over_b_ci95_pct'][0]:+.4f},{vs_hp['rel_gain_a_over_b_ci95_pct'][1]:+.4f}]",
                flush=True,
            )

        # 6. H0_nop1_hier closed-loop dynamic selector M on R7-HNet
        sel_path = Path(args.sel_pt)
        sc_cols = H0_HIER_SPEC["sc_cols"]
        train_meta = {}
        if args.mode == "full":
            tr_l4, tr_h1, tr_sc, _, _, _ = run_r7_extract(w_r7, pe_r7, "train_sel", n_train, tmp_dir, "r7")
            tr_gains = (tr_l4[:, :1] - tr_l4).astype(np.float32)
            x_tr = np.concatenate([tr_h1, tr_sc[:, sc_cols]], axis=1).astype(np.float32, copy=False)
            mlp, train_meta = p73.train_selector("r7__H0_nop1_hier", x_tr, tr_gains, hidden=64, epochs=SEL_EPOCHS, seed=SEED_SEL)
            del tr_l4, tr_h1, tr_sc, tr_gains, x_tr
            torch.save({"r7__H0_nop1_hier": mlp.state_dict()}, sel_path)
            print(f"[SAVE] Selector saved to {sel_path}", flush=True)
        else:
            saved_sels = torch.load(sel_path, weights_only=True, map_location="cpu")
            mlp = p73.SelectorMLP(H0_HIER_SPEC["in_dim"], H0_HIER_SPEC["hidden"])
            mlp.load_state_dict(saved_sels["r7__H0_nop1_hier"])
            mlp.eval()

        x_dev = np.concatenate([r7_h1, r7_sc[:, sc_cols]], axis=1).astype(np.float32, copy=False)
        g_hat = p73.infer_gains(mlp, x_dev)
        del x_dev

        true_gains_dev = r7_l4[:, :1] - r7_l4
        pred_diag = {}
        for k in (1, 2, 3):
            yt, yp = true_gains_dev[:, k], g_hat[:, k]
            r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
            mse = float(np.mean((yt - yp) ** 2))
            pred_diag[f"g{k+1}"] = {"pearson_r": r_val, "rmse_bits": float(math.sqrt(mse))}

        edges = np.quantile(r7_ent, np.arange(1, 10) / 10.0)
        pairs = gates.match(r7_ent, w_rows, dev_doc_ids, classes[dev_prev_tok], edges)
        c_sel = m79.cost_r7_hnet(w_rows, p_rows, s_rows, 260, 64, False, True)

        print("\n==================== R7-HNet + H0_nop1_hier Closed-Loop M ====================", flush=True)
        sel_budgets = {}
        rows_idx = np.arange(n_dev)
        for b_label, budget_val in budget_list:
            depths, cal_info = e76.calibrate_5fold_budget(g_hat, c_sel, budget_val, dev_doc_ids)
            M_pos, J_pos = run_r7_eval_mj(w_r7, pe_r7, depths, tmp_dir, f"sel_{b_label}")
            I_pos = r7_l4[rows_idx, depths]
            ft = gates.mix(r7_l4, c_fixed, budget_val)
            fmix_bpb = float(ft[0] / nb_dev)
            fmix_pos = (1.0 - ft[3]) * r7_l4[:, ft[1] - 1] + ft[3] * r7_l4[:, ft[2] - 1]
            art_fmix = p73.article_sums(fmix_pos, dev_offsets)
            boot_fmix = art_fmix[boot_idx].sum(axis=1) / boot_bytes
            art_M = p73.article_sums(M_pos, dev_offsets)
            boot_M = art_M[boot_idx].sum(axis=1) / boot_bytes
            b_rel_fmix = 100.0 * (boot_fmix - boot_M) / boot_fmix
            b_rel_r3 = 100.0 * (boot_R3_F2 - boot_M) / boot_R3_F2

            M_bpb = float(M_pos.sum() / nb_dev)
            I_bpb = float(I_pos.sum() / nb_dev)
            J_bpb = float(J_pos.sum() / nb_dev)
            sel_oh_flops = float((c_sel[rows_idx, depths] - c_fixed[rows_idx, depths]).sum())
            sel_oh_pct = float(100.0 * sel_oh_flops / cal_info["actual_flops"])
            swap_bits = None
            if b_label in ("2.0", "eq_r3_f2"):
                sw_d = depths.copy()
                sw_d[pairs[:, 0]] = depths[pairs[:, 1]]
                sw_d[pairs[:, 1]] = depths[pairs[:, 0]]
                M_sw, _ = run_r7_eval_mj(w_r7, pe_r7, sw_d, tmp_dir, f"sel_{b_label}_sw")
                swap_bits = float(M_sw.sum() - M_pos.sum())

            bres = {
                "fixed_mix_bpb": fmix_bpb,
                "I_bpb": I_bpb, "M_bpb": M_bpb, "J_bpb": J_bpb,
                "M_minus_I_bpb": float(M_bpb - I_bpb),
                "J_minus_F2_bpb": float(J_bpb - fixed_loops[1]["bpb"]),
                "M_rel_vs_fixed_mix_pct": float(100.0 * (fmix_bpb - M_bpb) / fmix_bpb),
                "M_rel_vs_fixed_mix_ci95_pct": p73.ci95(b_rel_fmix),
                "M_rel_vs_r3_fixed2_pct": float(100.0 * (R3_F2_bpb - M_bpb) / R3_F2_bpb),
                "M_rel_vs_r3_fixed2_ci95_pct": p73.ci95(b_rel_r3),
                "mean_depth": float((depths + 1).mean()),
                "selector_overhead_pct": sel_oh_pct,
                "swap_M_bits": swap_bits,
                "calibration_5fold": cal_info,
            }
            sel_budgets[b_label] = bres
            print(
                f"  [R7|H0_nop1_hier|{b_label:8s}] r2={pred_diag['g2']['pearson_r']:.4f} M={M_bpb:.6f} "
                f"vsFmix={bres['M_rel_vs_fixed_mix_pct']:+.4f}% [{bres['M_rel_vs_fixed_mix_ci95_pct'][0]:+.4f},{bres['M_rel_vs_fixed_mix_ci95_pct'][1]:+.4f}] "
                f"vsR3={bres['M_rel_vs_r3_fixed2_pct']:+.4f}% [{bres['M_rel_vs_r3_fixed2_ci95_pct'][0]:+.4f},{bres['M_rel_vs_r3_fixed2_ci95_pct'][1]:+.4f}] "
                f"mk={bres['mean_depth']:.3f} fR={cal_info['flops_ratio']:.4f}",
                flush=True,
            )

        # 7. Gate Verdict
        g_row_red = bool(bstats["loop1_row_reduction"] >= 0.90)
        c_rand_f2 = overall_comp["r7_vs_hierrand_fixed2"]
        c_par_f2 = overall_comp["r7_vs_hierparent_fixed2"]
        c_par_fmix = overall_comp["r7_vs_hierparent_fmix_eq_r3_f2"]
        c_long = strata_fixed2["long_open_sent_ge64"]
        c_nop = strata_fixed2["no_period_chunk_sent1_wge32"]

        g_vs_rand = bool(c_rand_f2["rel_gain_a_over_b_ci95_pct"][0] > 0.0)
        g_vs_par_f2 = bool(c_par_f2["rel_gain_a_over_b_pct"] >= 0.0 and c_par_f2["rel_gain_a_over_b_ci95_pct"][0] > -0.05)
        g_vs_par_fmix = bool(c_par_fmix["rel_gain_a_over_b_pct"] >= 0.0 and c_par_fmix["rel_gain_a_over_b_ci95_pct"][0] > -0.05)
        g_long_vs_par = bool(c_long["vs_hierparent_rel_pct"] > 0.0)
        g_nop_vs_par = bool(c_nop["vs_hierparent_rel_pct"] > 0.0)

        tlog = json.loads(Path(args.train_log).read_text()) if Path(args.train_log).exists() else {}
        step0_rep = json.loads((WORKDIR / "step0_report_079.json").read_text()) if (WORKDIR / "step0_report_079.json").exists() else {}

        summary = {
            "date": "2026-12-16",
            "experiment": "v3_p40_hnet_boundary_079",
            "mode": args.mode,
            "model_pt": str(model_pt.name),
            "colab_ccu": 0.0,
            "gpu": "Tesla P40 (CUDA_VISIBLE_DEVICES=0)",
            "sealed_test_touched": False,
            "dev_tokens": n_dev,
            "dev_bytes": nb_dev,
            "dev_articles": n_docs,
            "step0_all_pass": bool(step0_rep.get("all_pass", False)),
            "train_log_summary": {
                "steps": tlog.get("steps"),
                "tokens": tlog.get("tokens"),
                "lambda_ratio": tlog.get("lambda_ratio"),
                "ema_gamma": tlog.get("ema_gamma"),
                "elapsed_s": tlog.get("elapsed_s"),
                "tok_per_s": tlog.get("tok_per_s"),
                "final_ce_bits": tlog.get("final_ce_bits"),
                "final_ratio_loss": tlog.get("final_ratio_loss"),
            },
            "dev_boundary_stats": bstats,
            "negative_controls": nc_res,
            "ref_r3_fixed2_bpb": R3_F2_bpb,
            "fixed_loops": fixed_loops,
            "oracle_headroom": oracle,
            "overall_comparisons": overall_comp,
            "strata_076_fixed2": strata_fixed2,
            "selector_H0_nop1_hier": {
                "train_meta": train_meta,
                "prediction_diagnostics": pred_diag,
                "budgets": sel_budgets,
            },
            "gates": {
                "row_red_ge_90pct": g_row_red,
                "vs_rand_ci_low_gt_0": g_vs_rand,
                "vs_parent_f2_pass": g_vs_par_f2,
                "vs_parent_fmix_pass": g_vs_par_fmix,
                "long_open_beats_parent": g_long_vs_par,
                "no_period_beats_parent": g_nop_vs_par,
            },
            "eval_elapsed_s": round(time.time() - t_start, 2),
        }

        out_p = Path(args.out_summary)
        if args.mode == "replay" and out_p.exists():
            prev = json.loads(out_p.read_text())
            diffs = [abs(prev["fixed_loops"][k]["bpb"] - fixed_loops[k]["bpb"]) for k in range(4)]
            for bk in ("1.5", "2.0", "2.5", "eq_r3_f2"):
                for fld in ("fixed_mix_bpb", "I_bpb", "M_bpb", "J_bpb"):
                    diffs.append(abs(prev["selector_H0_nop1_hier"]["budgets"][bk][fld] - sel_budgets[bk][fld]))
            max_diff = max(diffs)
            print(f"\n[REPLAY-CHECK] max_bpb_diff vs saved {out_p.name} = {max_diff:.3e}", flush=True)
            assert max_diff < 1e-9, f"Replay mismatch: {max_diff}"
        else:
            out_p.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"\n[SAVE] Wrote {out_p} (elapsed={summary['eval_elapsed_s']}s)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
