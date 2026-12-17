#!/usr/bin/env python3
"""Export 084 seed 67 weights and extract exact 0.8 B calibrated lambda price for Gate 3."""
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

DIR_084 = Path(__file__).resolve().parent.parent / "084"
DIR_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_078 = Path(__file__).resolve().parent.parent / "078"
WORKDIR = Path(__file__).resolve().parent

for d in (DIR_068, DIR_072, DIR_075, DIR_078, DIR_084):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import gates
import eval_r6b_078 as e78
import model_r8k2_084 as m8
import model_tstd_084 as mt
import eval_084 as e84


def main():
    gpu_id = os.environ.get("GATE3_GPU", "1")
    with open(DIR_084 / "summary.json") as f:
        s084 = json.load(f)
    B_total = float(s084["B_total_flops"])
    n_dev = int(s084["n_dev_tokens"])
    nb_dev = int(s084["n_dev_bytes"])

    # Load dev offsets (strictly dev only, never sealed_test)
    dev_idx = np.fromfile(DIR_068 / "ranked" / "dev.idx", dtype=np.int32)
    n_docs = len(dev_idx) - 1
    dev_doc_ids = np.empty(n_dev, dtype=np.int32)
    for d in range(n_docs):
        dev_doc_ids[dev_idx[d]:dev_idx[d + 1]] = d

    pt_r8 = DIR_084 / "model_r8k2_full_s8192_seed67.pt"
    pt_ts = DIR_084 / "model_tstd_eq_match_s9734_seed67.pt"

    # Extract dev spred and rows using 084's verified binary on GPU 1
    with tempfile.TemporaryDirectory(prefix="gate3_cal_") as td:
        tdp = Path(td)
        w_bin, pe_bin = e84.export_r8k2_weights(pt_r8, tdp, "r8_s67", 67)
        l2, h1, sc, ent, rows, cls, spred = e84.run_r8k2_ext(
            "r8k2_full", w_bin, pe_bin, "dev", n_dev, tdp, "r8_s67", gpu_id
        )

    c_coop = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="coop1")
    g_dev = spred.astype(np.float64)
    tb = 0.8 * B_total
    depths_5f, cal_meta = e78.calibrate_5fold_budget(g_dev, c_coop, tb, dev_doc_ids)
    fold_prices = cal_meta["fold_prices"]
    mean_price = float(np.mean(fold_prices))
    med_price = float(np.median(fold_prices))
    full_price, _, _ = gates.choose(g_dev, c_coop, tb, equalize=False)
    full_price = float(full_price)

    # Evaluate single fixed price = mean_price on full dev
    dc = 4718592.0 + 2048.0 * rows[:, 0].astype(np.float64)
    do_l2_mean = (g_dev[:, 1] > mean_price * dc).astype(np.int64)
    bpb_5f = float(l2[np.arange(n_dev), depths_5f].sum() / nb_dev)
    bpb_mean = float(l2[np.arange(n_dev), do_l2_mean].sum() / nb_dev)
    flops_mean = float(c_coop[np.arange(n_dev), do_l2_mean].sum() / B_total)
    stop1_5f = float((depths_5f == 0).mean())
    stop1_mean = float((do_l2_mean == 0).mean())

    # Also select 100 fixed dev articles with length >= 512 (and 10 long articles for 4000-tok gen)
    # Deterministic selection: first 100 articles with len >= 512 in dev.idx
    art_lens = np.diff(dev_idx)
    eligible_512 = [int(i) for i in range(n_docs) if art_lens[i] >= 512]
    assert len(eligible_512) >= 100, f"Only {len(eligible_512)} articles >= 512"
    selected_100 = eligible_512[:100]
    selected_10 = selected_100[:10]
    # First 3 articles with len >= 576 for STEP 0 parity & codec test
    eligible_576 = [int(i) for i in range(n_docs) if art_lens[i] >= 576]
    step0_3 = eligible_576[:3]

    cfg = {
        "seed": 67,
        "B_total_flops": B_total,
        "n_dev_tokens": n_dev,
        "n_dev_bytes": nb_dev,
        "r8k2_fixed2_bpb": float(s084["per_seed"]["67"]["full"]["fixed_loops"][1]["bpb"]),
        "r8k2_dyn08b_5fold_bpb": bpb_5f,
        "r8k2_dyn08b_single_lambda_bpb": bpb_mean,
        "tstd_eq_match_bpb": float(s084["per_seed"]["67"]["tstd"]["bpb_match_train_flops"]),
        "fold_prices": fold_prices,
        "lambda_08b": mean_price,
        "lambda_08b_median": med_price,
        "lambda_08b_full": full_price,
        "stop1_rate_5fold": stop1_5f,
        "stop1_rate_single_lambda": stop1_mean,
        "flops_ratio_B_single_lambda": flops_mean,
        "step0_articles": step0_3,
        "bench_100_articles": selected_100,
        "bench_10_long_articles": selected_10,
    }
    out_path = WORKDIR / "config_085.json"
    with open(out_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps({k: v for k, v in cfg.items() if not k.startswith("bench_")}, indent=2))


if __name__ == "__main__":
    main()
