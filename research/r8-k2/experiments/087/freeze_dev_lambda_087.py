#!/usr/bin/env python3
"""STEP 0 (Pre-unsealing): Compute and freeze single dev-calibrated lambda prices
from 084 seed 67 models using ONLY dev (320 articles, 262,299 tokens) and
frozen selectors_084.pt. NEVER touches sealed_test.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
DIR_073 = Path(__file__).resolve().parent.parent / "073"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
DIR_078 = Path(__file__).resolve().parent.parent / "078"
DIR_082 = Path(__file__).resolve().parent.parent / "082"
DIR_083 = Path(__file__).resolve().parent.parent / "083"
DIR_084 = Path(__file__).resolve().parent.parent / "084"
WORKDIR = Path(__file__).resolve().parent

for _d in (ROOT_068, DIR_072, DIR_073, DIR_075, DIR_078, DIR_082, DIR_083, DIR_084):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import gates  # noqa: E402
import eval_084 as e84  # noqa: E402
import eval_r6b_078 as e78  # noqa: E402
import model_r8k2_084 as m8  # noqa: E402
import run_probe_073 as p73  # noqa: E402


def main():
    gpu_id = os.environ.get("SEALED_GPU", "1")
    seed = 67
    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_ids, _, dev_offsets, dev_tokens, dev_byte_lens, _, art_bytes = p73.build_doc_info("dev", tok)
    n_dev = len(dev_tokens)
    nb_dev = int(dev_byte_lens.sum())
    n_docs = len(art_bytes)

    chunk_lens = []
    for d in range(n_docs):
        s0, s1 = int(dev_offsets[d]), int(dev_offsets[d + 1])
        for c in range(s0, s1, 512):
            clen = min(512, s1 - c)
            chunk_lens.append(np.arange(1, clen + 1, dtype=np.int32))
    dev_lens = np.concatenate(chunk_lens)
    assert len(dev_lens) == n_dev
    B_total_dev = float(m8.cost_r3(dev_lens)[:, 1].sum())

    saved_sels = torch.load(DIR_084 / "selectors_084.pt", weights_only=True, map_location="cpu")
    ref_084 = json.loads((DIR_084 / "summary.json").read_text())

    out = {
        "date": "2026-12-16",
        "source_experiment": "v3_p40_r8_k2_3seed_084",
        "seed": seed,
        "calibration_split": "dev",
        "n_dev_articles": n_docs,
        "n_dev_tokens": n_dev,
        "n_dev_bytes": nb_dev,
        "B_total_dev_flops": B_total_dev,
        "calibration_rule": "gates.choose(g_dev, c_sel, frac * B_total_dev, equalize=False) on full dev (320 articles); frozen BEFORE touching sealed_test.",
        "models": {},
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="freeze_lam_087_"))
    try:
        for kind, pt_name in [
            ("full", "model_r8k2_full_s8192_seed67.pt"),
            ("randema", "model_r8k2_randema_s8192_seed67.pt"),
        ]:
            is_rand = (kind == "randema")
            arm = "r8k2_randema_full" if is_rand else "r8k2_full"
            tag = f"{kind}_s{seed}"
            extra_env = {"R8_HAZARD_BIN": str(DIR_084 / "rand_hazard_train_main.bin"), "R8_RAND_SEED": str(seed)} if is_rand else None

            w_bin, pe_bin = e84.export_r8k2_weights(DIR_084 / pt_name, tmp_dir, tag, seed)
            l2, h1, sc, ent, rows, cls, spred = e84.run_r8k2_ext(arm, w_bin, pe_bin, "dev", n_dev, tmp_dir, tag, gpu_id, extra_env)

            # Verify exact match with 084 dev F2 bpb
            dev_f2_bpb = float(l2[:, 1].sum() / nb_dev)
            ref_f2_bpb = float(ref_084["per_seed"]["67"][kind]["fixed_loops"][1]["bpb"])
            assert abs(dev_f2_bpb - ref_f2_bpb) < 1e-12, f"dev F2 mismatch: {dev_f2_bpb} vs {ref_f2_bpb}"

            c_coop = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="coop1")
            c_h0 = m8.cost_r8k2(rows[:, 0], rows[:, 1], rows[:, 2], stopper_mode="h0")

            cal_params = saved_sels[f"{tag}__coop_cal"]
            mlp = e84.SelectorMLP2(e84.H0_SPEC["in_dim"], e84.H0_SPEC["hidden"])
            mlp.load_state_dict(saved_sels[f"{tag}__H0_nop1_hier"])
            mlp.eval()
            g_h0 = e84.infer_gains_k2(
                mlp, np.concatenate([h1, sc[:, e84.H0_SPEC["sc_cols"]]], axis=1).astype(np.float32)
            ).astype(np.float64)

            sel_tables = {
                "coop_direct": (spred.astype(np.float64), c_coop),
                "coop_cal": (e84.apply_affine_calibration_k2(spred, cal_params), c_coop),
                "H0_nop1_hier": (g_h0, c_h0),
            }

            m_out = {
                "dev_F1_bpb": float(l2[:, 0].sum() / nb_dev),
                "dev_F2_bpb": dev_f2_bpb,
                "selectors": {},
            }
            for sname, (g_dev, c_sel) in sel_tables.items():
                m_out["selectors"][sname] = {}
                for bk, frac in [("0.8B", 0.8), ("1.0B", 1.0)]:
                    tb = frac * B_total_dev
                    lam, depths, actual_flops = gates.choose(g_dev, c_sel, tb, equalize=False)
                    _, fold_meta = e78.calibrate_5fold_budget(g_dev, c_sel, tb, dev_doc_ids)
                    m_out["selectors"][sname][bk] = {
                        "lambda_frozen": float(lam),
                        "dev_actual_flops_ratio_B": float(actual_flops / B_total_dev),
                        "dev_exit_fracs": [float((depths == 0).mean()), float((depths == 1).mean())],
                        "dev_5fold_prices_ref": [float(p) for p in fold_meta["fold_prices"]],
                        "dev_5fold_price_mean_ref": float(np.mean(fold_meta["fold_prices"])),
                    }
                    print(
                        f"[FREEZE] {kind:7s} {sname:12s} {bk}: lambda={lam:.12e} "
                        f"(dev_flops={actual_flops/B_total_dev:.4f}B, 5fold_mean={np.mean(fold_meta['fold_prices']):.12e})",
                        flush=True,
                    )
            out["models"][kind] = m_out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    out_path = WORKDIR / "frozen_lambda_dev_084.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[FREEZE] Saved frozen dev lambdas -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
