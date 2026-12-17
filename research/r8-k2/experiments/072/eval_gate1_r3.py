#!/usr/bin/env python3
"""Formal Gate 1 evaluation for Model R3 on full dev (262,299 positions, 320 articles) with PyTorch parity verification."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(WORKDIR))
import gates  # noqa: E402
import gate1_dev  # noqa: E402
import model_r3  # noqa: E402

TOL = 1e-4


@torch.no_grad()
def verify_dev_subset_pytorch(net, dev, cuda_losses, cuda_ent, n_docs=10):
    """Compare CUDA eval-dev against PyTorch model_r3.py on the first n_docs articles."""
    data, offsets = dev
    max_loss_err = 0.0
    max_ent_err = 0.0
    checked_pos = 0
    cursor = 0
    for doc in range(n_docs):
        start = int(offsets[doc])
        end = int(offsets[doc + 1])
        for i in range(start, end, 512):
            width = min(512, end - i)
            x, y, s, pos = model_r3.batch(data, offsets, i, 1, width)
            scores = net(x, s, pos)[0]  # (width, 4, V)
            logp = scores.log_softmax(-1)
            pt_loss = -logp.gather(2, y.reshape(width, 1, 1).expand(-1, 4, 1)).squeeze(-1) / math.log(2)
            pt_loss_np = pt_loss.double().cpu().numpy()
            pt_ent = -(logp[:, 0].exp() * logp[:, 0]).sum(-1) / math.log(2)
            pt_ent_np = pt_ent.double().cpu().numpy()

            l_err = float(np.abs(pt_loss_np - cuda_losses[cursor:cursor + width]).max())
            e_err = float(np.abs(pt_ent_np - cuda_ent[cursor:cursor + width]).max())
            max_loss_err = max(max_loss_err, l_err)
            max_ent_err = max(max_ent_err, e_err)
            cursor += width
            checked_pos += width
    return {
        "n_docs_checked": n_docs,
        "positions_checked": checked_pos,
        "max_abs_err_loss_bits": max_loss_err,
        "max_abs_err_entropy_bits": max_ent_err,
        "pass": bool(max_loss_err < TOL and max_ent_err < TOL),
    }


def main():
    pt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else WORKDIR / "model_r3_s4096_seed67.pt"
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else WORKDIR / "gate1_report.json"

    torch.set_num_threads(8)
    net = model_r3.R3().float().eval()
    sd = torch.load(pt_path, weights_only=True, map_location="cpu")
    net.load_state_dict(sd)

    tmp_dir = WORKDIR / "eval_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    try:
        flat_w = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])
        w_bin = tmp_dir / "eval_w.bin"
        pe_bin = tmp_dir / "eval_pe.bin"
        flat_w.tofile(w_bin)
        net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        out_losses = tmp_dir / "dev_losses.bin"
        out_ent = tmp_dir / "dev_ent.bin"
        out_lens = tmp_dir / "dev_lens.bin"

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "1"
        cmd = [
            str(WORKDIR / "train_r3_p40"),
            "--eval-dev",
            str(w_bin),
            str(pe_bin),
            str(ROOT_068 / "ranked" / "dev"),
            str(out_losses),
            str(out_ent),
            str(out_lens),
        ]
        print("[EVAL-R3] Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)

        summary = json.loads((ROOT_068 / "ranked" / "summary.json").read_text())
        dev_meta = summary["splits"]["dev"]
        n_tok = int(dev_meta["tokens"])
        nb = int(dev_meta["bytes"])
        n_articles = int(dev_meta["articles"])

        losses = np.fromfile(out_losses, dtype=np.float64).reshape(n_tok, 4)
        ent_p1 = np.fromfile(out_ent, dtype=np.float64)
        lengths = np.fromfile(out_lens, dtype=np.int32)
        assert len(losses) == n_tok and len(ent_p1) == n_tok and len(lengths) == n_tok

        dev_data = model_r3.read(ROOT_068 / "ranked", "dev")
        parity_dev = verify_dev_subset_pytorch(net, dev_data, losses, ent_p1, n_docs=10)
        print("[EVAL-R3] Dev PyTorch parity:", json.dumps(parity_dev), flush=True)
        if not parity_dev["pass"]:
            raise RuntimeError(f"Dev parity check FAILED: {parity_dev}")

        # 1. Fixed 1..4 loop ideal bpb & PPL using exact R3 FLOPs (N_BOT=1, N_SHARED=2 fresh KV per loop)
        c = model_r3.cost_r3(lengths)
        fixed_loops = []
        for k in range(4):
            fixed_loops.append({
                "k": k + 1,
                "bpb": float(losses[:, k].sum() / nb),
                "ppl": float(2.0 ** float(losses[:, k].mean())),
                "mean_bits": float(losses[:, k].mean()),
                "total_flops": float(c[:, k].sum()),
            })
        monotonic = all(fixed_loops[i]["bpb"] > fixed_loops[i + 1]["bpb"] for i in range(3))
        k1_to_k4_delta_bpb = fixed_loops[0]["bpb"] - fixed_loops[3]["bpb"]
        k1_to_k4_rel_pct = 100.0 * k1_to_k4_delta_bpb / fixed_loops[0]["bpb"]

        # 2. Gate 1 report using exact 068/gate1_dev.py definition with R3 cost matrix
        g1 = gate1_dev.report(losses, c, nb)
        main_room = float(g1["2.0"]["room"])
        verdict = "GATE1_PASS" if main_room >= 0.01 else "GATE1_STOP"

        # 3. Shallow entropy H(p_1) 10-decile band analysis + swap headroom
        edges = np.quantile(ent_p1, np.arange(1, 10) / 10.0)
        bins = np.searchsorted(edges, ent_p1)

        lam2 = float(g1["2.0"]["price"])
        oracle_d2 = np.argmin(losses + lam2 * c, axis=1)

        data_t, offsets_t = dev_data
        data_np = data_t.numpy()
        off_np = offsets_t.numpy()
        doc_ids = np.empty(n_tok, dtype=np.int64)
        prev_tok = np.empty(n_tok, dtype=np.int64)
        for d_idx in range(len(off_np) - 1):
            s0, s1 = int(off_np[d_idx]), int(off_np[d_idx + 1])
            doc_ids[s0:s1] = d_idx
            prev_tok[s0] = 0
            if s1 > s0 + 1:
                prev_tok[s0 + 1:s1] = data_np[s0:s1 - 1]

        tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
        seq = gates.raw_bytes(tok)
        classes = np.array([0 if not b else 1 if b[0] < 128 else 2 if b[0] < 192 else 3 for b in seq])
        pairs = gates.match(ent_p1, lengths, doc_ids, classes[prev_tok], edges)
        total_swap_bits = float(gates.paired(losses, oracle_d2, pairs)) if len(pairs) > 0 else 0.0
        total_changed_pairs = int((oracle_d2[pairs[:, 0]] != oracle_d2[pairs[:, 1]]).sum()) if len(pairs) > 0 else 0

        pair_bins = bins[pairs[:, 0]] if len(pairs) > 0 else np.array([], dtype=np.int64)
        gains = losses[:, :1] - losses

        bands = []
        for b in range(10):
            idx = np.where(bins == b)[0]
            h_lo = float(ent_p1[idx].min())
            h_hi = float(ent_p1[idx].max())
            b_pairs = pairs[pair_bins == b] if len(pairs) > 0 else np.zeros((0, 2), dtype=int)
            b_swap = float(gates.paired(losses, oracle_d2, b_pairs)) if len(b_pairs) > 0 else 0.0
            b_changed = int((oracle_d2[b_pairs[:, 0]] != oracle_d2[b_pairs[:, 1]]).sum()) if len(b_pairs) > 0 else 0

            b_budget = float(c[idx, oracle_d2[idx]].sum())
            b_fixed_bits = float(gates.mix(losses[idx], c[idx], b_budget)[0])
            b_oracle_bits = float(losses[idx, oracle_d2[idx]].sum())
            b_within_room_pct = float(100.0 * (1.0 - b_oracle_bits / b_fixed_bits)) if b_fixed_bits > 0 else 0.0

            bands.append({
                "band": b + 1,
                "count": int(len(idx)),
                "h_min": h_lo,
                "h_max": h_hi,
                "h_mean": float(ent_p1[idx].mean()),
                "g2_mean": float(gains[idx, 1].mean()),
                "g2_std": float(gains[idx, 1].std()),
                "g3_mean": float(gains[idx, 2].mean()),
                "g3_std": float(gains[idx, 2].std()),
                "g4_mean": float(gains[idx, 3].mean()),
                "g4_std": float(gains[idx, 3].std()),
                "oracle_depth_counts_b2": np.bincount(oracle_d2[idx], minlength=4).tolist(),
                "within_band_oracle_room_pct": b_within_room_pct,
                "matched_pairs": int(len(b_pairs)),
                "changed_pairs": b_changed,
                "swap_bits_oracle": b_swap,
                "swap_bits_per_pair": float(b_swap / len(b_pairs)) if len(b_pairs) > 0 else 0.0,
            })

        result = {
            "verdict": verdict,
            "model": "R3 (1 bottom + 2 shared true self-attn recursion x 1..4 + step_emb, exit_w=[0.10,0.15,0.25,0.50])",
            "params": model_r3.TOTAL_PARAMS_R3,
            "exit_weights": list(model_r3.EXIT_WEIGHTS),
            "monotonic_k1_to_k4": monotonic,
            "k1_to_k4_delta_bpb": k1_to_k4_delta_bpb,
            "k1_to_k4_rel_pct": k1_to_k4_rel_pct,
            "dev_tokens": n_tok,
            "dev_bytes": nb,
            "dev_articles": n_articles,
            "pytorch_dev_parity": parity_dev,
            "fixed_loops": fixed_loops,
            "gate1_dev_report": g1,
            "main_budget_2_0": {
                "mix_bpb": float(g1["2.0"]["mix_bpb"]),
                "lower_bpb": float(g1["2.0"]["lower_bpb"]),
                "rel_improvement_pct": float(100.0 * main_room),
                "oracle_depth_counts": np.bincount(oracle_d2, minlength=4).tolist(),
            },
            "entropy_edges_deciles": edges.tolist(),
            "paired_swap_summary": {
                "total_pairs": int(len(pairs)),
                "changed_pairs": total_changed_pairs,
                "total_swap_bits_oracle": total_swap_bits,
                "swap_bpb_oracle": float(total_swap_bits / nb),
            },
            "entropy_bands": bands,
        }

        out_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    print(f"\n[GATE1-R3] Verdict: {verdict} (main budget 2.0x room = {100.0 * main_room:.4f}%, monotonic={monotonic}, k1->k4={k1_to_k4_delta_bpb:+.6f} bpb / {k1_to_k4_rel_pct:+.2f}%)")
    for fl in fixed_loops:
        print(f"  k={fl['k']}: bpb={fl['bpb']:.6f}, ppl={fl['ppl']:.4f}")
    for key in ("1.5", "2.0", "2.5"):
        r = g1[key]
        print(f"  budget {key}x: mix_bpb={r['mix_bpb']:.6f}, lower_bpb={r['lower_bpb']:.6f}, room={100.0*r['room']:.4f}% ({r['gate1']})")


if __name__ == "__main__":
    main()
