#!/usr/bin/env python3
"""STEP 0 Mandatory Verification Gate for R5 Stage 1 (Consultation 075 / Astra 071):
1. Causality test: mutating future sentence/paragraph boundaries causes ZERO (0.0) change
   in past logits/summaries across: mid-sentence, multi-boundary single ID, blank lines,
   511/512/513 chunk boundary, and article boundary.
2. Uniform reduction test: when all attention scores z=0, R5-HierParent produces gamma_i = 1/n
   (max abs diff < 1e-6) across multi-paragraph / multi-sentence / open-unit sequences.
3. Multi-parent presence rate & loop-1 row reduction on full train_main (16.78M) and dev (262k).
4. Exact CPU sequential autograd reference vs P40 CUDA trainer across ALL 3 arms
   (R5-FlatSep, R5-HierCount, R5-HierParent):
   logits < 1e-5, loss < 1e-5, ALL 3,412,480 grads < 1e-4, 3-step AdamW weights < 1e-4.
"""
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
from torch.nn import functional as F

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKDIR))
import model_r5  # noqa: E402

SEED = 67
TOL_FWD = 1e-5
TOL_BWD = 1e-4
TOL_UNIF = 1e-6


def flatten_params(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def flatten_grads(net: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.grad.detach().cpu().numpy().astype(np.float32).ravel() for p in net.parameters()])


def make_init_net(seed: int = SEED):
    torch.manual_seed(seed)
    net = model_r5.R3().float().train()
    assert sum(p.numel() for p in net.parameters()) == model_r5.TOTAL_PARAMS
    return net


def find_special_tokens(vb: list[bytes]) -> dict:
    """Find real token IDs in vocab for causality edge-case tests."""
    tok_period = None
    tok_newline = None
    tok_plain = None
    tok_multi = None
    for i in range(1, len(vb)):
        b = vb[i]
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if tok_period is None and s == "。":
            tok_period = i
        if tok_newline is None and s == "\n":
            tok_newline = i
        if tok_plain is None and len(s) >= 1 and all(c not in "。！？!?\n" for c in s) and s.isascii() and s.isalpha():
            tok_plain = i
        if tok_multi is None and ("\n" in s) and any(c in "。！？!?" for c in s):
            tok_multi = i
    # Fallback if no single token has both newline and period
    if tok_multi is None:
        for i in range(1, len(vb)):
            try:
                s = vb[i].decode("utf-8")
            except UnicodeDecodeError:
                continue
            if ("\n" in s and len(s) >= 2) or (s.count("。") >= 2):
                tok_multi = i
                break
    return {
        "period": tok_period,
        "newline": tok_newline,
        "plain": tok_plain,
        "multi": tok_multi or tok_newline,
    }


@torch.no_grad()
def test_causality(net: model_r5.R3, vb: list[bytes], dev_tokens: torch.Tensor, dev_offsets: torch.Tensor) -> dict:
    """Test zero future leakage (exact diff == 0.0) across all 5 required boundary edge cases."""
    sp = find_special_tokens(vb)
    cases = []

    def check_case(name: str, x1: torch.Tensor, x2: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, cut_t: int):
        max_diff_all = 0.0
        for mode in ("hiercount", "hierparent"):
            l1 = model_r5.forward_r5_sequential(net, x1, seg, pos, mode, vb)
            l2 = model_r5.forward_r5_sequential(net, x2, seg, pos, mode, vb)
            diff = float((l1[:, :cut_t] - l2[:, :cut_t]).abs().max().item())
            max_diff_all = max(max_diff_all, diff)
        passed = (max_diff_all == 0.0)
        cases.append({"case": name, "cut_t": cut_t, "max_abs_diff_past": max_diff_all, "pass": passed})
        print(f"  [CAUSALITY] {name:24s} cut_t={cut_t:3d} past_max_diff={max_diff_all:.3e} PASS={passed}", flush=True)

    # Base sequence from dev article 0 (length 32)
    s0 = int(dev_offsets[0])
    x_base = torch.cat([torch.zeros(1, dtype=torch.long), dev_tokens[s0:s0 + 31]]).unsqueeze(0)
    seg_base = torch.zeros((1, 32), dtype=torch.long)
    pos_base = torch.arange(32, dtype=torch.long).unsqueeze(0)

    # (a) Mid-sentence: mutate t=16..31 with period & newline
    x_a = x_base.clone()
    x_a[0, 16] = sp["period"]
    x_a[0, 20] = sp["newline"]
    check_case("a_mid_sentence", x_base, x_a, seg_base, pos_base, 16)

    # (b) Multi-boundary single ID at t=18
    x_b = x_base.clone()
    x_b[0, 18] = sp["multi"]
    check_case("b_multi_boundary_id", x_base, x_b, seg_base, pos_base, 18)

    # (c) Consecutive blank lines (\n\n\n) at t=14..16
    x_c = x_base.clone()
    x_c[0, 14] = sp["newline"]
    x_c[0, 15] = sp["newline"]
    x_c[0, 16] = sp["newline"]
    check_case("c_blank_lines", x_base, x_c, seg_base, pos_base, 14)

    # (d) 511/512/513 chunk boundary: long article > 600 tokens, chunk 0 ends at 511, chunk 1 starts at 512 (reset)
    long_doc = next(d for d in range(len(dev_offsets) - 1) if (dev_offsets[d + 1] - dev_offsets[d]) > 600)
    ds = int(dev_offsets[long_doc])
    # Test positions [504..511] (chunk 0 tail) and [512..519] (chunk 1 head) as separate chunks (seg 0 vs seg 1)
    x_d1 = torch.cat([dev_tokens[ds + 503:ds + 511], dev_tokens[ds + 511:ds + 519]]).unsqueeze(0)
    seg_d = torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long)
    pos_d = torch.tensor([list(range(504, 512)) + list(range(0, 8))], dtype=torch.long)
    x_d2 = x_d1.clone()
    x_d2[0, 8] = sp["newline"]   # position 512 (start of chunk 1) mutated
    x_d2[0, 9] = sp["period"]    # position 513 mutated
    check_case("d_boundary_511_512_513", x_d1, x_d2, seg_d, pos_d, 8)

    # (e) Article boundary crossing mid-row
    d_end = int(dev_offsets[1])
    x_e1 = torch.cat([dev_tokens[d_end - 10:d_end], torch.zeros(1, dtype=torch.long), dev_tokens[d_end:d_end + 9]]).unsqueeze(0)
    seg_e = torch.tensor([[0] * 10 + [1] * 10], dtype=torch.long)
    pos_e = torch.tensor([list(range(10)) + list(range(10))], dtype=torch.long)
    x_e2 = x_e1.clone()
    x_e2[0, 11] = sp["newline"]
    x_e2[0, 12] = sp["period"]
    check_case("e_article_crossing", x_e1, x_e2, seg_e, pos_e, 11)

    return {"cases": cases, "all_pass": all(c["pass"] for c in cases)}


@torch.no_grad()
def test_uniform_reduction(net: model_r5.R3, vb: list[bytes], dev_tokens: torch.Tensor, dev_offsets: torch.Tensor) -> dict:
    """When all attention scores z=0, R5-HierParent MUST yield gamma_i = 1/n (max diff < 1e-6)."""
    # Pick a 128-token slice from dev that contains multiple paragraphs and sentences, plus an article boundary
    x_t, _, seg_t, pos_t = model_r5.batch(dev_tokens, dev_offsets, 0, b=2, l=128)
    _, dbg = model_r5.forward_r5_sequential(
        net, x_t, seg_t, pos_t, "hierparent", vb, zero_scores=True, return_debug=True
    )
    max_err = 0.0
    n_checked = 0
    for b_gammas in dbg["gamma_k1_u0"]:
        for g in b_gammas:
            n = len(g)
            expected = 1.0 / float(n)
            err = float(np.abs(g - expected).max())
            max_err = max(max_err, err)
            n_checked += 1
    passed = bool(max_err < TOL_UNIF)
    print(f"  [UNIFORM] checked={n_checked} positions, max_abs_err={max_err:.3e} (<{TOL_UNIF:.0e}) PASS={passed}", flush=True)
    return {"positions_checked": n_checked, "max_abs_err": max_err, "pass": passed}


def compute_split_boundary_stats(split_name: str, vb: list[bytes]) -> dict:
    """Exact causal boundary statistics on full split (512-chunked, matching eval & training)."""
    p = ROOT_068 / "ranked" / split_name
    u16 = np.fromfile(str(p) + ".u16", dtype="<u2")
    idx = np.fromfile(str(p) + ".idx", dtype="<u4").astype(np.int64)

    # Precompute fast lookup for tokens that are pure complete UTF-8 (no leading/trailing incomplete bytes)
    tok_fast = [None] * len(vb)  # None if needs stateful utf8 scan, else close_code (0, 1, 2)
    tok_fast[0] = 0
    for i in range(1, len(vb)):
        b = vb[i]
        try:
            s = b.decode("utf-8")
            close = 0
            if "\n" in s:
                close = 2
            elif any(c in "。！？!?" for c in s):
                close = 1
            tok_fast[i] = close
        except UnicodeDecodeError:
            tok_fast[i] = None

    total_pos = 0
    ge2_para = 0
    ge2_sent = 0
    sum_para = 0
    sum_sent = 0
    sum_word = 0
    u16_list = u16.tolist()

    for d in range(len(idx) - 1):
        s0, s1 = int(idx[d]), int(idx[d + 1])
        doc_len = s1 - s0
        for c0 in range(0, doc_len, 512):
            T = min(512, doc_len - c0)
            utf8_buf = bytearray()
            cur_p = 0
            cur_s = 0
            base_g = s0 + c0
            for t in range(T):
                g = base_g + t
                xin = 0 if g == s0 else u16_list[g - 1]
                p_rows = cur_p + 1
                s_rows = cur_s + 1
                total_pos += 1
                if p_rows >= 2:
                    ge2_para += 1
                if s_rows >= 2:
                    ge2_sent += 1
                sum_para += p_rows
                sum_sent += s_rows
                sum_word += (t + 1)

                if not utf8_buf:
                    fc = tok_fast[xin]
                    if fc is not None:
                        if fc == 2:
                            cur_p += 1
                            cur_s += 1
                        elif fc == 1:
                            cur_s += 1
                        continue
                close = model_r5._scan_utf8_close(utf8_buf, vb[xin]) if xin > 0 else 0
                if close == 2:
                    cur_p += 1
                    cur_s += 1
                elif close == 1:
                    cur_s += 1

    res = {
        "split": split_name,
        "articles": int(len(idx) - 1),
        "total_pos": int(total_pos),
        "ge2_para_rate": float(ge2_para / total_pos),
        "ge2_sent_rate": float(ge2_sent / total_pos),
        "avg_para_rows": float(sum_para / total_pos),
        "avg_sent_rows": float(sum_sent / total_pos),
        "avg_word_rows": float(sum_word / total_pos),
        "loop1_row_reduction_rate": float(1.0 - (sum_para + sum_sent) / (2.0 * sum_word)),
    }
    print(
        f"  [BOUNDARY-{split_name:10s}] pos={total_pos:,} "
        f"para>=2={res['ge2_para_rate']*100:.2f}% sent>=2={res['ge2_sent_rate']*100:.2f}% "
        f"avg(P,S,W)=({res['avg_para_rows']:.2f},{res['avg_sent_rows']:.2f},{res['avg_word_rows']:.2f}) "
        f"L1_row_red={res['loop1_row_reduction_rate']*100:.2f}%",
        flush=True,
    )
    return res


def run_cuda_parity_arm(
    mode: str,
    batches_list: list,
    vb: list[bytes],
    tmp_dir: Path,
    vocab_bin: Path,
    init_path: Path,
    pe_path: Path,
) -> dict:
    """Compare CPU sequential PyTorch autograd vs P40 CUDA trainer for 1 arm (3 steps AdamW)."""
    pat_dir = tmp_dir / f"parity_{mode}"
    pat_dir.mkdir(parents=True, exist_ok=True)
    B, T = batches_list[0][0].shape
    steps = len(batches_list)
    M = B * T

    all_x = np.concatenate([b[0].numpy().astype(np.int32).ravel() for b in batches_list])
    all_y = np.concatenate([b[1].numpy().astype(np.int32).ravel() for b in batches_list])
    all_seg = np.concatenate([b[2].numpy().astype(np.int32).ravel() for b in batches_list])
    all_pos = np.concatenate([b[3].numpy().astype(np.int32).ravel() for b in batches_list])

    x_p = pat_dir / "x.i32"; all_x.tofile(x_p)
    y_p = pat_dir / "y.i32"; all_y.tofile(y_p)
    seg_p = pat_dir / "seg.i32"; all_seg.tofile(seg_p)
    pos_p = pat_dir / "pos.i32"; all_pos.tofile(pos_p)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run([
        str(WORKDIR / "train_r5_p40"),
        "--parity-pattern",
        mode, str(vocab_bin), str(init_path), str(pe_path),
        str(B), str(T), str(steps),
        str(x_p), str(y_p), str(seg_p), str(pos_p),
        str(pat_dir),
    ], env=env, check=True)

    # PyTorch CPU sequential autograd reference
    net = make_init_net(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    n_save = min(M, 64)
    pt_exit_losses_s1 = []
    pt_step_losses = []
    pt_logits_s1 = None
    pt_grads_s1 = None

    for s_idx in range(steps):
        x, y, seg, pos = batches_list[s_idx]
        opt.zero_grad(set_to_none=True)
        scores = model_r5.forward_r5_sequential(net, x, seg, pos, mode, vb)
        if s_idx == 0:
            pt_logits_s1 = scores.reshape(M, 4, model_r5.V)[:n_save].permute(1, 0, 2).detach().numpy().astype(np.float32)
            for k in range(4):
                ek = F.cross_entropy(scores[:, :, k, :].reshape(-1, model_r5.V), y.reshape(-1))
                pt_exit_losses_s1.append(float(ek.detach()))
        obj = model_r5.loss(scores, y)
        pt_step_losses.append(float(obj.detach()))
        obj.backward()
        if s_idx == 0:
            pt_grads_s1 = flatten_grads(net)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    pt_params_after = flatten_params(net)

    cuda_meta = json.loads((pat_dir / "cuda_parity.json").read_text())
    cuda_logits_s1 = np.fromfile(pat_dir / "cuda_logits_s1.bin", dtype=np.float32).reshape(4, n_save, model_r5.V)
    cuda_grads_s1 = np.fromfile(pat_dir / "cuda_grads_s1.bin", dtype=np.float32)
    cuda_params_after = np.fromfile(pat_dir / "cuda_params_after.bin", dtype=np.float32)

    exit_loss_err = float(np.abs(np.array(pt_exit_losses_s1) - np.array(cuda_meta["exit_losses_s1"])).max())
    step_loss_err = float(np.abs(np.array(pt_step_losses) - np.array(cuda_meta["step_losses"])).max())
    logits_err = float(np.abs(pt_logits_s1 - cuda_logits_s1).max())
    grads_err = float(np.abs(pt_grads_s1 - cuda_grads_s1).max())
    params_err = float(np.abs(pt_params_after - cuda_params_after).max())

    diffs = np.abs(pt_grads_s1 - cuda_grads_s1)
    per_param = []
    off = 0
    for pname, p in net.named_parameters():
        n = p.numel()
        per_param.append((float(diffs[off:off + n].max()), pname))
        off += n
    per_param.sort(reverse=True)

    passed = bool(
        logits_err < TOL_FWD
        and exit_loss_err < TOL_FWD
        and step_loss_err < TOL_FWD
        and grads_err < TOL_BWD
        and params_err < TOL_BWD
    )
    print(
        f"  [PARITY-{mode:10s}] logits={logits_err:.2e} loss={max(exit_loss_err, step_loss_err):.2e} "
        f"grad={grads_err:.2e} w3={params_err:.2e} top={per_param[0][1]}({per_param[0][0]:.2e}) PASS={passed}",
        flush=True,
    )
    return {
        "mode": mode,
        "B": B,
        "T": T,
        "steps": steps,
        "max_abs_err_logits_s1": logits_err,
        "max_abs_err_exit_loss_s1": exit_loss_err,
        "max_abs_err_step_loss": step_loss_err,
        "max_abs_err_grads_s1": grads_err,
        "max_abs_err_params_after": params_err,
        "top3_grad_err_params": [{"name": pn, "err": pe} for pe, pn in per_param[:3]],
        "pass": passed,
    }


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    vb = model_r5.load_vocab_bytes()
    dev_tokens, dev_offsets = model_r5.read(ROOT_068 / "ranked", "dev")
    train_tokens, train_offsets = model_r5.read(ROOT_068 / "ranked", "train_main")

    net0 = make_init_net(SEED)

    print("=== STEP 0.1: Causality Tests (Zero Future Leakage) ===", flush=True)
    causality_res = test_causality(net0, vb, dev_tokens, dev_offsets)

    print("\n=== STEP 0.2: Uniform Reduction Test (z=0 => gamma_i = 1/n) ===", flush=True)
    uniform_res = test_uniform_reduction(net0, vb, dev_tokens, dev_offsets)

    print("\n=== STEP 0.3: Multi-Parent Presence Rate & Loop-1 Row Reduction ===", flush=True)
    stats_dev = compute_split_boundary_stats("dev", vb)
    stats_train = compute_split_boundary_stats("train_main", vb)

    print("\n=== STEP 0.4: CPU Sequential Autograd vs P40 CUDA Trainer (All 3 Arms, 3-step AdamW) ===", flush=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="r5_step0_"))
    try:
        vocab_bin = model_r5.export_vocab_bytes_bin(tmp_dir / "vocab_bytes.bin", vb)
        init_path = tmp_dir / "init_params.bin"
        pe_path = tmp_dir / "pe.bin"
        flatten_params(net0).tofile(init_path)
        net0.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_path)

        # Pick 3 batches of (B=2, T=64) from train_main including multi-paragraph/multi-sentence & article crossings
        # Specifically: batch 0 from start, batch 1 crossing an article boundary, batch 2 around 512 boundary of long doc
        off_np = train_offsets.numpy()
        long_doc = next(d for d in range(len(off_np) - 1) if (off_np[d + 1] - off_np[d]) > 700)
        doc_start = int(off_np[long_doc])
        doc_end = int(off_np[long_doc + 1])

        B_s, T_s = 2, 64
        batches = [
            model_r5.batch(train_tokens, train_offsets, 0, B_s, T_s),
            model_r5.batch(train_tokens, train_offsets, doc_end - 32, B_s, T_s),
            model_r5.batch(train_tokens, train_offsets, doc_start + 480, B_s, T_s),
        ]

        parity_results = {}
        for mode in model_r5.VALID_MODES:
            parity_results[mode] = run_cuda_parity_arm(mode, batches, vb, tmp_dir, vocab_bin, init_path, pe_path)

        all_pass = bool(
            causality_res["all_pass"]
            and uniform_res["pass"]
            and all(r["pass"] for r in parity_results.values())
        )
        report = {
            "seed": SEED,
            "tol_fwd": TOL_FWD,
            "tol_bwd": TOL_BWD,
            "tol_uniform": TOL_UNIF,
            "causality": causality_res,
            "uniform_reduction": uniform_res,
            "boundary_stats": {
                "dev": stats_dev,
                "train_main": stats_train,
            },
            "cuda_parity": parity_results,
            "elapsed_s": round(time.time() - t0, 2),
            "all_pass": all_pass,
        }
        (WORKDIR / "step0_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[STEP 0 SUMMARY] ALL_PASS={all_pass} (elapsed={report['elapsed_s']}s)", flush=True)
        if not all_pass:
            sys.exit(1)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
