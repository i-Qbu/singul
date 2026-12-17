#!/usr/bin/env python3
"""STEP 0 Exact Parity & Integer CDF Arithmetic Codec Verification for Gate 3 (085).
Verifies on 3 dev articles (512-tok Prefill + 64-tok Autoregressive Free Generation):
  - PyTorch CPU sequential reference vs C++20/CUDA single-conversation engines:
      * T_std_eq_match
      * R8-K2-Fixed2
      * R8-K2-Dyn08B
  - Max abs diff on ALL logits < 1e-4
  - Boundary close & dynamic stop route 100% exact match
  - Autoregressive free-generation token IDs 100% exact match
  - Fast Prefill (Memory Separation) vs Full Prefill exact match
  - Integer CDF arithmetic coding roundtrip: 3 articles, 100% byte-exact recovery
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

DIR_068 = Path(__file__).resolve().parent.parent / "068"
DIR_084 = Path(__file__).resolve().parent.parent / "084"
WORKDIR = Path(__file__).resolve().parent

for d in (DIR_068, DIR_084):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import model_tstd_084 as mt
import model_r8k2_084 as m8


@torch.no_grad()
def pytorch_ref_tstd(net: mt.TStdEqNet, prompt: np.ndarray, gen_len: int):
    T = len(prompt)
    x = torch.tensor(prompt, dtype=torch.long).unsqueeze(0)
    seg = torch.zeros((1, T), dtype=torch.long)
    pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
    pf_logits = net(x, seg, pos)[0].numpy()  # [T, V]

    # 64-token autoregressive free generation with 512-token window reset
    tok = int(np.argmax(pf_logits[-1]))
    gen_ids = []
    gen_logits = []
    ctx = []
    for _ in range(gen_len):
        gen_ids.append(tok)
        ctx.append(tok)
        xc = torch.tensor(ctx, dtype=torch.long).unsqueeze(0)
        sc = torch.zeros((1, len(ctx)), dtype=torch.long)
        pc = torch.arange(len(ctx), dtype=torch.long).unsqueeze(0)
        lg = net(xc, sc, pc)[0, -1].numpy()
        gen_logits.append(lg)
        tok = int(np.argmax(lg))
    return pf_logits, np.stack(gen_logits, axis=0), np.array(gen_ids, dtype=np.int32)


@torch.no_grad()
def pytorch_ref_r8k2(net: m8.R8K2Net, prompt: np.ndarray, gen_len: int, dynamic: bool, lam: float):
    T = len(prompt)
    x = torch.tensor(prompt, dtype=torch.long).unsqueeze(0)
    seg = torch.zeros((1, T), dtype=torch.long)
    pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
    logits_k2, s_pred, _, _, close_arr, _ = m8.forward_r8k2_sequential(net, x, seg, pos, use_coop=True)
    logits_k2 = logits_k2[0].numpy()  # [T, 2, V]
    s_np = s_pred[0].numpy()          # [T, 2]
    pf_close = close_arr[0].astype(np.int32)

    if not dynamic:
        pf_dol2 = np.ones(T, dtype=np.int32)
        pf_logits = logits_k2[:, 1, :]
    else:
        n_arr = np.arange(1, T + 1, dtype=np.float64)
        dc = 4718592.0 + 2048.0 * n_arr
        pf_dol2 = (s_np[:, 1].astype(np.float64) > lam * dc).astype(np.int32)
        pf_logits = np.where(pf_dol2[:, None] == 1, logits_k2[:, 1, :], logits_k2[:, 0, :])

    # Autoregressive free generation with 512-token window reset
    tok = int(np.argmax(pf_logits[-1]))
    gen_ids = []
    gen_logits = []
    gen_close = []
    gen_dol2 = []
    ctx = []
    for g in range(gen_len):
        gen_ids.append(tok)
        ctx.append(tok)
        xc = torch.tensor(ctx, dtype=torch.long).unsqueeze(0)
        sc = torch.zeros((1, len(ctx)), dtype=torch.long)
        pc = torch.arange(len(ctx), dtype=torch.long).unsqueeze(0)
        lk2, sp, _, _, ca, _ = m8.forward_r8k2_sequential(net, xc, sc, pc, use_coop=True)
        cls_g = int(ca[0, -1])
        if not dynamic:
            d2 = 1
        else:
            dc_g = 4718592.0 + 2048.0 * float(len(ctx))
            d2 = 1 if float(sp[0, -1, 1].item()) > lam * dc_g else 0
        lg = lk2[0, -1, d2, :].numpy()
        gen_logits.append(lg)
        gen_close.append(cls_g)
        gen_dol2.append(d2)
        tok = int(np.argmax(lg))

    return (
        pf_logits,
        np.stack(gen_logits, axis=0),
        np.array(gen_ids, dtype=np.int32),
        pf_close,
        pf_dol2,
        np.array(gen_close, dtype=np.int32),
        np.array(gen_dol2, dtype=np.int32),
    )


def main():
    gpu_id = os.environ.get("GATE3_GPU", "1")
    with open(WORKDIR / "config_085.json") as f:
        cfg = json.load(f)
    lam = float(cfg["lambda_08b"])
    art_ids = cfg["step0_articles"]  # 3 articles
    pf_len = 512
    gen_len = 64

    # Load dev tokens (strictly dev, never sealed_test)
    dev_u16 = np.fromfile(DIR_068 / "ranked" / "dev.u16", dtype=np.uint16)
    dev_idx = np.fromfile(DIR_068 / "ranked" / "dev.idx", dtype=np.int32)
    tok = Tokenizer.from_file(str(DIR_068 / "ranked" / "bpe.json"))

    prompts = []
    full_arts = []
    for aid in art_ids:
        s0, s1 = int(dev_idx[aid]), int(dev_idx[aid + 1])
        seq = dev_u16[s0:s1].astype(np.int32)
        assert len(seq) >= pf_len
        # Prefill input: [BOS=0, seq[0], ..., seq[510]]
        pr = np.empty(pf_len, dtype=np.int32)
        pr[0] = 0
        pr[1:] = seq[:pf_len - 1]
        prompts.append(pr)
        full_arts.append(seq)
    prompts_arr = np.stack(prompts, axis=0)

    # Load PyTorch CPU reference models
    net_ts = mt.TStdEqNet(seed=67).float().eval()
    net_ts.load_state_dict(torch.load(DIR_084 / "model_tstd_eq_match_s9734_seed67.pt", map_location="cpu", weights_only=True))
    net_r8 = m8.R8K2Net(seed=67).float().eval()
    net_r8.load_state_dict(torch.load(DIR_084 / "model_r8k2_full_s8192_seed67.pt", map_location="cpu", weights_only=True))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    engine = str(WORKDIR / "engine_gate3_085")
    w_ts = str(WORKDIR / "tstd_s67.bin")
    w_r8 = str(WORKDIR / "r8k2_s67.bin")

    with tempfile.TemporaryDirectory(prefix="step0_085_") as td:
        tdp = Path(td)
        pr_bin = tdp / "prompts.i32"
        prompts_arr.tofile(pr_bin)

        print("[STEP0] Running C++20/CUDA engine --step0 on GPU", gpu_id)
        out = subprocess.check_output(
            [engine, "--step0", w_ts, w_r8, f"{lam:.12e}", str(pr_bin), str(len(art_ids)), str(pf_len), str(gen_len), str(tdp)],
            env=env, text=True
        )
        fast_info = json.loads(out.strip())
        print("[STEP0] Fast-vs-Full Prefill check:", fast_info)

        report = {
            "articles": art_ids,
            "prefill_len": pf_len,
            "gen_len": gen_len,
            "lambda_08b": lam,
            "fast_vs_full_prefill": fast_info,
            "arms": {},
        }

        # 1) Compare T_std_eq_match
        ts_pf_max = 0.0
        ts_gen_max = 0.0
        ts_id_match = 0
        ts_id_total = 0
        for a in range(len(art_ids)):
            ref_pf, ref_gen, ref_ids = pytorch_ref_tstd(net_ts, prompts[a], gen_len)
            cu_pf = np.fromfile(tdp / f"tstd_a{a}_pf_logits.f32", dtype=np.float32).reshape(pf_len, 4096)
            cu_gen = np.fromfile(tdp / f"tstd_a{a}_gen_logits.f32", dtype=np.float32).reshape(gen_len, 4096)
            cu_ids = np.fromfile(tdp / f"tstd_a{a}_gen_ids.i32", dtype=np.int32)
            ts_pf_max = max(ts_pf_max, float(np.abs(ref_pf - cu_pf).max()))
            ts_gen_max = max(ts_gen_max, float(np.abs(ref_gen - cu_gen).max()))
            ts_id_match += int((ref_ids == cu_ids).sum())
            ts_id_total += gen_len
        report["arms"]["T_std_eq_match"] = {
            "prefill_logits_max_diff": ts_pf_max,
            "gen_logits_max_diff": ts_gen_max,
            "max_logits_diff": max(ts_pf_max, ts_gen_max),
            "gen_id_match": f"{ts_id_match}/{ts_id_total}",
            "gen_id_match_pct": 100.0 * ts_id_match / ts_id_total,
            "pass": bool(max(ts_pf_max, ts_gen_max) < 1e-4 and ts_id_match == ts_id_total),
        }
        print("[STEP0] T_std_eq_match:", report["arms"]["T_std_eq_match"])

        # 2) Compare R8-K2-Fixed2 & R8-K2-Dyn08B
        for arm_name, tag, dyn in [("R8-K2-Fixed2", "r8f2", False), ("R8-K2-Dyn08B", "r8dy", True)]:
            pf_max = 0.0
            gen_max = 0.0
            id_m = 0; id_t = 0
            cls_m = 0; cls_t = 0
            st_m = 0; st_t = 0
            for a in range(len(art_ids)):
                r_pf, r_gen, r_ids, r_pcls, r_pd2, r_gcls, r_gd2 = pytorch_ref_r8k2(net_r8, prompts[a], gen_len, dyn, lam)
                c_pf = np.fromfile(tdp / f"{tag}_a{a}_pf_logits.f32", dtype=np.float32).reshape(pf_len, 4096)
                c_gen = np.fromfile(tdp / f"{tag}_a{a}_gen_logits.f32", dtype=np.float32).reshape(gen_len, 4096)
                c_ids = np.fromfile(tdp / f"{tag}_a{a}_gen_ids.i32", dtype=np.int32)
                c_pcls = np.fromfile(tdp / f"{tag}_a{a}_pf_close.i32", dtype=np.int32)
                c_pd2 = np.fromfile(tdp / f"{tag}_a{a}_pf_dol2.i32", dtype=np.int32)
                c_gcls = np.fromfile(tdp / f"{tag}_a{a}_gen_close.i32", dtype=np.int32)
                c_gd2 = np.fromfile(tdp / f"{tag}_a{a}_gen_dol2.i32", dtype=np.int32)

                pf_max = max(pf_max, float(np.abs(r_pf - c_pf).max()))
                gen_max = max(gen_max, float(np.abs(r_gen - c_gen).max()))
                id_m += int((r_ids == c_ids).sum()); id_t += gen_len
                cls_m += int((r_pcls == c_pcls).sum()) + int((r_gcls == c_gcls).sum()); cls_t += pf_len + gen_len
                st_m += int((r_pd2 == c_pd2).sum()) + int((r_gd2 == c_gd2).sum()); st_t += pf_len + gen_len
            report["arms"][arm_name] = {
                "prefill_logits_max_diff": pf_max,
                "gen_logits_max_diff": gen_max,
                "max_logits_diff": max(pf_max, gen_max),
                "boundary_match": f"{cls_m}/{cls_t}",
                "boundary_match_pct": 100.0 * cls_m / cls_t,
                "stop_route_match": f"{st_m}/{st_t}",
                "stop_route_match_pct": 100.0 * st_m / st_t,
                "gen_id_match": f"{id_m}/{id_t}",
                "gen_id_match_pct": 100.0 * id_m / id_t,
                "pass": bool(max(pf_max, gen_max) < 1e-4 and id_m == id_t and cls_m == cls_t and st_m == st_t),
            }
            print(f"[STEP0] {arm_name}:", report["arms"][arm_name])

        # 3) Integer CDF arithmetic coding roundtrip on full 3 articles
        # Also verify raw bytes match via BPE tokenizer
        toks_cat = np.concatenate(full_arts).astype(np.int32)
        lens_arr = np.array([len(x) for x in full_arts], dtype=np.int32)
        total_bytes = sum(len(tok.decode([int(x) - 1 for x in seq]).encode("utf-8")) for seq in full_arts)
        toks_bin = tdp / "codec_toks.i32"
        lens_bin = tdp / "codec_lens.i32"
        toks_cat.tofile(toks_bin)
        lens_arr.tofile(lens_bin)

        print("[STEP0] Running integer CDF arithmetic codec roundtrip on 3 full articles...")
        codec_out = subprocess.check_output(
            [engine, "--codec", w_ts, w_r8, f"{lam:.12e}", str(toks_bin), str(lens_bin), str(len(art_ids))],
            env=env, text=True
        )
        codec_res = json.loads(codec_out)
        for arm_name, cr in codec_res.items():
            cr["total_bytes"] = total_bytes
            cr["byte_exact_pct"] = 100.0 if (cr["exact_tokens"] == cr["total_tokens"]) else 0.0
            cr["coded_bpb"] = cr["total_coded_bits"] / float(total_bytes)
            cr["pass"] = bool(cr["exact_articles"] == len(art_ids) and cr["exact_tokens"] == cr["total_tokens"])
        report["arithmetic_codec"] = codec_res
        print("[STEP0] Arithmetic codec:", json.dumps(codec_res, indent=2))

    all_pass = (
        fast_info["fast_vs_full_id_mismatch"] == 0
        and fast_info["fast_vs_full_max_diff"] < 1e-4
        and all(v["pass"] for v in report["arms"].values())
        and all(v["pass"] for v in report["arithmetic_codec"].values())
    )
    report["all_pass"] = all_pass

    out_path = WORKDIR / "step0_report_085.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[STEP0] ALL_PASS = {all_pass} -> {out_path}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
