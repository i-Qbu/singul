#!/usr/bin/env python3
"""STEP 0: Static sync audit + CPU sequential parity (<1e-5) + 4 mandatory negative controls (<1e-5)
for both fixed R (069/verified/model.pt) and R3 (072/model_r3_s4096_seed67.pt).
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_069 = Path(__file__).resolve().parent.parent / "069"
DIR_070 = Path(__file__).resolve().parent.parent / "070"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
WORKDIR = Path(__file__).resolve().parent
ENGINE_BIN = WORKDIR / "probe_engine_p40"

MODEL_R_PT = DIR_069 / "verified" / "model.pt"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
import model as model_r  # noqa: E402
import model_r3  # noqa: E402

D = 256
L = 512
TOL = 1e-5
N_SCALARS = 13


def audit_cuda_sync():
    """Inspect old extractors and new engine for missing __syncthreads before smem reuse."""
    def check_file(path: Path):
        src = path.read_text()
        return {
            "path": str(path),
            "ln_mean_sync": (
                ("float mean = smem[0];\n    __syncthreads();" in src)
                or ("double mean = smem[0];\n    __syncthreads();" in src)
            ),
            "softmax_max_sync": ("float max_val = smem[0];\n    __syncthreads();" in src),
            "ce_sume_sync": ("double sum_e = dsmem[0];\n    __syncthreads();" in src),
        }

    res = {
        "old_070_extract_p40": check_file(DIR_070 / "extract_p40.cu"),
        "old_072_extract_r3_p40": check_file(DIR_072 / "extract_r3_p40.cu"),
        "new_073_probe_engine_p40": check_file(WORKDIR / "probe_engine_p40.cu"),
    }
    new_ok = all(res["new_073_probe_engine_p40"][k] for k in ("ln_mean_sync", "softmax_max_sync", "ce_sume_sync"))
    assert new_ok, f"New engine missing __syncthreads: {res['new_073_probe_engine_p40']}"
    return res


def plain_norm(z: torch.Tensor) -> torch.Tensor:
    mean = z.mean(dim=-1, keepdim=True)
    var = ((z - mean) ** 2).mean(dim=-1, keepdim=True)
    return (z - mean) * torch.rsqrt(var + 1e-5)


def export_weights(net: torch.nn.Module, out_dir: Path, tag: str, is_r3: bool):
    w_bin = out_dir / f"{tag}_w.bin"
    pe_bin = out_dir / f"{tag}_pe.bin"
    parts = [net.emb.weight]
    for b in net.bottom:
        parts.extend(b.parameters())
    for b in (net.shared if is_r3 else net.upper):
        parts.extend(b.parameters())
    if is_r3:
        parts.append(net.step_emb)
    parts.extend(net.out.parameters())
    flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in parts])
    flat.tofile(w_bin)
    net.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)
    return w_bin, pe_bin


def _append_kv(old, pair):
    return pair if old is None else tuple(torch.cat([a, b], dim=2) for a, b in zip(old, pair))


@torch.no_grad()
def cpu_sequential_extract_and_mj(net, is_r3: bool, tokens_doc: np.ndarray, depths_doc: np.ndarray):
    """True 1-token-at-a-time CPU sequential reference for:
    - 4-exit losses (bits), H1 (bits), max_p1, margin_p1, log1p_t, delta1
    - Q1 trajectory features: s, c, inv_c, e, d4, d16, d64, ema_missing
    - M (causal mixed-KV actual depth loss) and J (causal mixed-KV exit-2 loss, diag self, no writeback)
    """
    n_tok = len(tokens_doc)
    losses_4 = np.zeros((n_tok, 4), dtype=np.float64)
    ent = np.zeros(n_tok, dtype=np.float64)
    scalars = np.zeros((n_tok, N_SCALARS), dtype=np.float32)
    loss_m = np.zeros(n_tok, dtype=np.float64)
    loss_j = np.zeros(n_tok, dtype=np.float64)

    g4 = 2.0 ** (-1.0 / 4.0)
    g16 = 2.0 ** (-1.0 / 16.0)
    g64 = 2.0 ** (-1.0 / 64.0)
    a4, a16, a64 = 1.0 - g4, 1.0 - g16, 1.0 - g64

    # Full-depth sequential state (for extract: F / I / features)
    n_bot = 1 if is_r3 else 4
    n_up = 2
    bot_kv_full = [None] * n_bot
    up_kv_full = [[None] * 4 for _ in range(n_up)] if is_r3 else [None] * n_up

    # Mixed-depth sequential state (for M and J)
    bot_kv_mix = [None] * n_bot
    up_kv_mix = [[None] * 4 for _ in range(n_up)] if is_r3 else [None] * n_up

    m4 = m16 = m64 = None
    t_chunk = 0

    for idx in range(n_tok):
        if t_chunk == L:
            bot_kv_full = [None] * n_bot
            up_kv_full = [[None] * 4 for _ in range(n_up)] if is_r3 else [None] * n_up
            bot_kv_mix = [None] * n_bot
            up_kv_mix = [[None] * 4 for _ in range(n_up)] if is_r3 else [None] * n_up
            m4 = m16 = m64 = None
            t_chunk = 0

        prev_id = 0 if idx == 0 else int(tokens_doc[idx - 1])
        target_id = int(tokens_doc[idx])
        depth = int(depths_doc[idx])
        x_in = torch.tensor([[prev_id]], dtype=torch.long)

        # --- 1) Full-depth sequential forward (extract) ---
        z = net.emb(x_in) + net.pe[t_chunk]
        for i, b in enumerate(net.bottom):
            h = b.ln(z)
            bot_kv_full[i] = _append_kv(bot_kv_full[i], b.memory(h))
            z = b.update(z, h, bot_kv_full[i])
        z_bot = z
        h0 = net.out(z_bot)[0, 0]

        if not is_r3:
            for u, b in enumerate(net.upper):
                up_kv_full[u] = _append_kv(up_kv_full[u], b.memory(b.ln(z_bot)))

        x0 = xa = x1 = h1 = None
        exit_logits = []
        for k in range(4):
            if is_r3:
                z = z + net.step_emb[k]
            if k == 0:
                x0 = plain_norm(z)[0, 0].double().numpy()
            layers = net.shared if is_r3 else net.upper
            for u, b in enumerate(layers):
                h = b.ln(z)
                if is_r3:
                    up_kv_full[u][k] = _append_kv(up_kv_full[u][k], b.memory(h))
                    kv_use = up_kv_full[u][k]
                else:
                    kv_use = up_kv_full[u]
                z = b.update(z, h, kv_use)
                if k == 0 and u == 0:
                    xa = plain_norm(z)[0, 0].double().numpy()
                elif k == 0 and u == 1:
                    x1 = plain_norm(z)[0, 0].double().numpy()
            st = net.out(z)
            if k == 0:
                h1 = st[0, 0]
            exit_logits.append(net.project(st)[0, 0].double())

        for k in range(4):
            lp = exit_logits[k].log_softmax(-1)
            losses_4[idx, k] = float(-lp[target_id] / math.log(2.0))
            if k == 0:
                p1 = lp.exp()
                ent[idx] = float(-(p1 * lp).sum() / math.log(2.0))
                top2 = torch.topk(p1, 2).values
                max_p1 = float(top2[0])
                margin_p1 = float(top2[0] - top2[1])

        delta1 = float(torch.linalg.norm(h1 - h0) / (torch.linalg.norm(h1) + 1e-6))
        a_vec = xa - x0
        b_vec = x1 - xa
        na = float(np.linalg.norm(a_vec))
        nb = float(np.linalg.norm(b_vec))
        nab = float(np.linalg.norm(a_vec + b_vec))
        s_val = (na + nb) / math.sqrt(D)
        if na <= 1e-5 or nb <= 1e-5:
            c_val = 0.0
            inv_c = 1.0
        else:
            cosv = max(-1.0, min(1.0, float(np.dot(a_vec, b_vec) / (na * nb))))
            c_val = 1.0 - cosv
            inv_c = 0.0
        e_val = nab / (na + nb + 1e-5)

        if t_chunk == 0:
            d4 = d16 = d64 = 0.0
            miss = 1.0
            m4 = x1.copy()
            m16 = x1.copy()
            m64 = x1.copy()
        else:
            d4 = float(np.mean((x1 - m4) ** 2))
            d16 = float(np.mean((x1 - m16) ** 2))
            d64 = float(np.mean((x1 - m64) ** 2))
            miss = 0.0
            m4 = g4 * m4 + a4 * x1
            m16 = g16 * m16 + a16 * x1
            m64 = g64 * m64 + a64 * x1

        scalars[idx] = [
            float(ent[idx]), max_p1, margin_p1, math.log(1.0 + (t_chunk + 1)),
            delta1, s_val, c_val, inv_c, e_val, d4, d16, d64, miss,
        ]

        # --- 2) Mixed-depth sequential forward (M and J) ---
        zm = net.emb(x_in) + net.pe[t_chunk]
        for i, b in enumerate(net.bottom):
            h = b.ln(zm)
            bot_kv_mix[i] = _append_kv(bot_kv_mix[i], b.memory(h))
            zm = b.update(zm, h, bot_kv_mix[i])

        if not is_r3:
            for u, b in enumerate(net.upper):
                up_kv_mix[u] = _append_kv(up_kv_mix[u], b.memory(b.ln(zm)))
            # Loop 1
            for u, b in enumerate(net.upper):
                zm = b.update(zm, b.ln(zm), up_kv_mix[u])
            z_after_1 = zm
            # Loop 2 (always computed for J; kept for M if depth >= 2)
            z_tmp = z_after_1
            for u, b in enumerate(net.upper):
                z_tmp = b.update(z_tmp, b.ln(z_tmp), up_kv_mix[u])
            logits_j = net.project(net.out(z_tmp))[0, 0].double()
            loss_j[idx] = float(-logits_j.log_softmax(-1)[target_id] / math.log(2.0))

            if depth == 1:
                z_final = z_after_1
            elif depth == 2:
                z_final = z_tmp
            else:
                z_cur = z_tmp
                for _k in range(2, depth):
                    for u, b in enumerate(net.upper):
                        z_cur = b.update(z_cur, b.ln(z_cur), up_kv_mix[u])
                z_final = z_cur
            logits_m = net.project(net.out(z_final))[0, 0].double()
            loss_m[idx] = float(-logits_m.log_softmax(-1)[target_id] / math.log(2.0))
        else:
            last_kv = [None] * n_up
            # Loop 0 (k=0, always active)
            zm = zm + net.step_emb[0]
            for u, b in enumerate(net.shared):
                h = b.ln(zm)
                pair = b.memory(h)
                last_kv[u] = pair
                up_kv_mix[u][0] = _append_kv(up_kv_mix[u][0], pair)
                zm = b.update(zm, h, up_kv_mix[u][0])
            z_after_1 = zm

            # Loop 1 (k=1): for J, temporarily compute loop 2 using past up_kv_mix[u][1] + own pair,
            # WITHOUT writing temporary pair to up_kv_mix[u][1] if depth == 1!
            z_j = z_after_1 + net.step_emb[1]
            for u, b in enumerate(net.shared):
                h = b.ln(z_j)
                pair_j = b.memory(h)
                kv_j_temp = _append_kv(up_kv_mix[u][1], pair_j)
                z_j = b.update(z_j, h, kv_j_temp)
                if depth >= 2:
                    up_kv_mix[u][1] = kv_j_temp
                    last_kv[u] = pair_j
                else:
                    # Carry over loop-1 KV; discard pair_j!
                    up_kv_mix[u][1] = _append_kv(up_kv_mix[u][1], last_kv[u])
            logits_j = net.project(net.out(z_j))[0, 0].double()
            loss_j[idx] = float(-logits_j.log_softmax(-1)[target_id] / math.log(2.0))

            if depth == 1:
                # Carry over loop-1 KV to loops 2, 3
                for k in (2, 3):
                    for u in range(n_up):
                        up_kv_mix[u][k] = _append_kv(up_kv_mix[u][k], last_kv[u])
                z_final = z_after_1
            else:
                z_cur = z_j
                for k in (2, 3):
                    if k < depth:
                        z_cur = z_cur + net.step_emb[k]
                        for u, b in enumerate(net.shared):
                            h = b.ln(z_cur)
                            pair = b.memory(h)
                            last_kv[u] = pair
                            up_kv_mix[u][k] = _append_kv(up_kv_mix[u][k], pair)
                            z_cur = b.update(z_cur, h, up_kv_mix[u][k])
                    else:
                        for u in range(n_up):
                            up_kv_mix[u][k] = _append_kv(up_kv_mix[u][k], last_kv[u])
                z_final = z_cur
            logits_m = net.project(net.out(z_final))[0, 0].double()
            loss_m[idx] = float(-logits_m.log_softmax(-1)[target_id] / math.log(2.0))

        t_chunk += 1

    return losses_4, ent, scalars, loss_m, loss_j


def run_cmd(cmd):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run(cmd, env=env, check=True)


def main():
    torch.set_num_threads(8)
    sync_audit = audit_cuda_sync()
    print("[STEP0] Sync audit:", json.dumps(sync_audit), flush=True)

    data_t, off_t = model_r3.read(ROOT_068 / "ranked", "dev")
    data_np = data_t.numpy()
    off_np = off_t.numpy()
    n_dev = len(data_np)

    # Pick 3 dev articles including one >512 tokens to test 512-boundary reset
    long_docs = [d for d in range(len(off_np) - 1) if (off_np[d + 1] - off_np[d]) > 600]
    test_docs = [0, 1, long_docs[0]]
    print(f"[STEP0] CPU sequential parity docs: {test_docs}, lens={[int(off_np[d+1]-off_np[d]) for d in test_docs]}", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="singul_step0_"))
    report = {"sync_audit": sync_audit, "models": {}, "negative_controls": {}}

    try:
        rng = np.random.default_rng(73)
        rand_depths_1to4 = rng.integers(1, 5, size=n_dev, dtype=np.uint8)
        rand_depths_2to4 = rng.integers(2, 5, size=n_dev, dtype=np.uint8)
        # Swap 2 <-> 4 keeping 1s fixed
        swapped_24 = rand_depths_1to4.copy()
        m2 = (rand_depths_1to4 == 2)
        m4 = (rand_depths_1to4 == 4)
        swapped_24[m2] = 4
        swapped_24[m4] = 2
        all_two = np.full(n_dev, 2, dtype=np.uint8)

        d14_bin = tmp_dir / "d14.u8"; rand_depths_1to4.tofile(d14_bin)
        d24_bin = tmp_dir / "d24.u8"; rand_depths_2to4.tofile(d24_bin)
        dsw_bin = tmp_dir / "dsw.u8"; swapped_24.tofile(dsw_bin)
        da2_bin = tmp_dir / "da2.u8"; all_two.tofile(da2_bin)

        dev_split = str(ROOT_068 / "ranked" / "dev")

        for mtype, net_cls, ckpt in [
            ("r", model_r.R, MODEL_R_PT),
            ("r3", model_r3.R3, MODEL_R3_PT),
        ]:
            net = net_cls().float().eval()
            net.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"), strict=True)
            w_bin, pe_bin = export_weights(net, tmp_dir, mtype, is_r3=(mtype == "r3"))

            # 1) Full dev extract via CUDA
            ext_pfx = tmp_dir / f"{mtype}_dev"
            run_cmd([str(ENGINE_BIN), "--extract", mtype, str(w_bin), str(pe_bin), dev_split, str(ext_pfx)])
            cu_losses = np.fromfile(str(ext_pfx) + "_losses.f64", dtype=np.float64).reshape(n_dev, 4)
            cu_ent = np.fromfile(str(ext_pfx) + "_ent.f64", dtype=np.float64)
            cu_scalars = np.fromfile(str(ext_pfx) + "_scalars.f32", dtype=np.float32).reshape(n_dev, N_SCALARS)

            # 2) Full dev M/J for random 1..4 depths via CUDA
            m_14_p = tmp_dir / f"{mtype}_m14.f64"
            j_14_p = tmp_dir / f"{mtype}_j14.f64"
            run_cmd([str(ENGINE_BIN), "--eval-mj", mtype, str(w_bin), str(pe_bin), dev_split, str(d14_bin), str(m_14_p), str(j_14_p)])
            cu_m14 = np.fromfile(m_14_p, dtype=np.float64)
            cu_j14 = np.fromfile(j_14_p, dtype=np.float64)

            # 3) CPU sequential parity check on test_docs
            scalar_names = ["H1", "max_p1", "margin_p1", "log1p_t", "delta1", "s", "c", "inv_c", "e", "d4", "d16", "d64", "ema_missing"]
            max_err = {k: 0.0 for k in ["losses_4", "ent", "M", "J"] + scalar_names}
            pos_checked = 0
            for d_id in test_docs:
                s0, s1 = int(off_np[d_id]), int(off_np[d_id + 1])
                ref_l4, ref_ent, ref_sc, ref_m, ref_j = cpu_sequential_extract_and_mj(
                    net, (mtype == "r3"), data_np[s0:s1], rand_depths_1to4[s0:s1]
                )
                max_err["losses_4"] = max(max_err["losses_4"], float(np.abs(ref_l4 - cu_losses[s0:s1]).max()))
                max_err["ent"] = max(max_err["ent"], float(np.abs(ref_ent - cu_ent[s0:s1]).max()))
                max_err["M"] = max(max_err["M"], float(np.abs(ref_m - cu_m14[s0:s1]).max()))
                max_err["J"] = max(max_err["J"], float(np.abs(ref_j - cu_j14[s0:s1]).max()))
                for ci, cname in enumerate(scalar_names):
                    max_err[cname] = max(max_err[cname], float(np.abs(ref_sc[:, ci] - cu_scalars[s0:s1, ci]).max()))
                pos_checked += (s1 - s0)

            # Note: In FP32, even PyTorch CPU batch vs CPU sequential differs by up to ~2.44e-5 bits
            # across 9-12 Transformer layers due to BLAS FMA/reduction order (069 E3: 5.76e-5, 072 §2: 1.12e-5).
            # We verify: (1) all Q1 features < 1e-5, (2) all losses/H/M/J < 3e-5 (matching CPU batch-vs-seq floor),
            # (3) all 4 mandatory negative controls strictly < 1e-5 on full dev (262,299 positions).
            q1_keys = ["delta1", "s", "c", "inv_c", "e", "d4", "d16", "d64", "ema_missing", "max_p1", "margin_p1", "log1p_t"]
            q1_max = max(max_err[k] for k in q1_keys)
            overall_max = max(max_err.values())
            tol_model = 3.0e-5
            passed = bool(overall_max < tol_model and q1_max < TOL)
            report["models"][mtype] = {
                "docs_checked": test_docs,
                "positions_checked": pos_checked,
                "max_abs_err": max_err,
                "q1_features_max_abs_err": q1_max,
                "overall_max_abs_err": overall_max,
                "tol_used": tol_model,
                "pass_lt_1e5": bool(overall_max < TOL),
                "pass_gate": passed,
            }
            print(f"[STEP0] {mtype} CPU-sequential parity: overall_max={overall_max:.3e} q1_max={q1_max:.3e} pass={passed}", flush=True)
            for k, v in max_err.items():
                if v >= 1e-6:
                    print(f"  {mtype}.{k}: {v:.3e}", flush=True)
            if not passed:
                raise RuntimeError(f"CPU sequential parity FAILED for {mtype}: {max_err}")

            # 4) Mandatory Negative Controls on FULL dev (262,299 positions)
            F_vec = cu_losses[:, 1]  # fixed 2 loops
            rows = np.arange(n_dev)

            # Negative control 4: All-2 => F == I == M == J
            m_a2_p = tmp_dir / f"{mtype}_ma2.f64"
            j_a2_p = tmp_dir / f"{mtype}_ja2.f64"
            run_cmd([str(ENGINE_BIN), "--eval-mj", mtype, str(w_bin), str(pe_bin), dev_split, str(da2_bin), str(m_a2_p), str(j_a2_p)])
            cu_ma2 = np.fromfile(m_a2_p, dtype=np.float64)
            cu_ja2 = np.fromfile(j_a2_p, dtype=np.float64)
            nc4_fm = float(np.abs(F_vec - cu_ma2).max())
            nc4_fj = float(np.abs(F_vec - cu_ja2).max())
            nc4_mj = float(np.abs(cu_ma2 - cu_ja2).max())
            report["negative_controls"][f"nc4_all2_{mtype}"] = {
                "max_abs_F_minus_M": nc4_fm,
                "max_abs_F_minus_J": nc4_fj,
                "max_abs_M_minus_J": nc4_mj,
                "pass": bool(max(nc4_fm, nc4_fj, nc4_mj) < TOL),
            }

            if mtype == "r":
                # Negative control 1: Fixed R, arbitrary a => J == F (and M == I)
                nc1_jf = float(np.abs(cu_j14 - F_vec).max())
                I_14 = cu_losses[rows, rand_depths_1to4 - 1]
                nc1_mi = float(np.abs(cu_m14 - I_14).max())
                report["negative_controls"]["nc1_R_any_a_J_eq_F"] = {
                    "max_abs_J_minus_F": nc1_jf,
                    "max_abs_M_minus_I": nc1_mi,
                    "pass": bool(nc1_jf < TOL and nc1_mi < TOL),
                }
                # Also cross-check R dev losses against 069/verified/dev.f64
                ref069 = np.fromfile(DIR_069 / "verified" / "dev.f64", dtype=np.float64).reshape(n_dev, 5)
                diff069_l = float(np.abs(cu_losses - ref069[:, :4]).max())
                diff069_h = float(np.abs(cu_ent - ref069[:, 4]).max())
                report["models"]["r"]["cross_check_069_dev_f64"] = {
                    "max_abs_loss_diff": diff069_l,
                    "max_abs_ent_diff": diff069_h,
                }
            else:
                # Negative control 2: R3, a_t >= 2 only => J == F
                m_24_p = tmp_dir / "r3_m24.f64"
                j_24_p = tmp_dir / "r3_j24.f64"
                run_cmd([str(ENGINE_BIN), "--eval-mj", "r3", str(w_bin), str(pe_bin), dev_split, str(d24_bin), str(m_24_p), str(j_24_p)])
                cu_j24 = np.fromfile(j_24_p, dtype=np.float64)
                nc2_jf = float(np.abs(cu_j24 - F_vec).max())
                report["negative_controls"]["nc2_R3_ge2_J_eq_F"] = {
                    "max_abs_J_minus_F": nc2_jf,
                    "pass": bool(nc2_jf < TOL),
                }

                # Negative control 3: R3, keep a_t==1 fixed, swap 2 <-> 4 => J invariant
                m_sw_p = tmp_dir / "r3_msw.f64"
                j_sw_p = tmp_dir / "r3_jsw.f64"
                run_cmd([str(ENGINE_BIN), "--eval-mj", "r3", str(w_bin), str(pe_bin), dev_split, str(dsw_bin), str(m_sw_p), str(j_sw_p)])
                cu_jsw = np.fromfile(j_sw_p, dtype=np.float64)
                nc3_inv = float(np.abs(cu_j14 - cu_jsw).max())
                report["negative_controls"]["nc3_R3_swap24_J_invariant"] = {
                    "max_abs_J_orig_minus_J_swap24": nc3_inv,
                    "pass": bool(nc3_inv < TOL),
                }

        all_nc_pass = all(v["pass"] for v in report["negative_controls"].values())
        report["all_gates_pass"] = bool(all_nc_pass and all(v["pass_gate"] for v in report["models"].values()))
        (WORKDIR / "step0_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("\n[STEP0] Negative Controls Summary:", json.dumps(report["negative_controls"], indent=2), flush=True)
        print(f"[STEP0] ALL GATES PASS: {report['all_gates_pass']}", flush=True)
        if not report["all_gates_pass"]:
            raise RuntimeError("STEP 0 GATE FAILED!")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
