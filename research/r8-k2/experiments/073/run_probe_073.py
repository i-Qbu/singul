#!/usr/bin/env python3
"""Consultation 070/073: PROBE_FIRST (Q2 trajectory & multi-scale feature probe + J history decomposition)
on Tesla P40 (0 CCU) for both fixed R (069/verified/model.pt) and R3 (072/model_r3_s4096_seed67.pt).
Strict rules:
- Never touch sealed_test.
- Never reuse old R caches; fresh extraction on train_sel (1,048,922) and dev (320 docs, 262,299).
- Delete all temporary caches >50 MB before exit.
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
from torch import nn
from tokenizers import Tokenizer

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_069 = Path(__file__).resolve().parent.parent / "069"
DIR_072 = Path(__file__).resolve().parent.parent / "072"
WORKDIR = Path(__file__).resolve().parent
ENGINE_BIN = WORKDIR / "probe_engine_p40"

MODEL_R_PT = DIR_069 / "verified" / "model.pt"
MODEL_R3_PT = DIR_072 / "model_r3_s4096_seed67.pt"

sys.path.insert(0, str(ROOT_068))
sys.path.insert(0, str(DIR_072))
import gates  # noqa: E402
import model as model_r  # noqa: E402
import model_r3  # noqa: E402

D_MODEL = 256
V_VOCAB = 4096
N_SCALARS = 13
SEED = 73
BOOT_N = 2000
BOOT_SEED = 20261216

ARM_SPECS = {
    "A":        {"in_dim": D_MODEL + 2,  "hidden": 64,  "feat_macs": 3 * D_MODEL},
    "B":        {"in_dim": D_MODEL + 3,  "hidden": 64,  "feat_macs": 10 * D_MODEL},
    "C1":       {"in_dim": D_MODEL + 6,  "hidden": 64,  "feat_macs": 12 * D_MODEL},
    "G_single": {"in_dim": D_MODEL + 8,  "hidden": 64,  "feat_macs": 16 * D_MODEL},
    "G_rep":    {"in_dim": D_MODEL + 12, "hidden": 64,  "feat_macs": 16 * D_MODEL},
    "G":        {"in_dim": D_MODEL + 12, "hidden": 64,  "feat_macs": 24 * D_MODEL},
    "A_wide":   {"in_dim": D_MODEL + 2,  "hidden": 128, "feat_macs": 3 * D_MODEL},
}
ARM_ORDER = ["A", "B", "C1", "G_single", "G_rep", "G", "A_wide"]


def cost_exact(model_type: str, lengths: np.ndarray, in_dim: int = 0, hidden: int = 0, feat_macs: int = 0) -> np.ndarray:
    """Exact FLOPs (2 * MACs) including selector MLP and extra O(d) feature computation."""
    n = np.asarray(lengths, dtype=np.float64)[:, None]
    k = np.arange(1, 5, dtype=np.float64)
    if model_type == "r":
        base = 4.0 * (12.0 * D_MODEL ** 2 + 2.0 * n * D_MODEL) + 4.0 * D_MODEL ** 2 + D_MODEL * V_VOCAB
        again = 2.0 * (10.0 * D_MODEL ** 2 + 2.0 * n * D_MODEL)
    elif model_type == "r3":
        base = 1.0 * (12.0 * D_MODEL ** 2 + 2.0 * n * D_MODEL) + D_MODEL * V_VOCAB
        again = 2.0 * (12.0 * D_MODEL ** 2 + 2.0 * n * D_MODEL)
    else:
        raise ValueError(model_type)
    mlp_macs = float((in_dim + 4) * hidden) if hidden > 0 else 0.0
    return 2.0 * (base + float(feat_macs) + mlp_macs + k * again)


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


def run_gpu(cmd):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    subprocess.run(cmd, env=env, check=True)


def run_extract(model_type: str, w_bin: Path, pe_bin: Path, split_name: str, out_dir: Path):
    assert split_name in ("train_sel", "dev"), f"Forbidden split: {split_name}"
    out_pfx = out_dir / f"{model_type}_{split_name}"
    run_gpu([
        str(ENGINE_BIN), "--extract", model_type,
        str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / split_name),
        str(out_pfx),
    ])
    return out_pfx


def load_extracted(out_pfx: Path, n_tok: int):
    h1 = np.fromfile(str(out_pfx) + "_h1.f16", dtype=np.float16).reshape(n_tok, D_MODEL)
    scalars = np.fromfile(str(out_pfx) + "_scalars.f32", dtype=np.float32).reshape(n_tok, N_SCALARS)
    losses = np.fromfile(str(out_pfx) + "_losses.f64", dtype=np.float64).reshape(n_tok, 4)
    ent = np.fromfile(str(out_pfx) + "_ent.f64", dtype=np.float64)
    lens = np.fromfile(str(out_pfx) + "_lens.i32", dtype=np.int32)
    return h1, scalars, losses, ent, lens


def run_eval_mj(model_type: str, w_bin: Path, pe_bin: Path, depths_0idx: np.ndarray, out_dir: Path, tag: str):
    depths_1idx = (depths_0idx.astype(np.uint8) + 1)
    assert depths_1idx.min() >= 1 and depths_1idx.max() <= 4
    d_bin = out_dir / f"d_{model_type}_{tag}.u8"
    m_bin = out_dir / f"m_{model_type}_{tag}.f64"
    j_bin = out_dir / f"j_{model_type}_{tag}.f64"
    depths_1idx.tofile(d_bin)
    run_gpu([
        str(ENGINE_BIN), "--eval-mj", model_type,
        str(w_bin), str(pe_bin),
        str(ROOT_068 / "ranked" / "dev"),
        str(d_bin), str(m_bin), str(j_bin),
    ])
    m_loss = np.fromfile(m_bin, dtype=np.float64)
    j_loss = np.fromfile(j_bin, dtype=np.float64)
    assert len(m_loss) == len(depths_0idx) and len(j_loss) == len(depths_0idx)
    return m_loss, j_loss


def build_features(h1_f16: np.ndarray, scalars: np.ndarray, arm_name: str) -> np.ndarray:
    """Scalar indices:
    0:H1, 1:max_p1, 2:margin_p1, 3:log1p_t, 4:delta1,
    5:s, 6:c, 7:inv_c, 8:e, 9:d4, 10:d16, 11:d64, 12:ema_missing
    """
    n = len(h1_f16)
    in_dim = ARM_SPECS[arm_name]["in_dim"]
    out = np.empty((n, in_dim), dtype=np.float32)
    out[:, :D_MODEL] = h1_f16
    # A / A_wide: h1, log1p_t, delta1
    out[:, D_MODEL] = scalars[:, 3]
    out[:, D_MODEL + 1] = scalars[:, 4]
    if arm_name in ("A", "A_wide"):
        return out
    # B: + s
    out[:, D_MODEL + 2] = scalars[:, 5]
    if arm_name == "B":
        return out
    # C1: + c, inv_c, e
    out[:, D_MODEL + 3] = scalars[:, 6]
    out[:, D_MODEL + 4] = scalars[:, 7]
    out[:, D_MODEL + 5] = scalars[:, 8]
    if arm_name == "C1":
        return out
    # G_single: + d16, ema_missing
    if arm_name == "G_single":
        out[:, D_MODEL + 6] = scalars[:, 10]
        out[:, D_MODEL + 7] = scalars[:, 12]
        return out
    # G_rep: + d16 repeated 5x + ema_missing (exact same dim/params as G)
    if arm_name == "G_rep":
        for j in range(5):
            out[:, D_MODEL + 6 + j] = scalars[:, 10]
        out[:, D_MODEL + 11] = scalars[:, 12]
        return out
    # G: + d4, d16, d64, (d4 - d16), (d16 - d64), ema_missing
    if arm_name == "G":
        d4 = scalars[:, 9]
        d16 = scalars[:, 10]
        d64 = scalars[:, 11]
        out[:, D_MODEL + 6] = d4
        out[:, D_MODEL + 7] = d16
        out[:, D_MODEL + 8] = d64
        out[:, D_MODEL + 9] = d4 - d16
        out[:, D_MODEL + 10] = d16 - d64
        out[:, D_MODEL + 11] = scalars[:, 12]
        return out
    raise ValueError(arm_name)


class SelectorMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mu) / self.sd)

    def predict_gains(self, x: torch.Tensor) -> torch.Tensor:
        v = self.forward(x)
        return v - v[:, :1]


def train_selector(
    arm_name: str,
    x_np: np.ndarray,
    gains_np: np.ndarray,
    hidden: int,
    epochs: int = 8,
    batch_size: int = 4096,
    lr: float = 3e-3,
    seed: int = SEED,
):
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    n, in_dim = x_np.shape

    mlp = SelectorMLP(in_dim, hidden)
    x_t = torch.from_numpy(x_np)
    g_t = torch.from_numpy(gains_np)

    # Standardization statistics from train_sel ONLY
    with torch.no_grad():
        mu = x_t.mean(0)
        sd = x_t.std(0).clamp_min(1e-5)
        mlp.mu.copy_(mu)
        mlp.sd.copy_(sd)

    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, n // batch_size)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

    t0 = time.time()
    step = 0
    last_loss = 0.0
    for _ep in range(epochs):
        perm = np_rng.permutation(n)
        for b in range(steps_per_epoch):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            xb = x_t[idx]
            gb = g_t[idx]
            pred = mlp.predict_gains(xb)
            loss = (pred - gb)[:, 1:].square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            last_loss = float(loss.detach())
            step += 1
    elapsed = time.time() - t0
    print(f"  [TRAIN] {arm_name:8s} dim={in_dim:3d} hid={hidden:3d} steps={step} loss={last_loss:.6f} ({elapsed:.1f}s)", flush=True)
    mlp.eval()
    return mlp, {
        "in_dim": in_dim,
        "hidden": hidden,
        "epochs": epochs,
        "steps": step,
        "final_loss": last_loss,
        "train_sec": elapsed,
    }


@torch.no_grad()
def infer_gains(mlp: SelectorMLP, x_np: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    n = len(x_np)
    out = np.empty((n, 4), dtype=np.float64)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        out[s:e] = mlp.predict_gains(torch.from_numpy(x_np[s:e])).numpy().astype(np.float64)
    return out


def build_doc_info(split_name: str, tok: Tokenizer):
    data_t, off_t = model_r3.read(ROOT_068 / "ranked", split_name)
    data_np = data_t.numpy()
    off_np = off_t.numpy()
    n_tok = len(data_np)
    n_docs = len(off_np) - 1
    doc_ids = np.empty(n_tok, dtype=np.int64)
    prev_tok = np.empty(n_tok, dtype=np.int64)
    for d in range(n_docs):
        s0, s1 = int(off_np[d]), int(off_np[d + 1])
        doc_ids[s0:s1] = d
        prev_tok[s0] = 0
        if s1 > s0 + 1:
            prev_tok[s0 + 1:s1] = data_np[s0:s1 - 1]
    seq = gates.raw_bytes(tok)
    byte_lens = np.array([len(seq[v]) for v in data_np], dtype=np.float64)
    classes = np.array([0 if not b else 1 if b[0] < 128 else 2 if b[0] < 192 else 3 for b in seq])
    art_bytes = np.array([byte_lens[int(off_np[d]):int(off_np[d + 1])].sum() for d in range(n_docs)], dtype=np.float64)
    return doc_ids, prev_tok, off_np, data_np, byte_lens, classes, art_bytes


def article_sums(pos_vals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    n_docs = len(offsets) - 1
    out = np.empty(n_docs, dtype=np.float64)
    for d in range(n_docs):
        out[d] = pos_vals[int(offsets[d]):int(offsets[d + 1])].sum()
    return out


def article_corr_stats(y_true: np.ndarray, y_pred: np.ndarray, offsets: np.ndarray):
    """Precompute exact per-article sufficient statistics for exact cluster-bootstrap Pearson r."""
    n_docs = len(offsets) - 1
    st = np.empty((n_docs, 6), dtype=np.float64)  # n, sx, sy, sxx, syy, sxy
    for d in range(n_docs):
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        x = y_pred[s0:s1]
        y = y_true[s0:s1]
        st[d, 0] = float(s1 - s0)
        st[d, 1] = float(x.sum())
        st[d, 2] = float(y.sum())
        st[d, 3] = float((x * x).sum())
        st[d, 4] = float((y * y).sum())
        st[d, 5] = float((x * y).sum())
    return st


def boot_corr_from_stats(st: np.ndarray, idx: np.ndarray) -> np.ndarray:
    agg = st[idx].sum(axis=1)  # (B, 6)
    n, sx, sy, sxx, syy, sxy = agg[:, 0], agg[:, 1], agg[:, 2], agg[:, 3], agg[:, 4], agg[:, 5]
    cov = sxy - (sx * sy) / n
    vx = np.maximum(sxx - (sx * sx) / n, 1e-30)
    vy = np.maximum(syy - (sy * sy) / n, 1e-30)
    return cov / np.sqrt(vx * vy)


def point_corr_from_stats(st: np.ndarray) -> float:
    agg = st.sum(axis=0)
    n, sx, sy, sxx, syy, sxy = agg
    cov = sxy - (sx * sy) / n
    vx = max(sxx - (sx * sx) / n, 1e-30)
    vy = max(syy - (sy * sy) / n, 1e-30)
    return float(cov / math.sqrt(vx * vy))


def ci95(arr: np.ndarray):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [float(lo), float(hi)]


def calibrate_5fold(
    g_hat: np.ndarray,
    c_arm: np.ndarray,
    c_fixed: np.ndarray,
    k_budget: float,
    doc_ids: np.ndarray,
):
    """Article-level 5-fold lambda calibration:
    For each fold f in 0..4, calibrate lambda ONLY on the other 4 folds' costs/predictions,
    then apply fixed lambda to fold f. Ties break to shallower depth (numpy argmax).
    """
    n_tok = len(g_hat)
    depths = np.empty(n_tok, dtype=np.int64)
    lambdas = []
    fold_ratios = []
    dc = c_arm - c_arm[:, :1]
    rows_all = np.arange(n_tok)

    for f in range(5):
        eval_mask = (doc_ids % 5) == f
        cal_mask = ~eval_mask
        budget_cal = float((c_fixed[cal_mask, 0] + (k_budget - 1.0) * (c_fixed[cal_mask, 1] - c_fixed[cal_mask, 0])).sum())
        lam_f, _, _ = gates.choose(g_hat[cal_mask], c_arm[cal_mask], budget_cal, equalize=True)
        lambdas.append(float(lam_f))
        # Fixed application to held-out fold f
        d_f = (g_hat[eval_mask] - lam_f * dc[eval_mask]).argmax(axis=1)
        depths[eval_mask] = d_f
        b_eval = float((c_fixed[eval_mask, 0] + (k_budget - 1.0) * (c_fixed[eval_mask, 1] - c_fixed[eval_mask, 0])).sum())
        c_eval = float(c_arm[eval_mask][np.arange(len(d_f)), d_f].sum())
        fold_ratios.append(float(c_eval / b_eval))

    total_budget = float((c_fixed[:, 0] + (k_budget - 1.0) * (c_fixed[:, 1] - c_fixed[:, 0])).sum())
    total_actual = float(c_arm[rows_all, depths].sum())
    flops_ratio = float(total_actual / total_budget)
    return depths, {
        "lambdas": lambdas,
        "fold_flops_ratios": fold_ratios,
        "total_budget_flops": total_budget,
        "total_actual_flops": total_actual,
        "flops_ratio": flops_ratio,
        "within_1pct": bool(abs(flops_ratio - 1.0) <= 0.01),
    }


def evaluate_model(
    model_type: str,
    net: torch.nn.Module,
    tmp_dir: Path,
    mode: str,
    saved_models: dict | None,
    n_train: int,
    n_dev: int,
    nb_dev: int,
    tok: Tokenizer,
    dev_doc_info,
):
    print(f"\n================ MODEL: {model_type.upper()} ================", flush=True)
    dev_doc_ids, dev_prev_tok, dev_offsets, dev_tokens, dev_byte_lens, classes, art_bytes = dev_doc_info
    n_docs = len(art_bytes)
    rows = np.arange(n_dev)

    w_bin, pe_bin = export_weights(net, tmp_dir, model_type, is_r3=(model_type == "r3"))

    # Fresh dev extraction
    dev_pfx = run_extract(model_type, w_bin, pe_bin, "dev", tmp_dir)
    dev_h1, dev_scalars, dev_losses, dev_ent, dev_lens = load_extracted(dev_pfx, n_dev)
    true_gains_dev = dev_losses[:, :1] - dev_losses

    models_out = {}
    train_meta = {}
    if mode == "full":
        tr_pfx = run_extract(model_type, w_bin, pe_bin, "train_sel", tmp_dir)
        tr_h1, tr_scalars, tr_losses, _, _ = load_extracted(tr_pfx, n_train)
        tr_gains = (tr_losses[:, :1] - tr_losses).astype(np.float32)

        for arm_name in ARM_ORDER:
            spec = ARM_SPECS[arm_name]
            x_tr = build_features(tr_h1, tr_scalars, arm_name)
            mlp, meta = train_selector(arm_name, x_tr, tr_gains, hidden=spec["hidden"], epochs=8, seed=SEED)
            models_out[arm_name] = mlp
            train_meta[arm_name] = meta
            del x_tr
        del tr_h1, tr_scalars, tr_losses, tr_gains
        # Remove train_sel extracted temp files immediately to keep /tmp tiny
        for sfx in ("_h1.f16", "_scalars.f32", "_losses.f64", "_ent.f64", "_lens.i32"):
            p = Path(str(tr_pfx) + sfx)
            if p.exists():
                p.unlink()
    else:
        assert saved_models is not None
        for arm_name in ARM_ORDER:
            spec = ARM_SPECS[arm_name]
            mlp = SelectorMLP(spec["in_dim"], spec["hidden"])
            mlp.load_state_dict(saved_models[arm_name])
            mlp.eval()
            models_out[arm_name] = mlp

    # Dev predictions & g2/g3/g4 independent diagnostics
    arm_preds = {}
    pred_diag = {}
    g2_stats = {}
    for arm_name in ARM_ORDER:
        x_dev = build_features(dev_h1, dev_scalars, arm_name)
        g_hat = infer_gains(models_out[arm_name], x_dev)
        arm_preds[arm_name] = g_hat
        del x_dev

        per_k = {}
        for k in (1, 2, 3):
            yt = true_gains_dev[:, k]
            yp = g_hat[:, k]
            r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
            mse = float(np.mean((yt - yp) ** 2))
            var = float(np.var(yt))
            r2 = float(1.0 - mse / var) if var > 0 else 0.0
            per_k[f"g{k + 1}"] = {"pearson_r": r_val, "r2": r2, "rmse_bits": float(math.sqrt(mse))}
        pred_diag[arm_name] = per_k
        g2_stats[arm_name] = article_corr_stats(true_gains_dev[:, 1], g_hat[:, 1], dev_offsets)

    # Cluster bootstrap indices (shared across all comparisons for paired article resampling)
    rng_boot = np.random.default_rng(BOOT_SEED)
    boot_idx = rng_boot.integers(0, n_docs, size=(BOOT_N, n_docs))
    boot_bytes = art_bytes[boot_idx].sum(axis=1)

    # g2 correlation difference bootstrap 95% CI
    g2_boot_r = {arm: boot_corr_from_stats(g2_stats[arm], boot_idx) for arm in ARM_ORDER}
    corr_comparisons = {}
    for a1, a2 in [("G", "A"), ("C1", "B"), ("B", "A"), ("G", "G_single"), ("G", "G_rep"), ("G", "C1"), ("A_wide", "A")]:
        diff_pt = point_corr_from_stats(g2_stats[a1]) - point_corr_from_stats(g2_stats[a2])
        diff_b = g2_boot_r[a1] - g2_boot_r[a2]
        lo, hi = np.percentile(diff_b, [2.5, 97.5])
        corr_comparisons[f"{a1}_minus_{a2}"] = {
            "point": float(diff_pt),
            "ci95": [float(lo), float(hi)],
            "ci95_low_gt_0": bool(lo > 0.0),
        }

    # Same-H matched pairs on dev
    edges = np.quantile(dev_ent, np.arange(1, 10) / 10.0)
    pairs = gates.match(dev_ent, dev_lens, dev_doc_ids, classes[dev_prev_tok], edges)

    # Fixed 2-loop baseline (F)
    F2_pos = dev_losses[:, 1]
    F2_bpb = float(F2_pos.sum() / nb_dev)
    art_F2 = article_sums(F2_pos, dev_offsets)
    boot_F2 = art_F2[boot_idx].sum(axis=1) / boot_bytes

    c_fixed = cost_exact(model_type, dev_lens, 0, 0, 0)
    budgets_report = {}

    for k_b in (2.0, 1.5, 2.5):
        b_key = f"{k_b:.1f}"
        total_budget = float((c_fixed[:, 0] + (k_b - 1.0) * (c_fixed[:, 1] - c_fixed[:, 0])).sum())
        fixed_tup = gates.mix(dev_losses, c_fixed, total_budget)
        fixed_mix_bpb = float(fixed_tup[0] / nb_dev)
        _, k1, k2, w_mix = fixed_tup
        fixed_mix_pos = (1.0 - w_mix) * dev_losses[:, k1 - 1] + w_mix * dev_losses[:, k2 - 1]
        art_Fmix = article_sums(fixed_mix_pos, dev_offsets)
        boot_Fmix = art_Fmix[boot_idx].sum(axis=1) / boot_bytes

        arms_b = {}
        art_M_map = {}
        art_I_map = {}
        art_J_map = {}

        for arm_name in ARM_ORDER:
            spec = ARM_SPECS[arm_name]
            c_arm = cost_exact(model_type, dev_lens, spec["in_dim"], spec["hidden"], spec["feat_macs"])
            depths, cal_info = calibrate_5fold(arm_preds[arm_name], c_arm, c_fixed, k_b, dev_doc_ids)

            I_pos = dev_losses[rows, depths]
            M_pos, J_pos = run_eval_mj(model_type, w_bin, pe_bin, depths, tmp_dir, f"{b_key.replace('.', '_')}_{arm_name}")

            I_bpb = float(I_pos.sum() / nb_dev)
            M_bpb = float(M_pos.sum() / nb_dev)
            J_bpb = float(J_pos.sum() / nb_dev)

            art_I = article_sums(I_pos, dev_offsets)
            art_M = article_sums(M_pos, dev_offsets)
            art_J = article_sums(J_pos, dev_offsets)
            art_I_map[arm_name] = art_I
            art_M_map[arm_name] = art_M
            art_J_map[arm_name] = art_J

            # Decomposition (exact identity):
            # F2 - M = (J - M) + (F2 - J)
            # M - I  = (J - F2) + [(F2 - I) - (J - M)]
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
            b_rel_vs_fmix = 100.0 * (boot_Fmix - b_M) / boot_Fmix

            counts = np.bincount(depths, minlength=4)

            # Same-H band swap: independent & true causal M rerun (for main 2.0 budget)
            swap_i_bits = float(gates.paired(dev_losses, depths, pairs))
            swap_m_bits = None
            if b_key == "2.0":
                sw_depths = depths.copy()
                pi, pj = pairs[:, 0], pairs[:, 1]
                sw_depths[pi] = depths[pj]
                sw_depths[pj] = depths[pi]
                M_sw_pos, _ = run_eval_mj(model_type, w_bin, pe_bin, sw_depths, tmp_dir, f"swap_{arm_name}")
                swap_m_bits = float(M_sw_pos.sum() - M_pos.sum())

            arms_b[arm_name] = {
                "F_fixed2_bpb": F2_bpb,
                "F_mix_bpb": fixed_mix_bpb,
                "I_bpb": I_bpb,
                "M_bpb": M_bpb,
                "J_bpb": J_bpb,
                "I_rel_vs_fixed_mix_pct": float(100.0 * (fixed_mix_bpb - I_bpb) / fixed_mix_bpb),
                "M_rel_vs_fixed_mix_pct": float(100.0 * (fixed_mix_bpb - M_bpb) / fixed_mix_bpb),
                "M_rel_vs_fixed_mix_ci95_pct": ci95(b_rel_vs_fmix),
                "M_minus_I_bpb": float(m_minus_i),
                "M_minus_I_ci95_bpb": ci95(b_mi),
                "J_minus_F2_bpb": float(j_minus_f2),
                "J_minus_F2_ci95_bpb": ci95(b_jf),
                "J_minus_F2_ci95_low_gt_0": bool(np.percentile(b_jf, 2.5) > 0.0),
                "residual_deep_bpb": float(residual_deep),
                "J_share_of_M_minus_I_pct": j_share,
                "J_share_ci95_pct": ci95(b_share),
                "depth_counts": counts.tolist(),
                "depth_ratios": (counts / n_dev).tolist(),
                "calibration_5fold": cal_info,
                "swap_I_bits": swap_i_bits,
                "swap_M_bits": swap_m_bits,
            }

        # Pairwise M comparisons (positive = first arm wins, i.e., lower bpb: M_cmp - M_ref > 0)
        m_comparisons = {}
        for ref_arm, cmp_arm in [("G", "A"), ("C1", "B"), ("B", "A"), ("G", "G_single"), ("G", "G_rep"), ("G", "C1"), ("A_wide", "A")]:
            b_ref = art_M_map[ref_arm][boot_idx].sum(axis=1) / boot_bytes
            b_cmp = art_M_map[cmp_arm][boot_idx].sum(axis=1) / boot_bytes
            diff_bpb_pt = float((art_M_map[cmp_arm].sum() - art_M_map[ref_arm].sum()) / nb_dev)
            diff_bpb_b = b_cmp - b_ref
            # 100 * (M_cmp - M_ref) / F_mix (point difference vs fixed mix)
            pt_diff_pt = float(100.0 * diff_bpb_pt / fixed_mix_bpb)
            pt_diff_b = 100.0 * (b_cmp - b_ref) / boot_Fmix
            lo_pt, hi_pt = np.percentile(pt_diff_b, [2.5, 97.5])
            m_comparisons[f"{cmp_arm}_minus_{ref_arm}"] = {
                "diff_bpb_point": diff_bpb_pt,
                "diff_bpb_ci95": ci95(diff_bpb_b),
                "pct_of_F_point": pt_diff_pt,
                "pct_of_F_ci95": [float(lo_pt), float(hi_pt)],
                "ci95_low_gt_0": bool(lo_pt > 0.0),
            }

        budgets_report[b_key] = {
            "fixed_mix_bpb": fixed_mix_bpb,
            "fixed_mix_spec": list(fixed_tup),
            "fixed2_bpb": F2_bpb,
            "arms": arms_b,
            "M_comparisons": m_comparisons,
        }

    # Print compact summary
    b2 = budgets_report["2.0"]
    print(f"\n[{model_type.upper()}] Budget 2.0x (F={b2['fixed2_bpb']:.6f} bpb):", flush=True)
    for arm in ARM_ORDER:
        r_g2 = pred_diag[arm]["g2"]["pearson_r"]
        a = b2["arms"][arm]
        print(
            f"  {arm:8s}: r(g2)={r_g2:.4f} | I={a['I_bpb']:.6f} ({a['I_rel_vs_fixed_mix_pct']:+.4f}%) "
            f"| M={a['M_bpb']:.6f} ({a['M_rel_vs_fixed_mix_pct']:+.4f}%) "
            f"| J={a['J_bpb']:.6f} | M-I={a['M_minus_I_bpb']:+.6f} J-F={a['J_minus_F2_bpb']:+.6f} "
            f"({a['J_share_of_M_minus_I_pct']:5.1f}%) | flops={a['calibration_5fold']['flops_ratio']:.4f} "
            f"| swapM={a['swap_M_bits']:+.1f}b",
            flush=True,
        )

    return {
        "model_type": model_type,
        "train_meta": train_meta,
        "prediction_diagnostics": pred_diag,
        "g2_corr_comparisons": corr_comparisons,
        "budgets": budgets_report,
    }, models_out


def decide_verdict(step0_report: dict, res_r: dict, res_r3: dict):
    """Apply pre-registered decision criteria from Consultation 070 §Q2."""
    all_gates_ok = bool(step0_report.get("all_gates_pass", False))
    budget_ok = True
    for res in (res_r, res_r3):
        for bk in ("2.0", "1.5", "2.5"):
            for arm in ARM_ORDER:
                if not res["budgets"][bk]["arms"][arm]["calibration_5fold"]["within_1pct"]:
                    budget_ok = False

    if not all_gates_ok or not budget_ok:
        return {
            "overall_status": "INVALID",
            "reason": f"gates_ok={all_gates_ok}, budget_ok={budget_ok}",
            "feature_verdict": "INVALID",
            "curvature_verdict": "INVALID",
            "r4_branch": "INVALID",
        }

    # 1. Feature addition verdict on primary R3 (budget 2.0)
    r_G = res_r3["prediction_diagnostics"]["G"]["g2"]["pearson_r"]
    dr_GA = res_r3["g2_corr_comparisons"]["G_minus_A"]
    r_pass = bool((r_G > 0.136) and (dr_GA["point"] >= 0.020) and dr_GA["ci95_low_gt_0"])

    m_AG = res_r3["budgets"]["2.0"]["M_comparisons"]["A_minus_G"]
    m_pass = bool((m_AG["pct_of_F_point"] >= 0.05) and m_AG["ci95_low_gt_0"])

    if r_pass and m_pass:
        feat_verdict = "ADOPT_FEATURES"
    elif r_pass and not m_pass:
        feat_verdict = "R_ONLY_NO_TRAIN_BASIS"
    elif (not r_pass) and m_pass:
        feat_verdict = "ALLOC_IMPROVEMENT_ONLY"
    else:
        feat_verdict = "STOP_FEATURE_ADDITION"

    # 2. Curvature attribution verdict (B vs C1 on R3)
    dr_C1B = res_r3["g2_corr_comparisons"]["C1_minus_B"]
    m_BC1 = res_r3["budgets"]["2.0"]["M_comparisons"]["B_minus_C1"]
    curv_r_sig = bool(dr_C1B["ci95_low_gt_0"] and dr_C1B["point"] > 0.0)
    curv_m_sig = bool(m_BC1["ci95_low_gt_0"] and m_BC1["pct_of_F_point"] > 0.0)
    if curv_r_sig and curv_m_sig:
        curv_verdict = "CURVATURE_SUPPORTED"
    else:
        curv_verdict = "WITHDRAW_CURVATURE_ATTRIBUTION"

    # 3. R4 branch decision from J decomposition on R3 (budget 2.0, primary arms A & G)
    r3_A = res_r3["budgets"]["2.0"]["arms"]["A"]
    r3_G = res_r3["budgets"]["2.0"]["arms"]["G"]
    hist_A = bool(
        (r3_A["M_minus_I_bpb"] > 0.0)
        and (r3_A["J_share_of_M_minus_I_pct"] >= 50.0)
        and r3_A["J_minus_F2_ci95_low_gt_0"]
    )
    hist_G = bool(
        (r3_G["M_minus_I_bpb"] > 0.0)
        and (r3_G["J_share_of_M_minus_I_pct"] >= 50.0)
        and r3_G["J_minus_F2_ci95_low_gt_0"]
    )
    if hist_A and hist_G:
        r4_branch = "R4_PRIORITIZE_STOP1_HISTORY"
    elif (not hist_A) and (not hist_G):
        r4_branch = "R4_RELABEL_DEEP_GAINS_ON_MIXED_KV"
    else:
        r4_branch = "R4_MIXED_CHECK_G_VS_A"

    return {
        "overall_status": "VALID",
        "gates_ok": all_gates_ok,
        "budget_ok": budget_ok,
        "feature_verdict": feat_verdict,
        "feature_checks": {
            "R3_G_r_g2": r_G,
            "R3_G_r_gt_0136": bool(r_G > 0.136),
            "R3_delta_r_G_minus_A": dr_GA,
            "r_pass": r_pass,
            "R3_M_A_minus_G": m_AG,
            "m_pass": m_pass,
        },
        "curvature_verdict": curv_verdict,
        "curvature_checks": {
            "R3_delta_r_C1_minus_B": dr_C1B,
            "R3_M_B_minus_C1": m_BC1,
        },
        "r4_branch": r4_branch,
        "r4_checks": {
            "R3_A_M_minus_I": r3_A["M_minus_I_bpb"],
            "R3_A_J_minus_F": r3_A["J_minus_F2_bpb"],
            "R3_A_J_share_pct": r3_A["J_share_of_M_minus_I_pct"],
            "R3_A_J_ci95_low_gt_0": r3_A["J_minus_F2_ci95_low_gt_0"],
            "R3_G_M_minus_I": r3_G["M_minus_I_bpb"],
            "R3_G_J_minus_F": r3_G["J_minus_F2_bpb"],
            "R3_G_J_share_pct": r3_G["J_share_of_M_minus_I_pct"],
            "R3_G_J_ci95_low_gt_0": r3_G["J_minus_F2_ci95_low_gt_0"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "replay"], default="full")
    args = parser.parse_args()

    t_start = time.time()
    torch.set_num_threads(8)

    step0_path = WORKDIR / "step0_parity_report.json"
    if not step0_path.exists():
        raise RuntimeError("Missing step0_parity_report.json. Run verify_step0.py first.")
    step0_report = json.loads(step0_path.read_text())
    if not step0_report.get("all_gates_pass", False):
        raise RuntimeError("STEP 0 gates did not pass. Stopping.")

    ds_summary = json.loads((ROOT_068 / "ranked" / "summary.json").read_text())
    n_train = int(ds_summary["splits"]["train_sel"]["tokens"])
    n_dev = int(ds_summary["splits"]["dev"]["tokens"])
    nb_dev = int(ds_summary["splits"]["dev"]["bytes"])

    tok = Tokenizer.from_file(str(ROOT_068 / "ranked" / "bpe.json"))
    dev_doc_info = build_doc_info("dev", tok)
    assert int(dev_doc_info[6].sum()) == nb_dev

    ckpt_path = WORKDIR / "selectors_073.pt"
    saved_bundle = None
    if args.mode == "replay":
        saved_bundle = torch.load(ckpt_path, weights_only=False, map_location="cpu")

    tmp_dir = Path(tempfile.mkdtemp(prefix="singul_probe073_"))
    try:
        net_r = model_r.R().float().eval()
        net_r.load_state_dict(torch.load(MODEL_R_PT, weights_only=True, map_location="cpu"), strict=True)
        res_r, models_r = evaluate_model(
            "r", net_r, tmp_dir, args.mode,
            saved_bundle["r"]["models"] if saved_bundle else None,
            n_train, n_dev, nb_dev, tok, dev_doc_info,
        )

        net_r3 = model_r3.R3().float().eval()
        net_r3.load_state_dict(torch.load(MODEL_R3_PT, weights_only=True, map_location="cpu"), strict=True)
        res_r3, models_r3 = evaluate_model(
            "r3", net_r3, tmp_dir, args.mode,
            saved_bundle["r3"]["models"] if saved_bundle else None,
            n_train, n_dev, nb_dev, tok, dev_doc_info,
        )

        if args.mode == "full":
            bundle = {
                "r": {"models": {k: m.state_dict() for k, m in models_r.items()}, "train_meta": res_r["train_meta"]},
                "r3": {"models": {k: m.state_dict() for k, m in models_r3.items()}, "train_meta": res_r3["train_meta"]},
            }
            torch.save(bundle, ckpt_path)
            print(f"\n[SAVE] Saved selector weights to {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)", flush=True)
        else:
            res_r["train_meta"] = saved_bundle["r"]["train_meta"]
            res_r3["train_meta"] = saved_bundle["r3"]["train_meta"]

        verdict = decide_verdict(step0_report, res_r, res_r3)
        elapsed = time.time() - t_start

        summary = {
            "date": "2026-12-16",
            "colab_ccu_used": 0.0,
            "elapsed_sec": elapsed,
            "dev_articles": int(len(dev_doc_info[6])),
            "dev_tokens": n_dev,
            "dev_bytes": nb_dev,
            "train_sel_tokens": n_train,
            "step0_parity_and_negative_controls": step0_report,
            "verdict": verdict,
            "models": {"r": res_r, "r3": res_r3},
        }

        out_json = WORKDIR / "summary.json"
        if args.mode == "replay":
            saved = json.loads(out_json.read_text())
            assert saved["verdict"]["feature_verdict"] == verdict["feature_verdict"]
            assert saved["verdict"]["curvature_verdict"] == verdict["curvature_verdict"]
            assert saved["verdict"]["r4_branch"] == verdict["r4_branch"]
            max_diff = 0.0
            for mt in ("r", "r3"):
                for bk in ("2.0", "1.5", "2.5"):
                    for arm in ARM_ORDER:
                        for fld in ("I_bpb", "M_bpb", "J_bpb"):
                            d = abs(saved["models"][mt]["budgets"][bk]["arms"][arm][fld] - summary["models"][mt]["budgets"][bk]["arms"][arm][fld])
                            max_diff = max(max_diff, d)
            print(f"\n[REPLAY-073] max_bpb_diff={max_diff:.3e} (threshold < 1e-9)", flush=True)
            assert max_diff < 1e-9, f"Replay drift: {max_diff}"
            print("[REPLAY-073] EXACT MATCH VERIFIED (exit 0)", flush=True)
        else:
            out_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print("\n================ FINAL VERDICT ================", flush=True)
            print(json.dumps(verdict, indent=2), flush=True)
            print(f"[DONE] Total elapsed: {elapsed:.1f}s", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"[CLEANUP] Removed temp dir {tmp_dir}", flush=True)


if __name__ == "__main__":
    main()
