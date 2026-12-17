#!/usr/bin/env python3
"""Estimate causal empirical elapsed-length hazard tables (h_coarse[1..512], h_fine_nc[1..512])
STRICTLY from train_main ONLY (never touching dev or sealed_test).
Uses 082 R8-Full's boundary sequence on train_main, with Laplace smoothing for rare long spans.
Outputs: rand_hazard_train_main.bin (1024 float32 = 4 KB) + rand_hazard_meta.json.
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

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_082 = Path(__file__).resolve().parent.parent / "082"
WORKDIR = Path(__file__).resolve().parent
BIN_R8 = WORKDIR / "train_r8_083"

sys.path.insert(0, str(DIR_082))
import model_r8_082 as m8  # noqa: E402


def main():
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "1").split(",")[0]
    tmp_dir = Path(tempfile.mkdtemp(prefix="hazard_083_"))
    try:
        net = m8.R8UnifiedNet(seed=67).float().eval()
        net.load_state_dict(torch.load(DIR_082 / "model_r8_full_s8192_seed67.pt", weights_only=True, map_location="cpu"), strict=True)
        w_bin = tmp_dir / "w.bin"
        pe_bin = tmp_dir / "pe.bin"
        cls_bin = tmp_dir / "train_main_cls.u8"
        net.flatten_params().tofile(w_bin)
        net.base.pe.detach().cpu().numpy().astype(np.float32).tofile(pe_bin)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        subprocess.run([
            str(BIN_R8), "--dump-cls", "r8_full", str(w_bin), str(pe_bin),
            str(ROOT_068 / "ranked" / "train_main"), str(cls_bin),
        ], env=env, check=True)

        cls = np.fromfile(cls_bin, dtype=np.uint8)
        _, offsets_t = m8.read(ROOT_068 / "ranked", "train_main")
        offsets = offsets_t.numpy()
        assert len(cls) == int(offsets[-1])

        cnt_c = np.zeros(512, dtype=np.int64)
        hit_c = np.zeros(512, dtype=np.int64)
        cnt_f = np.zeros(512, dtype=np.int64)
        hit_f = np.zeros(512, dtype=np.int64)

        for d in range(len(offsets) - 1):
            s0, s1 = int(offsets[d]), int(offsets[d + 1])
            for c0 in range(s0, s1, 512):
                c1 = min(s1, c0 + 512)
                fl = 0
                cl = 0
                for t in range(c0, c1):
                    fl = min(fl + 1, 512)
                    cl = min(cl + 1, 512)
                    v = int(cls[t])
                    cnt_c[cl - 1] += 1
                    if v == 2:
                        hit_c[cl - 1] += 1
                        fl = 0
                        cl = 0
                    else:
                        cnt_f[fl - 1] += 1
                        if v == 1:
                            hit_f[fl - 1] += 1
                            fl = 0

        base_c = float(hit_c.sum() / cnt_c.sum())
        base_f = float(hit_f.sum() / cnt_f.sum())
        prior = 20.0
        h_coarse = ((hit_c + prior * base_c) / (cnt_c + prior)).astype(np.float32)
        h_fine_nc = ((hit_f + prior * base_f) / (cnt_f + prior)).astype(np.float32)

        out_bin = WORKDIR / "rand_hazard_train_main.bin"
        np.concatenate([h_coarse, h_fine_nc]).tofile(out_bin)

        meta = {
            "source_split": "train_main",
            "n_tokens": int(len(cls)),
            "n_docs": int(len(offsets) - 1),
            "empirical_fine_rate": float((cls >= 1).mean()),
            "empirical_coarse_rate": float((cls == 2).mean()),
            "empirical_fine_only_rate": float((cls == 1).mean()),
            "base_coarse_hazard": base_c,
            "base_fine_nc_hazard": base_f,
            "laplace_prior": prior,
            "h_coarse_first10": [float(x) for x in h_coarse[:10]],
            "h_fine_nc_first10": [float(x) for x in h_fine_nc[:10]],
        }
        (WORKDIR / "rand_hazard_meta.json").write_text(json.dumps(meta, indent=2))
        print(
            f"[HAZARD] Built {out_bin} from train_main ({len(cls):,} tok): "
            f"fine={meta['empirical_fine_rate']*100:.2f}%, coarse={meta['empirical_coarse_rate']*100:.2f}%, "
            f"fine_only={meta['empirical_fine_only_rate']*100:.2f}%",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
