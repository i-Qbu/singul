#!/usr/bin/env python3
"""Build causal random-boundary empirical template table from train_main ONLY (never touching dev or sealed_test).
Each template is a 512-position sequence of close codes (0=none, 1=sent, 2=para) extracted from a
deterministically sampled train_main 512-chunk.
At runtime, for each chunk/segment (keyed only by segment/chunk ID, zero dependence on text content),
a deterministic SplitMix64 RNG selects a template and replays its close codes causally left-to-right.
"""
import struct
import sys
from pathlib import Path
import numpy as np

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
DIR_075 = Path(__file__).resolve().parent.parent / "075"
WORKDIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_075))
import model_r5  # noqa: E402

MAX_LEN = 512
N_TEMPLATES = 4096
RAND_SEED = 76067


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def build_tok_fast(vb: list[bytes]):
    tok_fast = [None] * len(vb)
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
    return tok_fast


def build_templates_from_train_main(vb: list[bytes]) -> np.ndarray:
    """Sample N_TEMPLATES full 512-token chunks from train_main (length == 512) and record their close codes (uint8)."""
    p = ROOT_068 / "ranked" / "train_main"
    u16 = np.fromfile(str(p) + ".u16", dtype="<u2")
    idx = np.fromfile(str(p) + ".idx", dtype="<u4").astype(np.int64)
    u16_list = u16.tolist()
    tok_fast = build_tok_fast(vb)

    # Collect all full 512-token chunks in train_main
    full_chunks = []
    for d in range(len(idx) - 1):
        s0, s1 = int(idx[d]), int(idx[d + 1])
        doc_len = s1 - s0
        for c0 in range(0, doc_len - 511, 512):
            full_chunks.append((s0, s0 + c0))

    rng = np.random.default_rng(RAND_SEED)
    chosen = rng.choice(len(full_chunks), size=N_TEMPLATES, replace=False)
    templates = np.zeros((N_TEMPLATES, MAX_LEN), dtype=np.uint8)

    for ti, ci in enumerate(chosen):
        s0, base_g = full_chunks[int(ci)]
        utf8_buf = bytearray()
        for t in range(MAX_LEN):
            g = base_g + t
            xin = 0 if g == s0 else u16_list[g - 1]
            if not utf8_buf:
                fc = tok_fast[xin]
                close = fc if fc is not None else (model_r5._scan_utf8_close(utf8_buf, vb[xin]) if xin > 0 else 0)
            else:
                close = model_r5._scan_utf8_close(utf8_buf, vb[xin]) if xin > 0 else 0
            templates[ti, t] = close

    return templates


def eval_template_stats(split_name: str, templates: np.ndarray, seed: int = RAND_SEED) -> dict:
    p = ROOT_068 / "ranked" / split_name
    idx = np.fromfile(str(p) + ".idx", dtype="<u4").astype(np.int64)
    n_tpl = templates.shape[0]

    total_pos = 0
    ge2_para = 0
    ge2_sent = 0
    sum_para = 0
    sum_sent = 0
    sum_word = 0

    for d in range(len(idx) - 1):
        s0, s1 = int(idx[d]), int(idx[d + 1])
        doc_len = s1 - s0
        n_chunks = (doc_len + 511) // 512
        for ck_i in range(n_chunks):
            T = min(512, doc_len - ck_i * 512)
            seg_key = d * 1024 + ck_i
            tpl_id = splitmix64(seed ^ ((seg_key * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) % n_tpl
            ev = templates[tpl_id]
            cur_p = 0
            cur_s = 0
            for t in range(T):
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

                c = int(ev[t])
                if c == 2:
                    cur_p += 1
                    cur_s += 1
                elif c == 1:
                    cur_s += 1

    return {
        "split": split_name,
        "articles": int(len(idx) - 1),
        "total_pos": int(total_pos),
        "ge2_para_rate": float(ge2_para / total_pos),
        "ge2_sent_rate": float(ge2_sent / total_pos),
        "avg_para_rows": float(sum_para / total_pos),
        "avg_sent_rows": float(sum_sent / total_pos),
        "avg_word_rows": float(sum_word / total_pos),
        "loop1_row_reduction": float(1.0 - (sum_para + sum_sent) / (2.0 * sum_word)),
    }


def main():
    vb = model_r5.load_vocab_bytes()
    templates = build_templates_from_train_main(vb)
    for sp in ("dev", "train_main"):
        st = eval_template_stats(sp, templates)
        print(
            f"[RAND-TPL {sp:10s}] ge2_para={st['ge2_para_rate']*100:.2f}% ge2_sent={st['ge2_sent_rate']*100:.2f}% "
            f"avg(P,S,W)=({st['avg_para_rows']:.2f}, {st['avg_sent_rows']:.2f}, {st['avg_word_rows']:.2f}) "
            f"red={st['loop1_row_reduction']*100:.2f}%"
        )

    # Save binary template table: uint32 N_TEMPLATES, uint32 MAX_LEN, uint32 RAND_SEED, uint8 data[N_TEMPLATES * MAX_LEN]
    out_bin = WORKDIR / "rand_templates_train_main.bin"
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<III", N_TEMPLATES, MAX_LEN, RAND_SEED))
        templates.tofile(f)
    print(f"[SAVED] {out_bin} ({out_bin.stat().st_size:,} bytes)")
    # Clean up earlier hazard test file if present
    (WORKDIR / "rand_dist_train_main.bin").unlink(missing_ok=True)
    (WORKDIR / "rand_hazard_train_main.bin").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
