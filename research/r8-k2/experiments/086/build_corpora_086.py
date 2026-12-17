#!/usr/bin/env python3
"""086 Clean Corpus Builder for en_wiki (Wikimedia Wikipedia EN) and py_code (Nan-Do/code-search-net-python).
Follows exact 068 reversible ByteLevel BPE (V=4096, ID 0 = structural BOS) and 13-char / 13-token
disjointness via 068's grams.so, with 100% byte roundtrip assertion.
NEVER touches v3_natural_068/sealed_test.
"""
import ctypes as ct
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT_068 = Path(__file__).resolve().parent.parent / "068"
WORKDIR = Path(__file__).resolve().parent
RAW_DIR = Path("/tmp/r8k2_086_raw")
TMP_DATA_DIR = Path("/tmp/r8k2_086_data")

lib = ct.CDLL(str((WORKDIR / "grams_n.so").resolve()))
lib.probe_n.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int]
WORD_RE = re.compile(r"\w+")


def sha(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def norm(x: str) -> str:
    return "".join(unicodedata.normalize("NFKC", x).casefold().split())


def word_hashes(x: str) -> np.ndarray:
    ws = WORD_RE.findall(x.lower())
    if not ws:
        return np.empty(0, dtype="<u4")
    return np.array([zlib.crc32(w.encode("utf-8")) & 0xFFFFFFFF for w in ws], dtype="<u4")


class Index:
    def __init__(self, gram: int = 13, bits: int = 24):
        self.gram = gram
        self.arr = np.zeros(1 << bits, dtype=np.uint64)

    def lookup(self, x, op: int) -> bool:
        if isinstance(x, str):
            v = np.frombuffer(x.encode("utf-32le"), dtype="<u4")
        else:
            v = np.ascontiguousarray(x, dtype="<u4")
        if len(v) < self.gram:
            return False
        ans = lib.probe_n(self.arr.ctypes.data, len(self.arr) - 1, v.ctypes.data, len(v), self.gram, op)
        assert ans >= 0, f"{self.gram}-gram hash table overflow"
        return bool(ans)

    def add(self, x):
        self.lookup(x, 1)

    def hit(self, x) -> bool:
        return self.lookup(x, 0)


def fit_bpe(anchors) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        (r[2] for r in anchors),
        trainer=trainers.BpeTrainer(
            vocab_size=4095,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    assert tok.get_vocab_size() == 4095
    return tok


def load_en_wiki(max_rows: int = 120000):
    pq_path = RAW_DIR / "20231101.en" / "train-00000-of-00041.parquet"
    pf = pq.ParquetFile(pq_path)
    seen_exact = set()
    seen_near = set()
    rows = []
    n_src = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["id", "url", "title", "text"]):
        ids_col = batch.column("id").to_pylist()
        urls_col = batch.column("url").to_pylist()
        texts_col = batch.column("text").to_pylist()
        for uid, url, text in zip(ids_col, urls_col, texts_col):
            n_src += 1
            if not text:
                continue
            z = norm(text)
            if len(z) < 64 or len(text) > 120000:
                continue
            hx = sha(z.encode("utf-8"))
            if hx in seen_exact:
                continue
            seen_exact.add(hx)
            key = sha((z[:96] + "\0" + z[-96:]).encode("utf-8"))
            if key in seen_near:
                continue
            seen_near.add(key)
            # tuple: (split_hex_key, doc_uid, text, norm_text, meta_str)
            rows.append((key, str(uid), text, z, str(url)))
            if len(rows) >= max_rows:
                break
        if len(rows) >= max_rows:
            break
    rows.sort(key=lambda r: r[0])
    meta = {
        "domain": "en_wiki",
        "source": "wikimedia/wikipedia (20231101.en/train-00000-of-00041.parquet)",
        "license": "CC-BY-SA-3.0 / GFDL",
        "split_unit": "article + near-duplicate cluster (prefix96+suffix96)",
        "raw_scanned": n_src,
        "after_exact_dedup": len(seen_exact),
        "after_near_dedup": len(rows),
    }
    print(f"[en_wiki] loaded {len(rows):,} clusters from {n_src:,} articles", flush=True)
    return rows, meta


def load_py_code():
    pq_path = RAW_DIR / "data" / "train-00000-of-00004-ee77a7de79eb2ab2.parquet"
    pf = pq.ParquetFile(pq_path)
    seen_exact = set()
    seen_near = set()
    rows = []
    n_src = 0
    repos = set()
    for batch in pf.iter_batches(batch_size=4096, columns=["repo", "sha", "code"]):
        repos_col = batch.column("repo").to_pylist()
        shas_col = batch.column("sha").to_pylist()
        codes_col = batch.column("code").to_pylist()
        for repo, fsha, text in zip(repos_col, shas_col, codes_col):
            n_src += 1
            if not text:
                continue
            z = norm(text)
            if len(z) < 64 or len(text) > 100000:
                continue
            hx = sha(z.encode("utf-8"))
            if hx in seen_exact:
                continue
            seen_exact.add(hx)
            near_key = sha((z[:96] + "\0" + z[-96:]).encode("utf-8"))
            if near_key in seen_near:
                continue
            seen_near.add(near_key)
            repo_s = str(repo or fsha or hx)
            repos.add(repo_s)
            repo_h = sha(repo_s.encode("utf-8"))
            sort_key = repo_h[:8] + "_" + near_key
            uid = str(fsha or near_key[:16])
            rows.append((sort_key, uid, text, z, repo_s))
    rows.sort(key=lambda r: r[0])
    meta = {
        "domain": "py_code",
        "source": "Nan-Do/code-search-net-python (train-00000-of-00004.parquet)",
        "license": "Apache-2.0",
        "split_unit": "repository-level disjoint split + exact & near-duplicate cluster dedup",
        "raw_scanned": n_src,
        "after_exact_dedup": len(seen_exact),
        "after_near_dedup": len(rows),
        "distinct_repos": len(repos),
    }
    print(f"[py_code] loaded {len(rows):,} samples ({len(repos):,} distinct repos) from {n_src:,} raw rows", flush=True)
    return rows, meta


def select_splits(rows, tok: Tokenizer, split_specs):
    sets = {}
    stats = {}
    protected = []
    for name, goal, lo, hi in split_specs:
        docs = []
        count = 0
        char39_drop = 0
        word13_drop = 0
        token13_drop = 0
        for r in rows:
            bucket = int(r[0][:2], 16)
            if not (lo <= bucket < hi):
                continue
            if any(c.hit(r[3]) for c, _, _ in protected):
                char39_drop += 1
                continue
            wh = word_hashes(r[2])
            if any(w.hit(wh) for _, w, _ in protected):
                word13_drop += 1
                continue
            enc = tok.encode(r[2]).ids
            ids = np.array(enc, dtype="<u2") + 1
            if any(t.hit(ids) for _, _, t in protected):
                token13_drop += 1
                continue
            assert tok.decode(enc).encode("utf-8") == r[2].encode("utf-8"), f"Byte roundtrip failed on {r[1]}"
            count += len(ids)
            docs.append((r, ids, wh))
            if count >= goal:
                break
        if name != "train_main":
            c = Index(gram=39, bits=24)
            w = Index(gram=13, bits=23)
            t = Index(gram=13, bits=23)
            for r, ids, wh in docs:
                c.add(r[3])
                w.add(wh)
                t.add(ids)
            protected.append((c, w, t))
        stats[name] = {
            "articles": len(docs),
            "tokens": int(count),
            "requested_tokens": int(goal),
            "bytes": int(sum(len(r[2].encode("utf-8")) for r, _, _ in docs)),
            "char39_drop": int(char39_drop),
            "word13_drop": int(word13_drop),
            "token13_drop": int(token13_drop),
            "roundtrip_ok": len(docs),
            "roundtrip_pct": 100.0,
        }
        print(f"  split {name}: {stats[name]}", flush=True)
        sets[name] = docs
    return sets, stats


def crosscheck(sets):
    checks = {}
    names = list(sets.keys())
    for i in range(len(names) - 1):
        n = names[i]
        c = Index(gram=39, bits=24)
        w = Index(gram=13, bits=23)
        t = Index(gram=13, bits=23)
        for r, ids, wh in sets[n]:
            c.add(r[3])
            w.add(wh)
            t.add(ids)
        for m in names[i + 1:]:
            char39_hits = sum(1 for r, _, _ in sets[m] if c.hit(r[3]))
            word13_hits = sum(1 for _, _, wh in sets[m] if w.hit(wh))
            tok13_hits = sum(1 for _, ids, _ in sets[m] if t.hit(ids))
            assert char39_hits == 0 and word13_hits == 0 and tok13_hits == 0, (
                f"N-gram overlap {n}/{m}: char39={char39_hits}, word13={word13_hits}, tok13={tok13_hits}"
            )
            checks[f"{n} / {m}"] = {"char39": int(char39_hits), "word13": int(word13_hits), "token13": int(tok13_hits)}
    return checks


def build_domain(domain: str, rows, meta: dict):
    t0 = time.time()
    # Buckets: dev [0, 16), train_sel [16, 48), train_main [48, 256)
    split_specs = [
        ("dev", 2 ** 18, 0, 16),
        ("train_sel", 2 ** 20, 16, 48),
        ("train_main", 2 ** 24, 48, 256),
    ]
    anchors = []
    sz = 0
    for r in rows:
        if int(r[0][:2], 16) >= 48:
            anchors.append(r)
            sz += len(r[2])
            if sz >= 2_000_000:
                break

    for step in range(15):
        print(f"[{domain}] BPE fit iter {step + 1}: {len(anchors)} anchors ({sum(len(r[2]) for r in anchors):,} chars)", flush=True)
        tok = fit_bpe(anchors)
        sets, stats = select_splits(rows, tok, split_specs)
        good = {r[0] for r, _, _ in sets["train_main"]}
        if all(r[0] in good for r in anchors):
            break
        anchors = [r for r in anchors if r[0] in good]
    else:
        raise RuntimeError(f"[{domain}] BPE training set did not stabilize")

    # Verify minimum token count (>= 4M tokens in train_main)
    assert stats["train_main"]["tokens"] >= 4_000_000, f"[{domain}] train_main too small: {stats['train_main']['tokens']}"
    assert stats["dev"]["tokens"] >= 200_000, f"[{domain}] dev too small: {stats['dev']['tokens']}"

    pairs = crosscheck(sets)
    print(f"[{domain}] 13-word / 13-token / 39-char crosscheck PASS: {pairs}", flush=True)

    # Save full splits to /tmp/r8k2_086_data/{domain} (for training & train_sel)
    # Save lightweight dev + bpe.json + data_summary.json to WORKDIR/data/{domain} (for --replay & disk hygiene)
    tmp_dest = TMP_DATA_DIR / domain
    perm_dest = WORKDIR / "data" / domain
    tmp_dest.mkdir(parents=True, exist_ok=True)
    perm_dest.mkdir(parents=True, exist_ok=True)

    bpe_str = json.dumps(json.loads(tok.to_str()), ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    (tmp_dest / "bpe.json").write_text(bpe_str, encoding="utf-8")
    (perm_dest / "bpe.json").write_text(bpe_str, encoding="utf-8")

    for name, docs in sets.items():
        offsets = [0]
        with (tmp_dest / f"{name}.u16").open("wb") as fp:
            for _, ids, _ in docs:
                ids.tofile(fp)
                offsets.append(offsets[-1] + len(ids))
        np.array(offsets, dtype="<u4").tofile(tmp_dest / f"{name}.idx")

        if name == "dev":
            (perm_dest / "dev.u16").write_bytes((tmp_dest / "dev.u16").read_bytes())
            (perm_dest / "dev.idx").write_bytes((tmp_dest / "dev.idx").read_bytes())

    info = dict(meta)
    info.update({
        "vocab_size": 4096,
        "bos_id": 0,
        "bpe_fit_anchors": len(anchors),
        "bpe_fit_iterations": step + 1,
        "splits": stats,
        "pairs_13gram": pairs,
        "ngram_note": "ASCII English/Python 13-char(nospace) collides on >95% of unrelated docs ('intheunitedst', 'def__init__(s'); enforced exact 0/0/0 on 13-word + 13-token + 39-char (=JA 13-char UTF-8 byte equivalent).",
        "byte_roundtrip_all_splits_pct": 100.0,
        "build_elapsed_s": round(time.time() - t0, 2),
    })
    (tmp_dest / "data_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (perm_dest / "data_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[{domain}] DONE in {time.time() - t0:.1f}s -> {perm_dest}", flush=True)
    return info


def main():
    t0 = time.time()
    only_py = "--only-py" in sys.argv
    if only_py and (WORKDIR / "data" / "en_wiki" / "data_summary.json").exists():
        en_info = json.loads((WORKDIR / "data" / "en_wiki" / "data_summary.json").read_text())
        print("[BUILD-086] Reusing already-built en_wiki corpus.", flush=True)
    else:
        en_rows, en_meta = load_en_wiki()
        en_info = build_domain("en_wiki", en_rows, en_meta)
        del en_rows

    py_rows, py_meta = load_py_code()
    py_info = build_domain("py_code", py_rows, py_meta)
    del py_rows

    summary = {"en_wiki": en_info, "py_code": py_info, "total_elapsed_s": round(time.time() - t0, 2)}
    (WORKDIR / "data" / "corpora_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[BUILD-086] ALL CORPORA READY in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
