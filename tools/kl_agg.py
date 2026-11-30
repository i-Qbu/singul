"""軽い品質検査の集計: ik 基準と候補の、各位置の次の語の分布の差。

入力は 2 つの KQLOG001 ファイル（基準・候補）。形式:
  先頭 8 バイト b'KQLOG001'、続いて <I n_vocab>
  記録ごとに <4I>（case, pos, seg, next_token）＋ f32[n_vocab]（その位置の logits）
  seg: 0=prefill（入力の区間） 1=think（思考） 2=answer（答え） 3=tool（入力の中の道具の結果）
       4=user（入力の中の人の文） 5=code（答えの中のコード）。採取する道具が付ける。
  同じ (case, pos) どうしを比べる。片方にしか無い位置は数えて報告し、比べない。

出すもの（すべて基準 P に対する候補 Q）:
  KL(P||Q) = Σ p (log p − log q)（f64 の log_softmax、全語彙）
  1 位の一致（argmax、同点は小さい ID）
  次の語の負の対数尤度の差（候補 − 基準）、基準の 1 位の確率の差
区分は seg・case の種類・基準の p1 の帯（>0.9、0.5〜0.9、<0.5）。
95% 区間は case を単位にした復元抽出（10,000 回、種 0）。同じ会話の位置は独立でないため。

追加の集計: Σmin(p,q)、基準の 1 位の候補での順位（上位 2・3・5 が覆う割合、不一致の位置だけでも）、
Σmin ≥ 0.999 が続く区間の長さ（入力の位置を外し、件の境目と欠けで切る）と 500 以上の区間に入る出力位置の割合、
基準の p1 が 0.9 未満・以上の分け。候補に草稿の logits を渡せば、草稿の上位 1・2・3 の集計にも使える。
位置ごとの値は 出力-kl.npy（case, pos, seg, kl, top1, smin, rank, p1）。

使い方: python kl_agg.py 基準.kq 候補.kq 出力.json [--cases cases.json]
  cases.json は {case 番号: {"name":..., "kind":...}}（kind は pi・think・ja・code など）。
"""
import sys, json, struct, argparse
import numpy as np

MAGIC = b'KQLOG001'


def read_kq(path):
    f = open(path, 'rb')
    assert f.read(8) == MAGIC, path
    (V,) = struct.unpack('<I', f.read(4))
    while True:
        h = f.read(16)
        if not h:
            return
        c, p, s, t = struct.unpack('<4I', h)
        L = np.frombuffer(f.read(V * 4), dtype=np.float32)
        assert L.size == V, path
        yield (c, p), s, t, L


def logsm(L):
    x = L.astype(np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def index_kq(path):
    """(case, pos) -> ファイルの中の記録の位置。logits は読まずに飛ばす。"""
    f = open(path, 'rb')
    assert f.read(8) == MAGIC, path
    (V,) = struct.unpack('<I', f.read(4))
    idx = {}
    off = 12
    while True:
        f.seek(off)
        h = f.read(16)
        if len(h) < 16:
            return idx, V
        c, p, s, t = struct.unpack('<4I', h)
        idx[(c, p)] = off
        off += 16 + V * 4


def read_at(f, off, V):
    f.seek(off)
    c, p, s, t = struct.unpack('<4I', f.read(16))
    L = np.frombuffer(f.read(V * 4), dtype=np.float32)
    assert L.size == V
    return (c, p), s, t, L


def compare(base, cand):
    """基準の索引を作り、候補を順に読んで (case, pos) で合わせる。片方にしか無い位置の数も返す。
    （11/30 10:4x 直し: 以前の zip の版は、候補が先に尽きると基準の 1 件を読み捨てていた。判断役の指摘）"""
    bidx, V = index_kq(base)
    bf = open(base, 'rb')
    rows, seen, only_c = [], set(), 0
    for c in read_kq(cand):
        k = c[0]
        if k not in bidx:
            only_c += 1
            continue
        seen.add(k)
        rows.append(one(read_at(bf, bidx[k], V), c))
    return rows, len(bidx) - len(seen), only_c


def one(b, c):
    (case, pos), seg, tok, Lb = b
    _, seg_c, tok_c, Lc = c
    assert tok == tok_c, ('次の語が違う', case, pos)
    lp, lq = logsm(Lb), logsm(Lc)
    p = np.exp(lp)
    kl = float(np.dot(p, lp - lq))
    tb, tc = int(Lb.argmax()), int(Lc.argmax())
    q = np.exp(lq)
    # 基準の 1 位が候補の何位か。同点は語の ID の小さい順に前へ置く（argmax と同じ決め方。11/30 12:1x、判断役の確かめに合わせて直した）
    v = Lc[tb]
    rank = int((Lc > v).sum()) + int((Lc[:tb] == v).sum()) + 1
    return dict(case=case, pos=pos, seg=seg, kl=max(kl, 0.0), top1=tb == tc,
                p1=float(p[tb]), dp1=float(q[tb] - p[tb]),
                dnll=float(lp[tok] - lq[tok]),
                smin=float(np.minimum(p, q).sum()), rank=rank)


def runs(rows, thr=0.999, long_len=500):
    """入力の位置（seg 0 の入力、3 の道具の結果、4 の人の文）を外し、件の境目と欠けた位置で区間を切って、
    Σmin ≥ thr が続く長さを数える。入力の位置は外すだけで区間を切る（外した位置は欠けと同じに扱う）。"""
    rs = sorted((r for r in rows if r['seg'] not in INPUT_SEGS), key=lambda r: (r['case'], r['pos']))
    lens, cur, prev = [], 0, None
    for r in rs:
        k = (r['case'], r['pos'])
        if prev is not None and (k[0] != prev[0] or k[1] != prev[1] + 1):
            if cur: lens.append(cur)
            cur = 0
        if r['smin'] >= thr:
            cur += 1
        else:
            if cur: lens.append(cur)
            cur = 0
        prev = k
    if cur: lens.append(cur)
    n = len(rs); L = np.array(lens) if lens else np.zeros(0, int)
    edges = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 10**9]
    hist = {f'{edges[i]}-{edges[i+1]-1}': int(((L >= edges[i]) & (L < edges[i+1])).sum()) for i in range(len(edges) - 1)}
    return dict(threshold=thr, output_positions=n, runs=len(lens),
                median=float(np.median(L)) if L.size else None, max=int(L.max()) if L.size else 0,
                frac_in_runs_ge_long=float(L[L >= long_len].sum() / n) if n else None, long_len=long_len,
                frac_ge_thr=float(L.sum() / n) if n else None, hist=hist)


def stats(rs, rng_seed=0, n_boot=10000):
    if not rs:
        return None
    kl = np.array([r['kl'] for r in rs])
    t1 = np.array([r['top1'] for r in rs], dtype=float)
    dn = np.array([r['dnll'] for r in rs])
    out = dict(n=len(rs), kl_mean=float(kl.mean()), kl_median=float(np.median(kl)),
               kl_p99=float(np.quantile(kl, 0.99)), kl_p999=float(np.quantile(kl, 0.999)),
               kl_max=float(kl.max()), top1_match=float(t1.mean()), top1_miss=int((t1 == 0).sum()),
               dnll_mean=float(dn.mean()))
    sm = np.array([r['smin'] for r in rs]); rk = np.array([r['rank'] for r in rs])
    out.update(smin_mean=float(sm.mean()), smin_median=float(np.median(sm)),
               smin_p01=float(np.quantile(sm, 0.01)), smin_ge_0999=float((sm >= 0.999).mean()))
    miss = rk > 1
    out['miss_cover'] = {f'top{k}': (float((rk[miss] <= k).mean()) if miss.any() else None) for k in (2, 3, 5)}
    out['cover'] = {f'top{k}': float((rk <= k).mean()) for k in (1, 2, 3, 5)}
    cases = sorted({r['case'] for r in rs})
    if len(cases) >= 2:
        by = {c: [] for c in cases}
        for i, r in enumerate(rs):
            by[r['case']].append(i)
        idx = [np.array(by[c]) for c in cases]
        rng = np.random.default_rng(rng_seed)
        km, tm = [], []
        for _ in range(n_boot):
            pick = np.concatenate([idx[j] for j in rng.integers(0, len(cases), len(cases))])
            km.append(kl[pick].mean())
            tm.append(t1[pick].mean())
        out['kl_mean_ci95'] = [float(np.quantile(km, 0.025)), float(np.quantile(km, 0.975))]
        out['top1_match_ci95'] = [float(np.quantile(tm, 0.025)), float(np.quantile(tm, 0.975))]
    return out


INPUT_SEGS = (0, 3, 4)
SEG = {0: 'prefill', 1: 'think', 2: 'answer', 3: 'tool', 4: 'user', 5: 'code'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('cand'); ap.add_argument('out')
    ap.add_argument('--cases'); ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    rows, only_b, only_c = compare(a.base, a.cand)
    kinds = {}
    if a.cases:
        kinds = {int(k): v.get('kind', '?') for k, v in json.load(open(a.cases)).items()}
    for r in rows:
        r['kind'] = kinds.get(r['case'], '?')
        r['band'] = '>0.9' if r['p1'] > 0.9 else ('0.5-0.9' if r['p1'] >= 0.5 else '<0.5')
        r['band2'] = 'p1>=0.9' if r['p1'] >= 0.9 else 'p1<0.9'
    res = dict(base=a.base, cand=a.cand, only_in_base=only_b, only_in_cand=only_c,
               all=stats(rows, n_boot=a.boot))
    res['runs'] = runs(rows)
    res['runs_by_kind'] = {k: runs([r for r in rows if r['kind'] == k]) for k in sorted({r['kind'] for r in rows}, key=str)}
    for key, name in (('seg', 'by_seg'), ('kind', 'by_kind'), ('band', 'by_band'), ('band2', 'by_p1_0.9')):
        vals = sorted({r[key] for r in rows}, key=str)
        res[name] = {(SEG.get(v, v) if key == 'seg' else v): stats([r for r in rows if r[key] == v], n_boot=a.boot) for v in vals}
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
    np.save(a.out.replace('.json', '') + '-kl.npy',
            np.array([(r['case'], r['pos'], r['seg'], r['kl'], r['top1'], r['smin'], r['rank'], r['p1']) for r in rows], dtype=np.float64))
    print(json.dumps(res['all'], ensure_ascii=False))


if __name__ == '__main__':
    main()
