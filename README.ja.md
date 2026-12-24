# Singul（日本語の概要）

**状態: 開発中の独立研究（2026-12-24 更新）。完成した製品ではありません。**

Singul には **2 本の独立した研究トラック** があり、それぞれ **arXiv および Zenodo 上の未査読プレプリント（not peer-reviewed）** に対応しています。

- **トラック 1 — 凍結 552B MoE 単一会話推論（論文 1）:** 未改変の 552B パラメータ MoE 重みを、旧世代機材（NVIDIA Tesla P40 ×2、Dual Xeon CPU＋448 GiB DDR4、1 GbE TCP 外部テーブルサーバ）で 1 本の会話（バッチ 1・完全初見）として高速・品質無劣化で動かす研究。  
  - プレプリント（arXiv / Zenodo・未査読）: [arXiv:2612.38926](https://arxiv.org/abs/2612.38926) | [https://doi.org/10.5281/zenodo.25216582](https://doi.org/10.5281/zenodo.25216582)  
  - 研究ノート・パッチ・道具: [docs/research/](docs/research/) / [patches/](patches/) / [tools/](tools/)
- **トラック 2 — RefractLoop（旧 R8-K2）記憶保存型の階層再帰モデル（論文 2・4.51M / 15.84M）:** 書き込み境界と読み出し深さを分離し、適応深さ再帰モデルにおける KV 履歴汚染（`J - F`）を固定列上の損失整合でゼロ化する研究（`4.51M`・`ctx = 512` および正式 3-seed スケール検証 `15.84M`・`ctx = 1024`、Tesla P40）。v1 公開記録・v2 クリーン 3 領域 3-seed 追試と因果診断（`Exps. 090A/B/C`・`091`・`092`）に加え、正式 3-seed `15.84M`（`Exp. 093`: 順伝播費×3 推計学習費合わせ `+1.5484%`、独立 P40 速度表 Prefill 1,024 語 `4.001x`・自由生成 128 語 `1.291x`［対固定 2 周 `0.993x`］；なお `Full` は `RandEMA` に統合 `-0.4039%` で逆転するため学習境界の一貫優位は主張せず、同更新 8,192 比較は参考欄・点推定のみ）および画面転記の単一シード `96.70M` 探索付録（`Exp. 094`, A100, `seed 67`, 4,096 更新 `+5.1519%`, 学習費合わせ・単一会話速度未測）を反映済み。  
  - プレプリント（arXiv / Zenodo・未査読）: [arXiv:2612.38938](https://arxiv.org/abs/2612.38938) | [https://doi.org/10.5281/zenodo.25288871](https://doi.org/10.5281/zenodo.25288871) *（出典表記の訂正: 論文 2 本文中の「Japanese News」「JA News」は日本語 Wikipedia `wikimedia/wikipedia` `20231101.ja` shard 0 の誤記であり、実験数値の変更はありません。詳細は [research/r8-k2/LIMITATIONS.md](research/r8-k2/LIMITATIONS.md) を参照。）*  
  - コード・集計ログ・検証テスト: [research/r8-k2/](research/r8-k2/)（[README](research/r8-k2/README.md) / [REPRODUCING](research/r8-k2/REPRODUCING.md) / [LIMITATIONS](research/r8-k2/LIMITATIONS.md)）

両論文の引用情報は [CITATION.cff](CITATION.cff) に記載しています。英語版の全体サマリ: [README.md](README.md) / トラック 1 研究ノート一覧: [docs/research/README.md](docs/research/README.md)

## トラック 1（552B MoE 推論）最新の実測マイルストーン（2026-12-08 〜 2026-12-23）

表には実重み・仮重み・近似試験を含みます。条件と一致判定は各行の記録を参照してください（モデル重み自体は本リポジトリに含みません）。トラック 2（RefractLoop、旧 R8-K2・`4.51M` / `15.84M` ＋ `96.70M` 探索付録）の結果は [research/r8-k2/README.md](research/r8-k2/README.md) を参照してください。

| 日付 | 分野 | 主な実測結果 | 詳細ノート |
|---|---|---|---|
| **2026-12-24** | **552B 厳密 `W=8` 第 20 波（`51.59 / 40.34 tok/s`, 本番 2.01 倍・`0 bit-diff`）** | 同日 ABBA（`gen=128`, `K=2`, `L-hot=4000`）: `ja1` **51.59 tok/s**（`154.96 ms/rnd`, `-6.67 ms`, `p95=165.81 ms`, 本番 `25.66` 比 **+101.04% = 2.01 倍**）、`code1`（4/4 clean）**40.34 tok/s**（`198.22 ms/rnd`, `-5.58 ms`, `p95=224.98 ms`, 本番 `20.70` 比 **+94.86%**, 200 ms 切り）。`zc3` 2 MB HugePage `PinF32Buf` 直 H2D DMA（`gl 12.89→7.92 / 13.49→7.86 ms`, `attn -4.80 / -4.45 ms`）。棄却: `GX_NT_COPY=1`・`std::vector` 登録。未本番配備 | [findings-2026-12-24c.md](docs/research/findings-2026-12-24c.md) |
| **2026-12-24** | **552B 厳密 `W=8` 第 19 波（`49.47 / 38.88 tok/s`・`0 bit-diff`）** | 同日静穏 ABBA（`gen=128`, `K=2`, `8/8` clean, 双方 `L-hot=4000`）: `ja1` **49.47 tok/s**（`161.58 ms/rnd`, `-5.47 ms`, `p95=172.39 ms`, 本番 `25.66` 比 **+92.80%**）、`code1` **38.88 tok/s**（`205.65 ms/rnd`, `-4.08 ms`, `p95=237.64 ms`, 本番 `20.70` 比 **+87.82%**）。対称 `23+1 / 23+1` 並列 `gpu_exact`＋`cudaEventQuery`（`gl 18.94→13.01 / 20.70→13.40 ms`, `attn o -3.75 / -3.90 ms`）。棄却: `W19_MISS_S0`・`mv1`・`c1`。未本番配備 | [findings-2026-12-24b.md](docs/research/findings-2026-12-24b.md) |
| **2026-12-24** | **552B 厳密 `W=8` 第 18 波（`47.51 / 37.26 tok/s`・`0 bit-diff`）** | 同日静穏 ABBA（`gen=128`, `K=2`, `8/8` clean）: `ja1` **47.51 tok/s**（`168.26 ms/rnd`, 対静穏 `A1 -2.83 ms`, `p95=179.97 ms`, 本番 `25.66` 比 **+85.15%**）、`code1` **37.26 tok/s**（`214.59 ms/rnd`, `-5.81 ms`, `p95=244.78 ms`, 本番 `20.70` 比 **+79.99%**）。GPU のみ差分 `s3` 常駐 2 スレッド化で `gu - c_gu` を約 90% 削減（`6.43→0.73 ms` / `7.01→0.54 ms`）、棄却 7 件を個別検証後に復元。未本番配備 | [findings-2026-12-24.md](docs/research/findings-2026-12-24.md) |
| **2026-12-23** | **552B 厳密 `W=8` 第 16〜17 波（`46.54 / 36.27 tok/s`・`0 bit-diff`）** | 同日 ABBA（`gen=128`, `K=2`）: `ja1` **46.54 tok/s**（`171.77 ms/rnd`, `B1=46.73`, 本番 `25.66` 比 **+81.38%**, `p95=183.61〜187.80 ms`）、`code1` **36.27 tok/s**（`220.46 ms/rnd`, `B2=36.31`, 本番 `20.70` 比 **+75.21%**, `p95=250.05〜250.80 ms`）。非同期 Engram TCP（`-92%`, `diff 7.68→2.59 ms`）・1 パス融合 `lm_head` 後処理・`router` CPU 8 語並列化（`-24%`）・再校正 `g_sh_dyn_offload=1`（`ja1 w_dn -76.1%`）。cold input 規約維持。未本番配備 | [findings-2026-12-23e.md](docs/research/findings-2026-12-23e.md) |
| **2026-12-23** | **552B 厳密 `W=8` 第 13〜15 波（`44.57 / 35.10 tok/s`・`0 bit-diff`）** | 同日 ABBA（`gen=128`, `K=2`, `--L-hot`）: `ja1` **44.57 tok/s**（対静穏 `A2` `179.39 ms/rnd`, 本番 `25.66` 比 **+73.68%**, `B1=44.60 / B2=44.53`, `p95=191.83〜192.01 ms`）、`code1` **35.10 tok/s**（対 `A2` `227.83 ms/rnd`, 本番 `20.70` 比 **+69.55%**, `B1=35.14 / B2=35.06`, `p95=257.27〜257.35 ms`）。並列直接 `shelf_down_wait`・`core K64`・`node0`-only 溢れ配置（`+170〜+185` experts）・`lm_head` 後処理並列化（`diff 14.1→7.6 ms`）。`shelf_lhot_overlap` 実測 `28.3%〜30.8%`。未本番配備 | [findings-2026-12-23d.md](docs/research/findings-2026-12-23d.md) |
| **2026-12-23** | **552B 厳密 `W=8` 第 11〜12 波（`40 tok/s` 突破・`0 bit-diff`）** | 同日 ABBA（`gen=128`, `K=2`, `--L-hot`）: `ja1` **40.26 tok/s**（`198.58 ms/rnd`, 本番 `25.66` 比 **+56.90%**, `B1=40.41 / B2=40.11`, `p95=212.98 ms`）。`code1` 静穏第 11 波 **31.74 tok/s**（本番 `20.70` 比 **+53.35%**）・静穏第 12 波 `B2` **31.86 tok/s**（第 12 波全平均 `31.53` は `B1`/`A2` で `bg_seen_post` 干渉）。採用: `compact_x`・4-key QK blocking・`L-hot 5/10 GiB`（`2,705` experts）・`xp[u]` hoist。棄却: `mlp4`/`mlp8`/`mlp4_2x2`/`mlp2_x<16,4>`。未本番配備 | [findings-2026-12-23c.md](docs/research/findings-2026-12-23c.md) |
| **2026-12-23** | **552B 厳密 `W=8` 第 7 波静穏〜第 10 波 B（隔離試作・`0 bit-diff`）** | 同日静穏 ABBA（`gen=128`, `K=2`, `--L-hot`, 第 10 波 A→B）: `ja1` 平均 **37.92 tok/s**（`210.89 ms/rnd`, 本番 `25.66` 比 **+47.79%**；静穏 `B1` **38.52 tok/s**, **+50.13%**；`B2` は `vm_pgfault=150K` スパイク）、`code1` 平均 **30.89 tok/s**（`258.88 ms/rnd`, 本番 `20.70` 比 **+49.22%**, `B2` **30.97 tok/s**）。第 9 波 CPU 帯域 **105.0 / 101.5 GB/s**。棄却: 動的 `routed_split_rows`・`--L-pf`・`GX_SPLIT=1`・`step_logits` 再利用。未本番配備 | [findings-2026-12-23b.md](docs/research/findings-2026-12-23b.md) |
| **2026-12-21** | **552B 厳密 `W=8` 第 3〜6 波（隔離試作・`0 bit-diff`）** | 同日静穏 ABBA（`gen=128`, `K=2`）: `ja1` **34.77 tok/s**（`28.77 ms/tok`, B2 **35.24 tok/s**, 2026-12-19 本番 `25.66 tok/s` 比 **+35.49%**）、`code1` 中央値 **282.21 ms/rnd**（`rt=2` スイープ **27.83 tok/s**）。全 4 条件で `66,708,480 B` logits 完全一致。負の結果: `--sh-dyn-offload` `+2.52 ms/rnd` 回帰、第 6 波 `code1` B2 `rnd=12` 単発外乱、未本番配備 | [findings-2026-12-21.md](docs/research/findings-2026-12-21.md) |
| **2026-12-14** | **P40 `sm_61` 4 層因果コア（仮重み）** | 90 語入力コア p95 **2.401 ms**（37.5k tokens/s）、1,025 語 **5.265 ms**（194.7k tokens/s）、4,096 語生成平均 **0.959 ms/語**（p95 **0.960 ms/語**）、`memcheck`/`synccheck` **0 errors**（外時計・学習後品質は未測） | [findings-2026-12-14.md](docs/research/findings-2026-12-14.md) |
| **2026-12-14** | **552B 片側状態復元（0 CCU）** | Plan A（窓 W を本体復元）: 日本語 KL **0.3355**（`99/128`）、コード KL **1.0206**（`104/128`）。Plan B（圧縮 C を本体復元）: 日本語 KL **0.3119**（`108/128`）、**コード KL 0.0486（`p95 0.0587`、`125/128`＝97.7% 一致）** | [findings-2026-12-14.md](docs/research/findings-2026-12-14.md) |
| **2026-12-14** | **負の一次成果（0〜0.07 CCU で決着）** | ① 注意なし 16 段畳み込みによる W+C 全面置換（C2）: 4/4 不合格。② MoE W8 束検証: node1 IMC **13.275 GB**（`123.37 ms`・帯域ほぼ 100% 飽和）→ 遅い側 5% **16 tok/s**。③ 単一層凍結 Expert の 2 次相互作用 `J`（IDEA-16）: 移動量は `\|I\|` の **0.20〜0.72%**（オラクル 6 組でも `< 2.8%`、`top1` 変化 0%） | [findings-2026-12-14.md](docs/research/findings-2026-12-14.md) |
| **2026-12-13** | **552B 全層状態往復＆KV 部分空間** | 40 層窓＋3 圧縮層＋層 20 生状態の保存・復元: **27/27 地点すべて 0 bit-diff**（2,048 語全 logits `1.06 GB` 完全一致）。無学習 24,064 次元 KV SVD（`r=512`・13-gram 重複 0）: 日本語 KL **0.2750**（`113/128`） | [findings-2026-12-13.md](docs/research/findings-2026-12-13.md) |
| **2026-12-11** | **TCP 外部テーブル配信＆初期反証群** | 1 GbE TCP 配信で 0 bit-diff を確認。密部分 4-bit 校正・Jacobi 並列・複数層スキップ等を実測反証でクローズ | [findings-2026-12-11b.md](docs/research/findings-2026-12-11b.md) |

## 機材・検証の原則
- **機材**: Dual Xeon 8259CL（48 コア・448 GiB DDR4、node1 実測 107.6 GB/s・両ソケット理想 145.5 GB/s）、Tesla P40 ×2（各 24 GB GDDR5・251 GB/s・`sm_61`）、1 GbE TCP 外部テーブルノード（詳細: [docs/hardware.md](docs/hardware.md)）。
- **モデル**: 552B MoE（40 層・384 routed Expert・毎語 6＋共有 1）、密 FP8/Q8_0・routed MXFP4、温度 0。
- **検証規律**: 基準バイナリとの `0 bit-diff` 検査、公開コーパス間の 13-gram 重複 0 検証、静穏単独計測（`load1 < 4`）、負例検出を徹底。

## 初期ベースラインの記録（2026-11-30）
- 初期内訳・パッチ・道具: [docs/results.md](docs/results.md) / [docs/findings-2026-11-30.md](docs/findings-2026-11-30.md) / [docs/ideas.md](docs/ideas.md) / [patches/](patches/) / [tools/](tools/)。

## AI エージェントの利用
実装と計測の多くは AI コーディングエージェントが行い、人間の著者が方針決定・設計判断・検証を行っています（[docs/ai-agents.md](docs/ai-agents.md)）。

## デコード計測ツール

[`tools/decodebench/`](tools/decodebench/) は、OpenAI 互換サーバに対する 1 本生成のデコード速度を測る独立した CLI です。1 秒窓の tok/s パーセンタイル（遅い側は p05）と、任意で `nvidia-smi` の電力・温度・クロック・VRAM を出します。このリポジトリの他のコードは import しません。説明: [tools/decodebench/README.md](tools/decodebench/README.md)。

## ライセンス
本リポジトリのコード（道具・パッチ）は MIT。ik_llama.cpp（MIT）への帰属は [NOTICE.md](NOTICE.md)。モデルの重みは含みません。
