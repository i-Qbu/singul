# Singul

**Status: active independent research in progress (updated 2026-12-24). Nothing here is a finished product.**

Singul hosts **two distinct independent research tracks**, each accompanied by an **unrefereed preprint on arXiv and Zenodo (not peer-reviewed)**:

- **Track 1 — Frozen 552B Sparse MoE Batch-1 Serving (Paper 1):** Running unmodified 552B-parameter MoE weights for a single conversation on older hardware (two Tesla P40 GPUs, dual-socket Xeon CPUs with 448 GiB DDR4, and 1 GbE TCP external-table serving).  
  - Preprint (arXiv / Zenodo, not peer-reviewed): [arXiv:2612.38926](https://arxiv.org/abs/2612.38926) | [https://doi.org/10.5281/zenodo.25216582](https://doi.org/10.5281/zenodo.25216582)  
  - Research notes, patches & tools: [docs/research/](docs/research/), [patches/](patches/), [tools/](tools/)
- **Track 2 — RefractLoop (formerly R8-K2) Memory-Preserving Hierarchical Recursion (Paper 2, 4.51M / 15.84M):** Decoupling write boundaries from read depth to eliminate KV-history corruption in adaptive-depth recursive language models (`4.51M` params `ctx = 512`, and formal 3-seed scaling at `15.84M` params `ctx = 1024`, Tesla P40). Clean v2 3-domain 3-seed replications and causal diagnostics (`Exps. 090A/B/C`, `091`, `092`), formal `15.84M` 3-seed evaluation (`Exp. 093`: `+1.5484%` vs. estimated `3x`-forward train-FLOPs-matched `T_std_eq`; independent P40 `p05` speed table: Prefill 1,024 `4.001x`, free-gen 128 `1.291x` / `0.993x` vs. Fixed-2; note `Full` trails `RandEMA` by `-0.4039%` pooled, so consistent learned-boundary superiority is not claimed, and `8,192`-step comparison is a reference-only point estimate), plus a screen-transcribed single-seed `96.70M` exploratory appendix (`Exp. 094`, `seed 67`, 4,096 updates, `+5.1519%`, train-FLOPs match & speed unmeasured) are archived alongside the v1 preprint artifacts.  
  - Preprint (arXiv / Zenodo, not peer-reviewed): [arXiv:2612.38938](https://arxiv.org/abs/2612.38938) | [https://doi.org/10.5281/zenodo.25288871](https://doi.org/10.5281/zenodo.25288871) *(Dataset-label correction: "Japanese News" / "JA News" in Paper 2 refers to Japanese Wikipedia `wikimedia/wikipedia` `20231101.ja` shard 0; no experimental numbers are altered—see [research/r8-k2/LIMITATIONS.md](research/r8-k2/LIMITATIONS.md).)*  
  - Code, aggregated logs & verification tests: [research/r8-k2/](research/r8-k2/) ([README](research/r8-k2/README.md), [REPRODUCING](research/r8-k2/REPRODUCING.md), [LIMITATIONS](research/r8-k2/LIMITATIONS.md))

Citation metadata for both preprints is in [CITATION.cff](CITATION.cff). Japanese summary: [README.ja.md](README.ja.md)

## Track 1: Frozen 552B MoE Inference — Latest measured milestones (2026-12-08 to 2026-12-23)

The table below includes official-weight runs, synthetic-weight tests, and approximation experiments; refer to each row's linked note for exact conditions and parity status. Weights are **not** distributed here. For Track 2 (RefractLoop, formerly R8-K2, `4.51M` / `15.84M` + `96.70M` exploratory appendix) results, see [research/r8-k2/README.md](research/r8-k2/README.md).

| Date | Area | Key measured result | Report |
|---|---|---|---|
| **2026-12-24** | **552B exact `W=8` wave 19 (49.47 / 38.88 tok/s, `0 bit-diff`)** | Same-day quiet ABBA (`gen=128`, `K=2`, `8/8` clean, both `L-hot=4000`): `ja1` **49.47 tok/s** (`161.58 ms/rnd`, `-5.47 ms`, `p95=172.39 ms`, **+92.80%** vs. prod `25.66`); `code1` **38.88 tok/s** (`205.65 ms/rnd`, `-4.08 ms`, `p95=237.64 ms`, **+87.82%** vs. prod `20.70`). Symmetric `23+1 / 23+1` parallel `gpu_exact` + `cudaEventQuery` (`gl 18.94 -> 13.01 / 20.70 -> 13.40 ms`, `attn o -3.75 / -3.90 ms`); rejected: `W19_MISS_S0`, `mv1`, `c1`; not yet deployed | [findings-2026-12-24b.md](docs/research/findings-2026-12-24b.md) |
| **2026-12-24** | **552B exact `W=8` wave 18 (47.51 / 37.26 tok/s, `0 bit-diff`)** | Same-day quiet ABBA (`gen=128`, `K=2`, `8/8` clean): `ja1` **47.51 tok/s** (`168.26 ms/rnd`, `-2.83 ms` vs clean `A1`, `p95=179.97 ms`, **+85.15%** vs. prod `25.66`); `code1` **37.26 tok/s** (`214.59 ms/rnd`, `-5.81 ms`, `p95=244.78 ms`, **+79.99%** vs. prod `20.70`). GPU-only `s3` persistent 2-thread shelf offload cut `gu - c_gu` by ~90% (`6.43 -> 0.73 ms` / `7.01 -> 0.54 ms`); 7 rejected candidates reverted; not yet deployed | [findings-2026-12-24.md](docs/research/findings-2026-12-24.md) |
| **2026-12-23** | **552B exact `W=8` waves 16-17 (46.54 / 36.27 tok/s, `0 bit-diff`)** | Same-day ABBA (`gen=128`, `K=2`): `ja1` **46.54 tok/s** (`171.77 ms/rnd`, `B1=46.73`, **+81.38%** vs. prod `25.66`, `p95=183.61 to 187.80 ms`); `code1` **36.27 tok/s** (`220.46 ms/rnd`, `B2=36.31`, **+75.21%** vs. prod `20.70`, `p95=250.05 to 250.80 ms`). Async Engram TCP (`-92%`, `diff 7.68 -> 2.59 ms`), fused 1-pass `lm_head` post, 8-tok parallel router CPU (`-24%`), refit `g_sh_dyn_offload=1` (`ja1 w_dn -76.1%`); cold-input policy preserved; not yet deployed | [findings-2026-12-23e.md](docs/research/findings-2026-12-23e.md) |
| **2026-12-23** | **552B exact `W=8` waves 13-15 (44.57 / 35.10 tok/s, `0 bit-diff`)** | Same-day ABBA (`gen=128`, `K=2`, `--L-hot`): `ja1` **44.57 tok/s** (`179.39 ms/rnd` vs clean `A2`, **+73.68%** vs. prod `25.66`, `B1=44.60 / B2=44.53`, `p95=191.83 to 192.01 ms`); `code1` **35.10 tok/s** (`227.83 ms/rnd` vs `A2`, **+69.55%** vs. prod `20.70`, `B1=35.14 / B2=35.06`, `p95=257.27 to 257.35 ms`). Direct parallel `shelf_down_wait`, `core` `K64`, `node0`-only overflow (`+170 to +185` experts), parallel `lm_head` post (`diff 14.1 -> 7.6 ms`); `shelf_lhot_overlap` measured `28.3% to 30.8%`; not yet deployed | [findings-2026-12-23d.md](docs/research/findings-2026-12-23d.md) |
| **2026-12-23** | **552B exact `W=8` waves 11-12 (40 tok/s milestone, `0 bit-diff`)** | Same-day ABBA (`gen=128`, `K=2`, `--L-hot`): `ja1` **40.26 tok/s** (`198.58 ms/rnd`, **+56.90%** vs. prod `25.66`, `B1=40.41 / B2=40.11`, `p95=212.98 ms`); `code1` quiet wave 11 **31.74 tok/s** (**+53.35%** vs. prod `20.70`) & clean wave 12 `B2` **31.86 tok/s** (full wave 12 mean `31.53` had `bg_seen_post` on `B1`/`A2`). Wave 11 `compact_x` + 4-key QK blocking, wave 12 `L-hot` `5/10 GiB` (`2,705` experts) + `xp[u]` hoist; rejected: `mlp4`/`mlp8`/`mlp4_2x2`/`mlp2_x<16,4>`; not yet deployed | [findings-2026-12-23c.md](docs/research/findings-2026-12-23c.md) |
| **2026-12-23** | **552B exact `W=8` waves 7-quiet to 10b (isolated prototype, `0 bit-diff`)** | Same-day quiet ABBA (`gen=128`, `K=2`, `--L-hot`, wave 10a -> 10b): `ja1` mean **37.92 tok/s** (`210.89 ms/rnd`, **+47.79%** vs. prod `25.66`; quiet `B1` **38.52 tok/s**, **+50.13%**; `B2` hit `vm_pgfault=150K` spike); `code1` mean **30.89 tok/s** (`258.88 ms/rnd`, **+49.22%** vs. prod `20.70`, `B2` **30.97 tok/s**). Wave 9 CPU BW **105.0 / 101.5 GB/s**; rejected: `routed_split_rows`, `--L-pf`, `GX_SPLIT=1`, `step_logits` reuse; not yet deployed | [findings-2026-12-23b.md](docs/research/findings-2026-12-23b.md) |
| **2026-12-21** | **552B exact `W=8` waves 3-6 (isolated prototype, `0 bit-diff`)** | Same-day quiet ABBA (`gen=128`, `K=2`): `ja1` **34.77 tok/s** (`28.77 ms/tok`, B2 **35.24 tok/s**, **+35.49%** vs. 2026-12-19 prod `25.66 tok/s`); `code1` median **282.21 ms/rnd** (`rt=2` sweep **27.83 tok/s**). Byte-identical `66,708,480 B` logits on all 4 conditions (`ja1`/`code1` x `W=1`/`W=8`); negative: `--sh-dyn-offload` `+2.52 ms/rnd`, wave 6 `code1` B2 `rnd=12` spike, not yet deployed | [findings-2026-12-21.md](docs/research/findings-2026-12-21.md) |
| **2026-12-14** | **P40 `sm_61` 4-layer causal core (dummy weights)** | 90-token prefill p95 **2.401 ms** (37.5k tokens/s); 1,025-token **5.265 ms** (194.7k tokens/s); 4,096-token decode mean **0.959 ms/token** (p95 **0.960 ms/token**); `memcheck`/`synccheck` **0 errors** (external wall clock and trained quality unmeasured) | [findings-2026-12-14.md](docs/research/findings-2026-12-14.md) |
| **2026-12-14** | **552B one-sided state restore (0 CCU)** | Plan A (`W=body, C=T`): Japanese KL **0.3355** (`99/128`), Code KL **1.0206** (`104/128`). Plan B (`W=T, C=body`): Japanese KL **0.3119** (`108/128`), **Code KL 0.0486 (`p95 0.0587`, `125/128` = 97.7% top-1)** | [findings-2026-12-14.md](docs/research/findings-2026-12-14.md) |
| **2026-12-14** | **Negative results (closed at 0-0.07 CCU)** | (1) Attention-free 16-tap conv full W+C replacement (C2): 4/4 FAIL. (2) MoE W8 batched verification: node1 IMC **13.275 GB** (`123.37 ms`, ~100% node1 BW) -> **16 tok/s** p05. (3) Single-layer frozen expert interaction `J` (IDEA-16): shifted `< 0.72%` of `|I|` (oracle 6-expert `< 2.8%`, `top1` change `0%`) | [findings-2026-12-14.md](docs/research/findings-2026-12-14.md) |
| **2026-12-13** | **552B full-layer state roundtrip & KV subspace** | 40-layer sliding window + 3 compressed layers + layer-20 raw restore: **27/27 savepoints, 0 bit-diff** (2,048-token full logits `1.06 GB` exact match). Zero-training 24,064-dim KV SVD (`r=512`, 0 13-gram overlap): Japanese KL **0.2750** (`113/128`) | [findings-2026-12-13.md](docs/research/findings-2026-12-13.md) |
| **2026-12-11** | **TCP external-table serving & early falsifications** | 1 GbE TCP serving with 0 bit-diff; closed 4-bit dense calibration, Jacobi parallel decode, and multi-layer skip | [findings-2026-12-11b.md](docs/research/findings-2026-12-11b.md) |

Full chronological log: [docs/research/README.md](docs/research/README.md)

## Hardware and evaluation principles

- **Hardware**: Dual-socket xeon 8259CL (48 cores, 448 GiB DDR4; node1 measured 107.6 GB/s, dual-socket ideal 145.5 GB/s), two tesla P40 GPUs (24 GB GDDR5 each, 251 GB/s, ECC on, PCIe gen3 x16, `sm_61`), and 1 GbE TCP external-table node. Details: [docs/hardware.md](docs/hardware.md).
- **Model**: 552B MoE (40 layers, 384 routed experts, 6 active + 1 shared per token), dense FP8/Q8_0, routed MXFP4, temperature 0.
- **Verification discipline**: Every engine change is gated on `0 bit-diff` against the frozen baseline binary, 13-gram deduplication (`0` collisions) on public evaluation corpora, quiet solo runs (`load1 < 4`), and explicit negative-control checks.

## Earlier baseline archive (2026-11-30)

- Initial baseline breakdown and early patches: [docs/results.md](docs/results.md), [docs/findings-2026-11-30.md](docs/findings-2026-11-30.md), [docs/ideas.md](docs/ideas.md), [patches/](patches/), [tools/](tools/).

## AI agent workflow

Much of the implementation and measurement is carried out by AI coding agents under human architectural direction and verification ([docs/ai-agents.md](docs/ai-agents.md)).

## Decode benchmark

[`tools/decodebench/`](tools/decodebench/) is a standalone CLI for single-stream decode on an OpenAI-compatible server (llama.cpp's server, and others). It reports 1-second-window tok/s percentiles — p05 is the slow tail — and optional `nvidia-smi` telemetry. It does not import the rest of this repository. See [tools/decodebench/README.md](tools/decodebench/README.md).

## License

Code in this repository (tools and patches) is MIT. Attribution to ik_llama.cpp (MIT) is in [NOTICE.md](NOTICE.md). Model weights are not included.
