# RefractLoop (formerly R8-K2): Memory-Preserving Hierarchical Recursion for Language Modeling

> **Architecture naming note:** Starting with the v2 follow-up replications (`Exp. 090A/B/C`, `091`, `092`, `093`, and exploratory appendix `094`), the architecture introduced as `R8-K2` in the v1 Zenodo preprint (`10.5281/zenodo.25288871`) is named **`RefractLoop`** (formerly `R8-K2`). All v1 identifiers, file paths, and experiment logs (`068`–`087`) are preserved verbatim for provenance.

> **Correction to the dataset description and Table 3 (Paper 2, DOI: `10.5281/zenodo.25288871`).** "Japanese News" and "JA News" in Paper 2 (`paper2_r8k2_public.tex`, lines 215 and 300) refer to Japanese Wikipedia (`wikimedia/wikipedia`, `20231101.ja`, shard 0, top 45,000 candidate articles; splits: 11,396 `train_main`, 918 `train_sel`, 320 `dev`, 954 `sealed_test`). The reported results use this Wikipedia split. This notice corrects the dataset labels only; no experimental numbers are altered.

**Status:** Active independent research artifact (code, aggregated experiment logs, and standalone verification tests). Both associated papers are **unrefereed preprints on Zenodo (not peer-reviewed)**. This directory is distinct from the frozen 552B MoE inference optimization track in [docs/research/](../../docs/research/).

## Papers & DOI Links

- **Paper 2 (this study — R8-K2, preprint on Zenodo, not peer-reviewed):**  
  *Decoupling Write Boundaries from Read Depth: Memory-Preserving Hierarchical Recursion for Language Modeling* — `chitatap_lab` (2026).  
  DOI: [https://doi.org/10.5281/zenodo.25288871](https://doi.org/10.5281/zenodo.25288871)
- **Paper 1 (companion track — 552B MoE Batch-1 Serving, preprint on Zenodo, not peer-reviewed):**  
  *Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Routed-Expert Orthogonality, and Geometry-Aware Approximations* — `chitatap_lab` (2026).  
  DOI: [https://doi.org/10.5281/zenodo.25216582](https://doi.org/10.5281/zenodo.25216582)

## Research Goal & Core Hypothesis

**Core Hypothesis:** Natural language exhibits multi-scale hierarchical structure (discourse, sentence, and token scales). If a compact recursive Transformer learns chunk boundaries directly from data—without language-specific hand-crafted rules—and allocates shared recurrent compute selectively across coarse and fine scales, it can match or surpass a parameter- and FLOPs-matched flat Transformer while accelerating single-conversation inference.

**The Bottleneck Uncovered & Resolved:** In practice, adaptive-depth recursive Transformers routinely lose accuracy in closed-loop execution even when a halting selector appears beneficial on an independent per-position table (`I < F` yet `M > F`). Using the `F / I / M / J` closed-loop decomposition (Exp. 073), we diagnosed that **KV-history corruption (`J - F`) accounts for 77.3%–80.1% of the closed-loop degradation (`M - I`)** on a shared-KV recursive baseline (`R3`): varying the exit depth of past tokens alters the KV cache read by future tokens.

**R8-K2** resolves this interference by **decoupling Write Boundaries from Read Depth**:
1. KV state is written once from a fixed lower layer (`|J - F| = |M - I| = |w_t| = 0.000` by construction and verified empirically).
2. Read-side depth is allocated dynamically across a 2-loop (`K = 2`) hierarchy—coarse learned chunk-level reasoning in Loop 1 (`90.86%–92.55%` row reduction) followed by wide-FFN token-level refinement in Loop 2—without mutating the shared KV history.

**Open Next Directions (Untested):** While RefractLoop validates write-read decoupling at `4.51M` (`ctx = 512`, Exp. 084/085/087/091) and extends formal 3-seed validation to `15.84M` (`ctx = 1024`, Exp. 093; plus a single-seed `96.70M` screen-transcribed exploratory appendix in Exp. 094), key boundaries remain open: (1) absolute bpb trails a 16-layer flat Transformer on Python code (Exps. 086 / 092), (2) `Full` trails `RandEMA` in pooled 3-seed bpb at `15.84M` (`ctx = 1024`, Exp. 093), so consistent superiority of learned boundaries and component-level attribution remain unestablished, and (3) formal multi-seed, estimated-FLOPs-matched, and single-conversation speed validation at `96.70M+` parameters has not yet been run.

## Architecture Overview

- **Model (`R8-K2-Full`):** `4,511,046` parameters (`4.51M`), `D = 256`, `H = 4`, context length `ctx = 512`, BPE vocabulary `V = 4,096`.
- **Write-Only Lower Layer:** 1 fixed lower layer writes the causal KV cache once per token, strictly isolating memory state from halting decisions.
- **H-Net-Style Learned 2-Channel Boundaries & Causal EMA:** A lightweight learned boundary module segments tokens into coarse chunks and maintains causal EMA summaries without lookahead.
- **Parent-Child Attention Weight Propagation:** Coarse Loop-1 attention weights propagate to token-level Loop-2 queries, recovering the write-once accuracy tax observed in flat write-decoupled baselines (`R5-FlatSep`).
- **Shared 2-Layer Asymmetric FFN (`512 / 2048`) & `K = 2`:** Loop 1 executes a narrow `512`-channel FFN over coarse chunks (reducing Loop-1 rows by `90.86%–92.55%`), while Loop 2 executes a wide `2,048`-channel FFN only on tokens that do not halt early.
- **`p_1`-Free Cooperative Halting (`coop_direct`):** A budget-aware cooperative gate trained without evaluating Loop-1 output logits (`p_1`), reducing selector overhead from `13.087%` to `0.305%` FLOPs (Exp. 076, `A_p1` vs. `H0_nop1_hier`).

## Experimental Setup

- **Hardware & Toolchain:** NVIDIA Tesla P40 GPU (24 GB GDDR5, ECC on, `sm_61`), CUDA 12.9, C++20/CUDA training and Cooperative Launch inference engines.
- **Models Compared:**
  - `R8-K2-Full`: `4,511,046` parameters (`D = 256, H = 4, ctx = 512, V = 4,096`, `K = 2`, asymmetric FFN `512 / 2048`).
  - `T_std_eq` (parameter-matched standard Transformer): `4,506,912` parameters, 16 layers, `D = 144, H = 3, FFN = 560, ctx = 512, V = 4,096`.
- **Datasets:**
  - Primary Japanese corpus: Japanese Wikipedia (`wikimedia/wikipedia`, `20231101.ja`, shard 0, top 45,000 candidate articles; 11,396 `train_main`, 918 `train_sel`, 320 `dev`, 954 `sealed_test`).
  - Cross-domain corpora (Exp. 086): English Wikipedia (`wikimedia/wikipedia`, `20231101.en`, CC-BY-SA-3.0/GFDL) and Python Code (`Nan-Do/code-search-net-python`, Apache-2.0).

## Paper-to-Code Mapping Table

| Exp. | Study Role in Paper 2 | Code Directory | Aggregated Result |
|---|---|---|---|
| `068` | Japanese Wikipedia BPE (`V=4096`), 13-gram decontamination, split construction | [experiments/068/](experiments/068/) | — (corpus & split builder) |
| `072` | Shared-KV recursive baseline (`R3`, 3.41M) training & Gate 1/2 setup | [experiments/072/](experiments/072/) | — (baseline for 073) |
| `073` | `F/I/M/J` KV-history corruption diagnosis (`77.3%–80.1%` of `M-I`) & feature falsification | [experiments/073/](experiments/073/) | [summary_073.json](results/summary_073.json) |
| `074` | Mixed-depth KV training (`R4-stage1`): fixes `J-F` but degrades base accuracy | [experiments/074/](experiments/074/) | [summary_074.json](results/summary_074.json) |
| `075` | Write-decoupled hierarchy (`R5-FlatSep`, `R5-HierCount`, `R5-HierParent`) | [experiments/075/](experiments/075/) | [summary_075.json](results/summary_075.json) |
| `076` | Causal random-boundary control (`R5-HierRand`) & `p_1`-free halting (`H_0`) | [experiments/076/](experiments/076/) | [summary_076.json](results/summary_076.json) |
| `077` | Honest negative result: counterfactual 1-position boundary gradients (`R6a` / `R6a-fix`) | [experiments/077/](experiments/077/) | [summary_077.json](results/summary_077.json) |
| `078` | `2x2` factorial study: budget-aware cooperative training vs. word-to-parent requery (`R6b`) | [experiments/078/](experiments/078/) | [summary_078.json](results/summary_078.json) |
| `079` | H-Net-style learned boundaries (`R7-HNet`) replacing rule-based punctuation boundaries | [experiments/079/](experiments/079/) | [summary_079.json](results/summary_079.json) |
| `080` | Asymmetric FFN width ablation vs. 2-stage halting (`Plan B/C`) | [experiments/080/](experiments/080/) | [summary_080.json](results/summary_080.json) |
| `082` | Unified `R8-Full` (`R7-HNet` + write-decoupled parent propagation + asymmetric FFN) | [experiments/082/](experiments/082/) | [summary_082.json](results/summary_082.json) |
| `083` | Frozen 2-exit vs. 4-exit audit (`K=2` pruning), `RandEMA` hazard table, `T_std_eq` control | [experiments/083/](experiments/083/) | [summary_083.json](results/summary_083.json) |
| `084` | Primary 3-seed (67/68/69) Japanese `dev` evaluation (`R8-K2-Full` vs. `T_std_eq` / `RandEMA`) | [experiments/084/](experiments/084/) | [summary_084.json](results/summary_084.json) |
| `085` | C++20/CUDA Cooperative Launch single-conversation speed & numerical parity on Tesla P40 | [experiments/085/](experiments/085/) | [summary_085.json](results/summary_085.json) |
| `086` | Cross-domain replication & applicability boundaries (`en_wiki`, `py_code`, seed 67) | [experiments/086/](experiments/086/) | [summary_086.json](results/summary_086.json) |
| `087` | One-shot Japanese `sealed_test` (954 articles, seed 67, dev-frozen `lambda`, zero recalibration) | [experiments/087/](experiments/087/) | [summary_087.json](results/summary_087.json) |
| `090A` | v2 init-audit: root-cause diagnosis of Exp. 084 `seed 67` divergence (PyTorch global CPU RNG race) | — (v2 follow-up summary) | [summary_090a_init_audit.json](results/summary_090a_init_audit.json) |
| `090B` | v2 causal intervention on parent-bias $\lambda b_j$ across JA/EN/PY (`Q5` vs `Q1` rescue) | — (v2 follow-up summary) | [summary_090b_parent_bias.json](results/summary_090b_parent_bias.json) |
| `090C` | v2 free-generation halting diagnosis (`5.78%` vs. `42.93%` teacher-forced; 0/40,000 parity mismatch) | — (v2 follow-up summary) | [summary_090c_freegen_diag.json](results/summary_090c_freegen_diag.json) |
| `091` | v2 clean serial-init 3-domain 3-seed replication (`ja_wiki`, `en_wiki`, unshuffled `py_code`) | — (v2 follow-up summary) | [summary_091_3domain_3seed.json](results/summary_091_3domain_3seed.json) |
| `092` | v2 shuffled `py_code` 3-seed clean re-measurement & Python failure-mode decomposition | — (v2 follow-up summary) | [summary_092_py_shuffled_diag.json](results/summary_092_py_shuffled_diag.json) |
| `093` | Formal 3-seed `15.84M` (`ctx = 1024`) Japanese `dev` evaluation & independent Tesla P40 speed table (`seed 67`) | — (v2 scaling summary) | [summary_093_15m_3seed.json](results/summary_093_15m_3seed.json) |
| `094` | Exploratory appendix (screen-transcribed): `96.70M` (`ctx = 1024`, A100, `seed 67`, 4,096 updates, step-matched only) | — (exploratory appendix) | [summary_094_96m_exploratory.json](results/summary_094_96m_exploratory.json) |

## Key Measured Results

All numbers below are from the aggregated experiment logs in [results/](results/) (95% article-level cluster bootstrap CIs for bpb comparisons; paired conversation-level bootstrap 95% CIs for Exp. 085 speed ratios). Conditions and negative results are kept explicit.

### 1. Japanese `dev` (Exp. 084, 3-seed 67/68/69, 320 articles)

- **`R8-K2-Full` Fixed-2** (`1.846915 bpb`, eff. `1.0142B`) vs. **`T_std_eq` 8,192 steps** (`1.922000 bpb`, `0.9975B`): **`+3.9066%`** `[+3.7010, +4.1201]` (step-matched; note that Exp. 084's 2-thread concurrent launch caused a PyTorch global CPU RNG race at initialization—diagnosed in Exp. 090A and cleanly replicated with serial initialization in Exp. 091; see [LIMITATIONS.md](LIMITATIONS.md)).
- **`R8-K2-Full` Fixed-2** (`1.849599 bpb`, seed 67) vs. **`T_std_eq_match` 9,734 steps** (`1.869543 bpb`, seed 67, train-FLOPs-matched `1.359 PFLOPs` estimated under shared assumptions in [model_r8k2_084.py](experiments/084/model_r8k2_084.py)): **`+1.0668%`** `[+0.8040, +1.3467]`.
- **`R8-K2-Full` Dynamic `0.8B` `coop_direct`** (`1.857429 bpb`, eff. `0.7999B`):
  - vs. own `Fmix` (`1.884568 bpb`): **`+1.4401%`** `[+1.3545, +1.5322]`
  - vs. cross-article band swap: **`+1.1383%`**
  - vs. `RandEMA (0.8B)`: **`+0.2758%`**
  - vs. `T_std_eq_match` 9,734 steps (seed 67): **`+0.5067%`**
- **Loop-1 row reduction:** `92.55%` (3-seed mean); memory-decoupling negative controls `|J - F| = |M - I| = |w_t| = 0.000`.

### 2. Japanese One-Shot `sealed_test` (Exp. 087, seed 67, 954 articles / 1,055,502 tokens)

Evaluated once with `dev`-frozen `lambda` and zero recalibration:
- **Fixed-2** (`1.930388 bpb`, eff. `1.0133B`) vs. `T_std_eq` 8,192 steps: **`+3.8457%`**; vs. `T_std_eq_match` 9,734 steps: **`+0.9617%`**.
- **Dynamic `0.8B` `coop_direct`** (`1.940250 bpb`, eff. `0.7970B`) vs. own `Fmix` at matched eff. FLOPs: **`+1.4608%`** `[+1.3645, +1.5885]`; vs. `RandEMA`: **`+0.4451%`**; vs. `T_std_eq_match` 9,734 steps: **`+0.4557%`**.
- **Loop-1 row reduction:** `91.95%`; negative controls `|J - F| = |M - I| = |w_t| = 0.000`.

### 3. Single-Conversation Inference Speed on Tesla P40 (Exp. 085, seed 67)

C++20/CUDA Cooperative Launch, ABBA/BAAB wall-clock comparison against `T_std_eq_match` (9,734 steps):
- **Prefill 512 tokens (`p05`):** **`2.8195x`** (`108,067.6 -> 304,698.2 tok/s`).
- **Free-generation Decode 128 tokens (`p05`):** **`1.6871x`** (`1,918.9 -> 3,237.5 tok/s`).
- **4,000-token stream (context/KV reset every 512 tokens, 10 conversations; ratio of the 10-conversation mean of per-conversation 1s-window / 10ms-step `p05` throughputs, with paired conversation-level bootstrap 95% CIs):**
  - Free-generation: **`1.7625x`** (`Dyn08B / Fixed2 = 1.0062x [0.9941, 1.0221]` — dynamic-halting-only speedup is **not** established under greedy free generation).
  - Teacher-forced: **`1.9742x`** (`Dyn08B / Fixed2 = 1.1457x [1.1354, 1.1551]`).
- **Numerical parity:** max absolute logit diff `<= 3.58e-5` vs. PyTorch FP32; integer-CDF arithmetic decoding `3/3` articles (`2,429 / 2,429` tokens, `8,389` bytes) `100%` exact.

### 4. Cross-Domain Replication & Failure Boundaries (Exp. 086, seed 67 single-seed `dev`)

- **English Wikipedia (`en_wiki`, CC-BY-SA-3.0/GFDL):** Dynamic `0.8B` vs. `Fmix` **`+1.7612%`**, Fixed-2 vs. `RandEMA` **`+1.2070%`**, Fixed-2 vs. `T_std_eq` 8,192 **`+4.0270%`**, Fixed-2 vs. `T_std_eq_match` 9,734 **`-0.3340%`** `[-0.9463, +0.2461]` (95% CI crosses 0).
- **Python Code (`py_code`, `Nan-Do/code-search-net-python`, Apache-2.0):** Dynamic `0.8B` vs. `Fmix` **`+2.1862%`** and Loop-1 row reduction `91.93%`, **but Fixed-2 loses in absolute bpb to 16-layer `T_std_eq` (`-3.1250%` at 8,192 steps; `-12.6459%` at 9,734 steps)** and Fixed-2 vs. `RandEMA` is `+0.0688%` (CI crosses 0).

### 5. v2 Follow-Up Replications & Causal Diagnostics (`RefractLoop`, Exps. 090A/B/C, 091, 092)

Following the v1 preprint (`068`–`087`), we ran five targeted v2 diagnostic and clean-replication studies (aggregated JSONs in [results/](results/)):

- **Exp. 090A — Initialization Audit ([summary_090a_init_audit.json](results/summary_090a_init_audit.json)):** Resolved the Exp. 083 vs. Exp. 084 `seed 67` `T_std_eq` discrepancy. Both training scripts use constant `lr = 3e-4` (no cosine decay); the true cause was a **PyTorch global CPU RNG race** triggered by launching two worker threads concurrently in `train_3seed_084.py` (`0/5` exact matches under 2-thread launch vs. **`5/5` bit-exact match** at step-0 `12.001041 bits` under serial initialization).
- **Exp. 091 — Clean Serial-Init 3-Domain 3-Seed Replication with Per-Domain FLOPs Matching ([summary_091_3domain_3seed.json](results/summary_091_3domain_3seed.json)):**
  - **`ja_wiki` (`match_steps = 9,894`, 3-seed):** `RefractLoop-Full` Fixed-2 (`1.8464 bpb`) vs. `T_std_eq` 8,192 **`+3.52%`**, vs. `T_std_eq_match` 9,894 **`+0.43%` `[+0.21, +0.64]`**; Dynamic `0.8B` vs. own `Fmix` **`+1.47%`**.
  - **`en_wiki` (`match_steps = 9,913`, 3-seed):** `RefractLoop-Full` Fixed-2 (`2.1291 bpb`) vs. `T_std_eq` 8,192 **`+4.37%`**, vs. `T_std_eq_match` 9,913 **`+0.27%` `[-0.29, +0.84]`**; Dynamic `0.8B` vs. own `Fmix` **`+1.87%`**, Fixed-2 vs. `RandEMA` **`+1.15%`**.
  - *(Note: unshuffled `py_code` in Exp. 091 exhibited a tail low-entropy corpus artifact near step `10,335`, resolved by document shuffling in Exp. 092.)*
- **Exp. 092 — Document-Shuffled `py_code` 3-Seed Clean Re-Measurement & Failure-Mode Decomposition ([summary_092_py_shuffled_diag.json](results/summary_092_py_shuffled_diag.json)):**
  - **3-seed `dev` (`match_steps = 10,335`):** `RefractLoop-Full` Fixed-2 (`1.2928 bpb`) vs. `T_std_eq` 8,192 (`1.1317 bpb`, **`-14.24%`**) and vs. `T_std_eq_match` 10,335 (`1.0907 bpb`, **`-18.53%`**). Within the hierarchy, `Full` Fixed-2 beats `RandEMA` by **`+2.34%`** (`3/3` seeds) and Dynamic `0.8B` beats `Fmix` by **`+2.61%`** (`3/3` seeds).
  - **Failure-mode decomposition (`Full F2` vs. `T_std_eq_match`, `seed 67`, $\Delta\text{bpb} = +0.2082$):** Re-appearing identifiers (`13.62%` of tokens) account for **`34.30%`** of the total gap (`+0.445 / +0.567 / +0.553 bpb` at near / mid / far distance); lines with `indent >= 2` account for **`82.18%`** of the gap; increasing bracket depth `0 -> 3+` more than doubles the gap (`+0.177 -> +0.366 bpb`).
- **Exp. 090B — Causal Intervention on Parent Bias $\lambda b_j$ ([summary_090b_parent_bias.json](results/summary_090b_parent_bias.json)):** Weakening parent bias monotonically degrades all three domains ($\lambda = 0$: JA **`-0.440%`**, EN **`-0.993%`**, PY **`-1.458%`**). Adaptive weakening on high-distance ($D_t$) tokens underperforms random weakening on all three domains, with `Q5` degradation **`6.0x–11.7x`** larger than `Q1`, establishing that parent attention weights actively rescue fine-scale attention.
- **Exp. 090C — Free-Generation Halting Diagnosis ([summary_090c_freegen_diag.json](results/summary_090c_freegen_diag.json)):** Replaying generated tokens yields **`0 / 40,000`** mismatches (`max diff 0.000e+00`) between C++ inference and reference execution. The Exp. 085 drop from `42.93%` (teacher-forced) to `5.78%` (free generation) is 100% attributable to `4.51M` greedy 8-gram repetition collapse (`97.34%`); non-repetitive steps in continuous single-article context (`256 + 128`, no reset) retain **`39.18%`** Loop-1 halting.

### 6. Scaling Verification (`RefractLoop`, Exp. 093 Formal 3-Seed & Exp. 094 Exploratory Appendix)

#### 6.1 Exp. 093 — Formal 3-Seed `15.84M` (`ctx = 1024`) Japanese `dev` ([summary_093_15m_3seed.json](results/summary_093_15m_3seed.json))

- **Models & Setup:** `RefractLoop-15.84M` (`15,837,510` params; `D = 512, H = 8, HD = 64, ctx = 1024, V = 4,096, K = 2`, FFN `1024 / 4096`) vs. parameter-matched 16-layer `T_std_eq-15.80M` (`15,796,800` params; `D = 288, H = 6, HD = 48, FFN = 1008, ctx = 1024, V = 4,096`), evaluated on Japanese Wikipedia `dev` (320 articles, `262,299` tokens, `881,370` bytes; `sealed_test` untouched; 3 seeds `67/68/69`).
- **Training Cost Estimation:** Training compute parity between `RefractLoop-Full` (`8,192` updates, `33.55M` exposed tokens) and `T_std_eq_match` (`9,381` updates) is an **estimate** based on `3x` forward FLOPs under shared model formulas (not an exact measured FLOPs or hardware wall-clock match).
- **Definition of Compute Unit `B` & Negative-Control Scope:** All Exp. 093 ratios are normalized to Exp. 093's `R3` fixed-2-loop reference unit `B` (`39,800,094.5 FLOPs/pos` on `dev`): `Full Fixed-2 = 1.0179B` (3-seed mean `1.017857B`), `T_std_eq = 0.9805B`, `Full Dynamic coop_direct = 0.799974B` (3-seed mean), and `Fmix = 0.800000B` (expected). Memory-decoupling negative controls pass `6/6` (`3 seeds x 2 models`, `|J - F| = |M - I| = |w_t| = 0.0`); this supports **loss consistency on fixed sequences only** and does not extend to free generation or 3-seed speed validation.
- **Primary 3-Seed Pooled `dev` Results (95% article-level cluster bootstrap CIs):**
  - **`Full Fixed-2`** (`1.773958 bpb`, `1.0179B`) vs. **`T_std_eq_match` 9,381 updates** (estimated train-FLOPs-matched, `1.801858 bpb`, `0.9805B`): **`+1.5484%`** `[+1.3260, +1.7709]`.
  - **`Full Dynamic 0.8B` `coop_direct`** (`1.783550 bpb`, `0.799974B`):
    - vs. `T_std_eq_match` 9,381 updates: **`+1.0160%`** `[+0.7861, +1.2419]`
    - vs. own `Fmix` (`1.809516 bpb`, `0.800000B` expected): **`+1.4350%`** `[+1.3615, +1.5206]`
    - vs. cross-article same-band swap (`1.803053 bpb`): **`+1.0817%`** `[+1.0150, +1.1592]`
  - **Loop-1 row reduction:** `91.83%` (3-seed mean; `RandEMA` `90.46%`).
- **Reference-Only Step-Matched Row (`8,192` Updates, Point Estimates Only):** For `seed 67`, the original `8,192`-update `T_std_eq` checkpoint was not retained (only the `9,381`-update checkpoint was kept). A separate temporary `8,192`-update rerun produced `1.841179 bpb` vs. the original logged `1.854628 bpb` (`sha256` mismatch; cause undetermined) and is **not** concatenated onto the original `9,381`-update training curve. Consequently, the `8,192`-update step-matched comparison (`Full Fixed-2` vs. `T_std_eq 8,192`) is reported as a **reference-only point estimate**: **`+3.7388%`** using the rerun (`1.842859 bpb`) and **`+3.9724%`** using the original logged `seed 67` value (`1.847342 bpb`).
- **Honest Reversal (`Full` vs. `RandEMA`):** At `15.84M` (`ctx = 1024`), `Full` trails `RandEMA` in pooled 3-seed `dev` bpb:
  - **Exit 2 (`Fixed-2`):** `seed 67` **`-0.5512%`** `[-0.7096, -0.3930]`, `seed 68` **`+0.2262%`** `[+0.0721, +0.3815]`, `seed 69` **`-0.8958%`** `[-1.0591, -0.7184]`; 3-seed pooled **`-0.4039%`** `[-0.4926, -0.3181]` (`1.773958` vs. `1.766822 bpb`).
  - **Exit 1 (`Fixed-1`):** 3-seed pooled **`-0.7070%`** `[-0.7939, -0.6186]` (`1.858167` vs. `1.845122 bpb`).
  - **Dynamic `0.8B` `coop_direct`:** 3-seed pooled **`-0.3841%`** `[-0.4759, -0.2917]` (`1.783550` vs. `1.776726 bpb`).
  - Accordingly, we do **not** claim consistent superiority of learned boundaries over `RandEMA` or component-level attribution of the accuracy gain over `T_std_eq`.

#### 6.2 Exp. 093 — Independent Single-Conversation Speed Table on Tesla P40 (`seed 67`, `15.84M`, `ctx = 1024`)

Measured independently from Exp. 085 (`4.51M`, `ctx = 512`) on a single NVIDIA Tesla P40 (`60` inputs, `6`-order alternation, `p05` throughput ratios; engine logits parity `max |diff| <= 2.19e-5` vs. PyTorch FP32, token match PASS):

| Benchmark (`15.84M`, `ctx = 1024`, `seed 67`, single P40) | Metric / Protocol | `T_std_eq_match` | `RefractLoop Fixed-2` | `RefractLoop Dyn08B` | Key `p05` Ratio / Note |
|---|---|---:|---:|---:|---|
| **Prefill 1,024 tokens** | `60` inputs, `6`-order alt., `p05` tok/s | `36,663.4` | `145,999.6` | `146,687.6` | **`4.001x`** `[3.957, 4.067]` (`Dyn08B / T_std`) |
| **Free-Gen Decode 128 tokens** | `60` inputs, `6`-order alt., `p05` tok/s | `1,393.5` | `1,811.3` | `1,799.0` | **`1.291x`** `[1.285, 1.292]` vs. `T_std`; **`0.993x`** `[0.988, 0.995]` vs. `Fixed-2` |
| **Teacher-Forced Decode 1,024 tokens** | `512 + 1024`, `10` convs, `p05` tok/s | `1,205.9` | `1,677.5` | `1,868.5` | **`Dyn/Fixed2 = 1.114x`** (`1.549x` vs. `T_std`; L1 halt `36.44%`) |
| **Continuous Free-Gen `512 + 128` (no reset)** | `32` articles (PyTorch diagnostic) | — | — | L1 halt **`44.12%`** | Natural continuation L1 halt `42.82%` |

#### 6.3 Exploratory Appendix: Exp. 094 — `96.70M` (`ctx = 1024`, A100, `seed 67`, 4,096 Updates) ([summary_094_96m_exploratory.json](results/summary_094_96m_exploratory.json))

- **Exploratory Status (Screen-Transcribed Appendix):** Single-seed (`seed 67`) exploratory run on NVIDIA A100-SXM4-40GB (`RefractLoop-96.70M`: `96,698,694` params vs. `T_std_eq-96.65M`: `96,646,528` params, `ctx = 1024`, `4,096` updates / `33.55M` exposed tokens; `sealed_test` untouched). Results were **transcribed from execution screen output** (no claim of lossless archival).
- **Observed Exploratory Metrics (Step-Matched `4,096` Updates Only):** `Fixed-2` (`1.823756 bpb`) vs. `T_std_eq` (`1.922818 bpb`): **`+5.1519%`** `[+4.8661, +5.4681]`; `Fixed-1` `1.856891 bpb`; `Closed-loop M` `1.825968 bpb` (`vs Fmix +0.6356%`, `vs T_std +5.0369%`, `loop2_rate 0.581`, `Loop-1 row reduction 94.55%`); fixed-sequence negative controls `|J - F| = |M - I| = |w_t| = 0.0`.
- **Mandatory Scope Limits:**
  1. Screen-transcribed exploratory appendix only; raw binary logs/checkpoints are not archived.
  2. Input-order alignment at the start of the second-half training segment is **unverified**.
  3. The `dev` split and BPE vocabulary were constructed **separately** from Exp. 093.
  4. Estimated train-FLOPs matching (`iso-train-FLOPs T_std_eq`) and single-conversation inference speed were **not measured**.
  5. The reported `0.8556` dynamic compute ratio is relative to **Exp. 094's own Fixed-2 baseline**, which is a different unit from Exp. 093's `R3` reference unit `B`.

## Verification, Limitations & Status

- **Quick Verification & Reproduction:** See [REPRODUCING.md](REPRODUCING.md) for Level 1 (self-contained CPU smoke & CUDA compile tests), Level 2 (JSON integrity checks), and Level 3 (full dataset/training reproduction).
- **Limitations & Paper 2 Errata:** See [LIMITATIONS.md](LIMITATIONS.md) for scale/domain/speed boundaries, reconciliation notes between Paper 2 and raw JSON logs, and withheld artifacts.
- **Manifest:** SHA-256 checksums of all released files in this directory are recorded in [MANIFEST.json](MANIFEST.json).

## License

- Source code and verification scripts in this repository are released under the **MIT License** ([LICENSE](../../LICENSE)).
- Upstream datasets are **not** redistributed here and remain subject to their respective upstream licenses (`wikimedia/wikipedia` under CC-BY-SA-3.0 / GFDL; `Nan-Do/code-search-net-python` under Apache-2.0).

## Citation

Please see [CITATION.cff](../../CITATION.cff) at the repository root for structured citation metadata for both Zenodo preprints (Paper 1 and Paper 2).

---

## Japanese Summary / 日本語概要

本ディレクトリは、未査読プレプリント論文 2 本目（Zenodo DOI: `10.5281/zenodo.25288871`、著者 `chitatap_lab`）に対応する公開コード・集計結果・検証テストをまとめたものです（552B MoE 推論最適化トラックとは別研究です）。

- **仮説と突破点:** 自然言語の階層構造をルールなしで学習し、共有重みの再帰計算と組み合わせることで標準 Transformer を上回る効率を狙う仮説から出発しました。既存の動的再帰モデルが実走で崩れる主因（KV 履歴汚染 `J - F` が実走悪化 `M - I` の `77.3%–80.1%`、Exp. 073）を特定し、`R8-K2`（`4.51M` パラメータ、`ctx=512`）では下位 1 層を書き込み専用 KV として停止判断から分離（`|J - F| = |M - I| = |w_t| = 0.000`）、学習境界による粗い Loop 1（FFN `512`ch、行数 `92.55%` 削減）と語単位の Loop 2（FFN `2,048`ch）を `p_1`-free 協調停止器で制御します。
- **主な実測:** 日本語 Wikipedia の `dev`（3 シード、Exp. 084）および 1 回限り評価の `sealed_test`（954 記事、`seed 67` のみ、Exp. 087）で、`R8-K2-Full` はパラメータ一致の 16 層 `T_std_eq`（8,192 歩、および `seed 67` のみで比較した `model_r8k2_084.py` の共通仮定に基づく学習 FLOPs 一致推計 9,734 歩）と自身の `Fmix`・`RandEMA` を上回りました。Tesla P40 上の単一会話推論（Exp. 085、`seed 67`）では Prefill `2.8195x`、自由生成 Decode `1.6871x`（4,000 語・512 語ごとリセットの各会話 1 秒窓 10 ms 刻み `p05` の 10 会話平均比で自由生成 `1.7625x`、教師強制 `1.9742x`）を記録しました。
- **v2 追試と因果診断（`RefractLoop`、Exps. 090A/B/C, 091, 092）:** 公開後の v2 追試として、アーキテクチャ名を **`RefractLoop`**（旧 `R8-K2`）へ整理したうえで 5 本の検証を実施しました。Exp. 090A では Exp. 084 の `seed 67` 乖離の真因が 2 スレッド同時起動による PyTorch グローバル CPU RNG 競合であることを特定（直列 5/5 完全一致 `12.001041 bits`）。Exp. 091 では独立直列初期化・領域別 FLOPs 一致の 3 領域 3-seed 追試を実施し、`ja_wiki`（`Full F2 1.8464` vs `9894 +0.43% [+0.21, +0.64]`）・`en_wiki`（`2.1291` vs `9913 +0.27% [-0.29, +0.84]`）を確認。Exp. 092 では文書シャッフル済み `py_code` で 3-seed クリーン再計測（`Full F2 1.2928` vs `8192 -14.24%` / `10335 -18.53%`、一方 `RandEMA` には `+2.34%`・`Fmix` には `+2.61%` で 3/3 勝）と敗因分解（再出現識別子が総差の `34.30%`、`indent >= 2` が `82.18%`、括弧深度 `0 -> 3+` で `+0.177 -> +0.366 bpb`）を完了しました。さらに Exp. 090B で親加点 $\lambda b_j$ の因果介入（$\lambda=0$ で全 3 領域悪化、`Q5` 悪化が `Q1` の `6.0x–11.7x`）、Exp. 090C で Exp. 085 の自由生成停止率低下（`5.78%` vs 教師強制 `42.93%`）が実装バグではなく（再生一致 `0 / 40,000` 不一致）4.51M 貪欲復号の 8-gram 反復崩壊（`97.34%`）に起因し、非反復区間では `39.18%` の L1 停止が維持されることを確認しました。
- **スケール検証（Exp. 093 正式 3-seed ＆ Exp. 094 探索付録）:**
  - **Exp. 093（`15.84M`, `ctx = 1024`, 正式 3-seed 67/68/69, 日本語 `dev` 320 記事）:** 学習費は順伝播費×3 による **推計**（Full 8,192 更新 vs `T_std_eq_match` 9,381 更新）、演算量 `B` は 093 の R3 固定 2 周基準（`Full Fixed-2 = 1.0179B`, `T_std_eq = 0.9805B`, `coop_direct = 0.799974B`, `Fmix = 0.800000B` 期待値）。3-seed 統合で `Full Fixed-2`（`1.773958 bpb`）は `T_std_eq_match`（`1.801858 bpb`）に **`+1.5484%` `[+1.3260, +1.7709]`**、`Dynamic 0.8B` `coop_direct`（`1.783550 bpb`）は `T_std_eq_match` に **`+1.0160%`**、自身 `Fmix` に **`+1.4350%`**（Loop-1 行削減 `91.83%`）。記憶分離負対照（6/6 = `0`）は **固定列上の損失整合** を支持する範囲に限定。同更新 8,192 比較は `seed 67` の一時再走値（`1.841179` vs 元記録 `1.854628`）を元の 9,381 更新曲線に繋げず **参考欄・点推定のみ**（再走採用 `+3.7388%`、旧値 `+3.9724%`）。一方、`Full vs RandEMA` は第 2 出口で s67 `-0.5512%` / s68 `+0.2262%` / s69 `-0.8958%`（統合 **`-0.4039% [-0.4926, -0.3181]`**）、第 1 出口統合 **`-0.7070%`** と逆転しており、学習境界の一貫優位や改善部品の特定までは主張しない。
  - **Exp. 093 独立速度表（`seed 67`, Tesla P40 1 枚、60 入力、6 通り交替、`p05` 比 — Exp. 085 と独立）:** Prefill 1,024 語 **`4.001x`**、自由生成 128 語 **`1.291x`**（対固定 2 周 **`0.993x`**）、教師強制 1,024 語 **`Dyn/Fixed2 = 1.114x`**、連続 `512 + 128` 停止率 **`44.12%`**。
  - **Exp. 094 探索付録（`96.70M`, A100, `seed 67`, 4,096 更新, 画面転記）:** 同更新で **`+5.1519%`**（`1.823756` vs `1.922818 bpb`）を記録した画面転記の探索付録。後半開始位置の入力順一致未確認、`dev`/BPE は 093 と別作成、学習費合わせ・単一会話速度は未測、動的停止比 `0.8556` は 094 自身固定 2 周比で 093 の `B` と別定義。
- **限界・訂正・次の一手:** 自由生成時の動的停止単体での高速化は未確立（`4.51M` Exp. 085 `1.0062x`、`15.84M` Exp. 093 `0.993x`）、Python コード（Exp. 086 / 092）では絶対 bpb で 16 層 `T_std_eq` に敗北、`15.84M` では `Full` が `RandEMA` に逆転（統合 `-0.4039%`）しており、`96.70M` 級の正式多シード・推計学習費合わせ・単一会話速度検証も未実施です。なお論文 2 本文中の「Japanese News」表記は日本語 Wikipedia（`wikimedia/wikipedia` `20231101.ja` shard 0）の誤記であり、冒頭および [LIMITATIONS.md](LIMITATIONS.md) に訂正を明記しています。
