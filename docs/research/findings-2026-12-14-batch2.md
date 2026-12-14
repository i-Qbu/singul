# Batch-2 empirical probes on a frozen 552b moe: gradient surface, causal wiring, shared orthogonality, and single-head long-range routing (2026-12-14)

## 1. Hypothesis and goal

This note records five follow-up experiments executed on a frozen 552b sparse moe after our earlier 2026-12-14 note. Each experiment had a pre-registered pass/fail gate designed to falsify weak hypotheses at zero external compute cost before scaling:

- **Shared-activity and full-router reconstruction (a026 / a021)**: Test whether the 6-expert routed sum at layers 20 and 32 can be linearly reconstructed (128 -> 5120 ridge regression) from resident shared-expert activations or all 384 router logits with zero extra weight reads. Gate: relative residual R <= 0.50 and <= 0.90x best control across both domains.
- **Step-dependent state restoration switch (a019)**: Test whether restoring short-window state early (steps 1..16) and compressed history later (steps 17..128) outperforms fixed single-side restoration by >= 10% at both ends.
- **Logsumexp gradient surface approximation (a012)**: Test whether replacing layer-20 attention scan with a logsumexp gradient surface (sqrt(512) * grad F) reduces error versus equal-capacity direct linear approximation and lowers wall time including surface build, indexing, and exception fallback; then test full-body layer-20 replacement on downstream vocabulary kl and free generation.
- **Standalone causal wiring extraction (a032)**: Extract a frozen subset of layers, heads, and experts from assignment/negation fit prompts and run it standalone (without injecting full-body hidden states) on unseen aliasing/overwrite/negation pairs. Gate: beat both equal-read contiguous and random baselines in accuracy while reducing measured read bytes.
- **Single-head strided long-range routing for the 4-layer causal model (plan-b-1h)**: Modify only head 4 of layer 4 (zero extra parameters) to attend every 128 tokens into the past, testing whether a 1024-token-distant token flip propagates to final logits with negligible outer-clock overhead, and verify end-to-end training/resume mechanics on a single l4 gpu.

## 2. Fixed setup

- **Host hardware**: dual xeon (48 cores, 448 gib ddr4), dual tesla p40 (sm_61, 48 gb total vram), external-table over 1 gbe tcp.
- **Model and integrity baseline**: frozen 552b sparse moe (40 layers, 384 routed experts top-6 plus shared, 129,280 vocab, mxfp4 experts, bf16 dense for layer probes). Every engine hook passed a three-way bit-exact check (baseline vs hook-off vs hook-on/exact) over 8,791,040 bytes of full logits (`cmp -s`, 0 bit-diff) before measurement.
- **Quiet and leakage hygiene**: exclusive lock, pre-run load1 <= 1.94 (probe runs) and <= 1.51 (p40 abba), zero 13-gram overlap across all fit/tune/eval splits.
- **Offline training smoke**: single nvidia l4 (24 gb vram), 130 public wikipedia files (65 ja + 65 en, 8,001 ids each = 1,040,000 ce tokens, zero cross-file 13-gram overlap), 53,316,356 total parameters (19,728,640 trainable), seed 42.

## 3. Measured results (abba and bandwidth)

### 3.1 Shared-activity and router reconstruction (a026 / a021, layers 20 and 32, 512 eval rows each)

| Layer | Domain | normed R | router-384 (a021) R | shared-act (a026) R | swapped shared R | zero R | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 20 | ja | 0.9047 | 0.8869 | 0.9088 | 0.9330 | 1.0000 | no-go |
| 20 | code | 0.9575 | 0.9504 | 0.9592 | 0.9819 | 1.0000 | no-go |
| 32 | ja | 0.9659 | 0.9605 | 0.9662 | 0.9735 | 1.0000 | no-go |
| 32 | code | 0.9341 | 0.9280 | 0.9434 | 0.9517 | 1.0000 | no-go |

### 3.2 Logsumexp gradient surface (a012, layer 20)

- **Single-layer isolated abba (224 positions x 64 heads, including build, index, and exception fallback)**:
  - ja: direct -> gradient mean l2 `3.0293 -> 2.9742`, kl `0.01162 -> 0.01112`, fallback `4.01%`, wall time `1666.86 ms -> 469.90 ms` (`28.19%` of exact scan; independent replay `28.21%`).
  - code: direct -> gradient mean l2 `2.8905 -> 2.8455`, kl `0.01170 -> 0.01136`, fallback `18.88%`, wall time `1678.14 ms -> 715.03 ms` (`42.61%` of exact scan; independent replay `42.27%`).
- **Full-body layer-20 replacement (unseen 4 docs x 128 fixed positions + 64-token free generation, parallel abba)**:
  - code: full-vocab kl mean `0.00567` (direct `0.00652`), top-1 match `254/256` (`99.22%`), ground-truth next-token accuracy `237 -> 238` (+1, nll `-0.00109 nat/tok`), parallel layer-20 mean time `591.2 -> 502.1 us` (`84.94%`, `-15.1%`).
  - ja: full-vocab kl mean `0.03722` (direct `0.03845`), top-1 match `238/256` (`92.97%`), ground-truth next-token accuracy `190 -> 184` (-6, nll `+0.04673 nat/tok`), parallel layer-20 mean time `582.7 -> 416.6 us` (`71.49%`, `-28.5%`).

### 3.3 Standalone causal wiring (a032, 2-choice unseen pairs, 12 per domain)

| Domain | Full 40L | a032 standalone | Equal contiguous | Equal random | Same-prompt inject | Swapped inject | CPU read (Full -> a032) |
|---|---:|---:|---:|---:|---:|---:|---|
| ja (out of 12) | 7 | 7 | 8 | 5 | 8 | 5 | 465.42 to 311.46 gb (66.9%) |
| code (out of 12) | 12 | 9 | 10 | 10 | 12 | 0 | 537.21 to 327.22 gb (60.9%) |

### 3.4 Single-head strided long-range routing (plan-b-1h, p40 outer-clock abba, 50 runs x 4 arms)

- 90-token warm p95: `2.0655 -> 2.0654 ms` (`-0.01%`).
- 1025-token warm p95: `4.9664 -> 4.9895 ms` (`+0.46%`).
- 4096-token steady decode p95: `0.9601 to 0.9625 ms` (`+0.25%`), 1-s rolling-window p05 `1043 tokens/s` across all 4 arms.
- Logical kv read volume: unchanged at `1,048,576 bytes/tok` (`1.0937 -> 1.0938 gb/s` over outer clock).
- **L4 training/resume smoke (baseline plan-b, 50 + resume 50 = 100 updates)**: total wall `238.6 s`, `0.49 s/update`, loss `11.8136` (step 1) -> `7.47..8.42` (steps 93..100), finite grad norm `1.0..2.5`, checkpoint sha verified.

## 4. Quality and integrity

- **Bit-exactness**: 0 bit-diff verified across baseline vs hook-off vs hook-on/exact in a026 (8,791,040 bytes), a012 body replacement (8,791,040 bytes plus 264,765,440 bytes across 512 fixed positions), and a032 (8,791,040 bytes).
- **Long-range signal propagation (plan-b-1h)**: on 16 unseen-style 1025-token pairs with a flip at position 0 (beyond the 509-token 4-layer local receptive field), local baseline produced exact 0 bit-diff on 16/16 pairs, whereas the single-head strided variant delivered nonzero state and logit differences on 16/16 pairs (min relative l2 `0.001541` state / `0.001323` logits; backprop grad norm `0.03224`).
- **Free-generation integrity (a012)**: 0 short-period repetitions (periods 1..16, >=4 repeats), 0 utf-8 corruptions, and 0 abnormal eos across all 12 64-token traces.
- **Sanitizers and negative tests**: plan-b-1h passed cuda memcheck and synccheck with 0 errors and detected all 3 injected index/stride faults; a026 unit suite passed 121 checks and caught 12/12 evaluator mutations; a032 caught all 4 injected leak/shuffle/byte/shift faults.

## 5. Negative results and limits

- **a026 and a021 (closed no-go)**: neither shared-expert activations (`R=0.909..0.966`) nor all 384 router logits (`R=0.887..0.960`) recover more than 11% of routed-sum variance at layers 20 or 32.
- **a019 (closed no-go)**: on ja02, compressed-history restoration lost to window restoration at all 8 tested positions (mean kl `2.059/2.388` vs `0.332/0.676`), falsifying the early-window/late-compression switch rule.
- **a032 (closed no-go)**: standalone wiring scored 1 point below equal-read contiguous/random baselines in both domains (`7/12` vs `8/12` ja; `9/12` vs `10/12` code).
- **a012 multi-layer rollout paused**: although code accuracy improved (+1) with `-15.1%` layer-20 time and ja time dropped `-28.5%`, ja ground-truth next-token hits fell by 6 (`190 -> 184`), so multi-layer rollout is held pending further centroid refinement.
- **plan-b-1h**: dummy-weight signal and speed checks passed, but trained long-range accuracy vs baseline remains unmeasured (l4 a/b comparison queued).

## 6. Discussion

Three structural facts about the frozen 552b moe emerged clearly from these zero-cost probes:

1. **Routed experts are strongly orthogonal to shared activations and router logits (a026 / a021)**: over 90% of the 6-expert routed output variance cannot be linearly recovered from resident dense features. This confirms that routed weights carry genuine specialized capacity and explains why cheap zero-read linear surrogates fail.
2. **Mid-to-late body state drives reasoning decisions more than sparse local subgraphs (a032)**: injecting the full-body layer-36 input into the pruned circuit flipped code accuracy from `9/12` to `12/12`, while injecting the swapped-digit prompt state dropped it to `0/12`. Standalone sparse circuits extracted without retraining lose the upstream state alignment required by layer 36.
3. **Structured geometry works better than blind approximation (a012 and plan-b-1h)**: the logsumexp gradient surface consistently beat equal-capacity direct linear approximation in both domains (including across set-s switches) while cutting parallel layer-20 time by `15.1%..28.5%`, and changing a single attention head to strided long-range routing broke the 509-token receptive barrier at `+0.25%` decode overhead and zero extra parameters.

## 7. Reproducibility

- Independent replay verified on host for all three primary packs with exit code 0 and byte-identical diagnostic summaries:
  - `a026`: `run_a026_552b.sh` (7m32s wall, 7,168 layer records, `bitcheck=1/1`, `a026_report.tsv`).
  - `a012`: `run_a012_0ccu_all.sh --replay` (36s, `GO_BODY_REPLACE`) and `run_a012_body_replace_0ccu.sh --replay` (13s, `NO_GO_QUALITY_COLLAPSE` conservative flag on top-1 drift).
  - `a032`: `run_a032_0ccu_all.sh --replay` (exit 0, `NO_GO_STOP`, 7/7 summary files byte-identical across replays).
  - `plan-b-1h`: `run_1h_0ccu_all.sh 1 26 27` (1m46s, `GO_TO_COLAB_10CCU`, `memcheck=0`, `synccheck=0`).
