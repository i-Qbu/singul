# Results

Labels: **[measured]** taken from a raw run record; **[reported]** stated in an internal agent report whose raw record was not re-checked for this document; **[estimate]** a desk calculation; **[unverified]** not checked against a raw record.

All runs: single conversation, temperature 0, configuration as in the README unless noted. Raw records live on the author's machine and are not published (they contain local paths and model fingerprints); the field names below are those in the raw JSON files.

## 1. Baseline decode speed

| Quantity | Value | Label | Raw record field |
|---|---|---|---|
| Timed decode tokens | 499 (after a 39-token Japanese prompt) | measured | `timings.json: ik_eval_tokens`, `input_tokens` |
| Decode time | 38.822 s | measured | `generation_seconds` |
| Decode speed | 12.853 tokens/s = 77.80 ms/token | measured (499 / 38.822) | derived |

## 2. Per-token time breakdown (traced run, Nsight Systems)

Tracing slows the run: 83.23 ms/token traced vs 77.80 untraced (+6.98%). Figures are per decoded token, from the traced run (`breakdown.json`). Intervals overlap, so they do **not** add up to the wall time.

| Component | GPU 0 (layers 0–13) | GPU 1 (layers 14–39) | Label |
|---|---:|---:|---|
| Q8_0 dense matmuls | 12.836 ms | 22.560 ms | measured |
| Routed-expert (MXFP4) matmuls on GPU | 7.845 ms | 14.547 ms | measured |
| Other matmuls | 2.257 ms | 2.993 ms | measured |
| Non-matmul kernels | 3.649 ms | 7.038 ms | measured |

| Quantity | Value | Label |
|---|---|---|
| Wall time per token (traced) | 83.23 ms | measured |
| Fraction of wall time when both GPUs run kernels simultaneously | 1.86% | measured |
| CPU routed-expert compute | 22.17 ms/token | measured |
| Host time inside CUDA stream synchronization calls | 47.60 ms/token (this is waiting for GPU work, not idle time) | measured |
| Host-to-device / device-to-host transfer time | 0.68 / 0.22 ms/token | measured |
| CPU expert time overlapped with GPU kernels | 93.5% | reported |
| GPU layer split | 14 : 26 layers, giving a 36 : 64 load imbalance | reported |
| Single-GPU read-only kernel bandwidth | 251 GB/s (72.6% of the 346 GB/s specification) | reported |

## 3. Experiments that changed timing without changing values

| Experiment | Result | Label | Scope |
|---|---|---|---|
| Split one layer's FFN (layer 23, shared expert) across both GPUs, run in parallel | FFN time **−21.07%** vs single GPU (median 0.637 ms vs 0.808 ms over 84 paired trials); outputs bit-identical on 96 fixed activations | measured | **One layer's FFN only. Not an end-to-end speedup.** |
| Same split, attention projections | −4.05% vs single GPU | reported | one layer |
| Remove host synchronization before expert-output transfer (2,520 → 0 calls per 64-token run) | Decode −1.12% (Japanese), −0.51% (code); 64/64 tokens and text identical | reported | short A/B |
| Repeat the baseline twice independently | KL 0, top-1 20/20 on a 20-position sample | reported | reproducibility floor |

## 4. Experiments that did not help (with known or suspected cause)

| Experiment | Result | Label | Cause |
|---|---|---|---|
| Speculative decoding with the model's own MTP module (DSpark, 5-token blocks) | Slower than no draft; verification took 92–95% of the time; 1.96 (Japanese) / 3.30 (code) tokens confirmed per cycle | reported | Suspected: expert pre-issue is disabled for batched verification passes (≈20,000 vs 40 pre-issues); not yet isolated |
| First attempt at splitting layer 23 across GPUs | +0.8% (slower) | reported | Work split was too small relative to the hand-off cost; a different split point gave the −21.07% above |
| Drafting with a "shelf-only" model (only GPU-resident experts) | top-1 agreement with the full model 58.2%, mean KL 1.789 on 500 Japanese positions | reported | Substitution errors compound across layers |
| Dense weights in Q4_K instead of Q8_0 | 13.050 vs 12.853 tokens/s; changes outputs | reported | Single-token dense time is not dominated by bytes read in the current kernels |
| 65,536-token context | Out of memory on GPU 1 | reported | The sliding-window K cache is allocated for every position (≈44.5 MB per 1,000 tokens) |

## 5. Not yet measured

End-to-end effect of the patches in `patches/`; batched verification cost for 12/13/16/17 rows (a kernel-path boundary was found in the source at 12|13 and 16|17 rows); prefix KV reuse across conversation turns; behavior at long contexts.
