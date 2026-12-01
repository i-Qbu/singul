# Ideas log

Running list of ideas under consideration. **Everything here is a hypothesis or an estimate, not a result.** Each entry says whether it would change model outputs ("value-preserving" vs "changes values"), what would test it cheaply, and where the idea comes from. arXiv IDs were checked against paper titles by an agent; summaries of papers are ours.

## A. Make a batched verification pass cheaper (value-preserving)

| # | Idea | Smallest test | Status |
|---|---|---|---|
| A1 | Keep expert pre-issue enabled for batched passes (today it is effectively disabled when more than one row is verified) | Count pre-issues and per-row time for 1–17 rows | planned |
| A2 | Read weights once for 13–16 rows instead of two ≤8-row launches; use one accumulation order for every row count | Synthetic kernel test on one GPU | idea (from source reading) |
| A3 | Balance the two GPUs 20:20 layers and split work inside a layer (one hand-off per layer) instead of 14:26 in series | Already: one layer's FFN −21.07% vs single GPU; next: all layers | partly measured |
| A4 | Write a batched INT8 (dp4a) kernel that keeps the existing per-32-value activation quantization but reuses weight tiles across rows like cuBLAS does | Profile cuBLAS INT8 tiling; measure 4/16/64 rows | idea |

## B. Cut fixed per-pass overhead (value-preserving)

| # | Idea | Smallest test | Status |
|---|---|---|---|
| B1 | One launch per GPU per pass: put host steps and copies inside the CUDA Graph | Synthetic graph with host and copy nodes | idea |
| B2 | Fuse the ~40 small kernels per layer into ~7 (norms, router top-k, mixing steps) | Kernel census from an untraced run | idea |
| B3 | Do token selection and acceptance on the GPU instead of copying full-vocabulary logits back | Count and time device-to-host copies | idea |
| B4 | Persistent GPU kernel polling a pinned-memory mailbox, so no driver call per step | Round-trip latency microbenchmark | idea |
| B5 | Measure wake-up latency of host threads and driver calls with eBPF instead of per-kernel tracing (tracing adds ≈7%) | bpftrace histograms during a short run | planned |

## C. Draft more tokens per pass

| # | Idea | Smallest test | Status | Source |
|---|---|---|---|---|
| C1 | Stop verifying rows behind the first rejected draft token part-way through the layers (a staged pipeline that discards early, like successive halving) | Fit a small accept/reject probe on layer 10/20/30 states | idea | Hyperband, arXiv:1603.06560 |
| C2 | Use the model's own multi-token-prediction module, with block length chosen from its confidence | Acceptance by language and by confidence band | planned | — |
| C3 | Deepen the drafter by looping its layers (weight sharing) and interleave loop depths in one batch so weights are read once | Small re-training of the drafter on recorded hidden states | idea | Universal Transformers, arXiv:1807.03819; ALBERT, arXiv:1909.11942 |
| C4 | Train the drafter on the full distributions that verification already produces, adapting it to one user's sessions | Offline split of recorded data | idea | — |
| C5 | Early-exit/self-speculative drafting from a middle layer with a small trained head | Head accuracy at layer 20 | idea | LayerSkip, arXiv:2404.16710; Kangaroo, arXiv:2404.18911; SWIFT, arXiv:2410.06916; Draft & Verify, arXiv:2309.08168 |
| C6 | Draft from the context itself (copied spans, tool-call formats, suffix matches) — tool calls are highly predictable | Accepted tokens per pass by segment type | partly measured | — |
| C7 | Run drafting on otherwise idle GPUs on another machine (only hidden states and token IDs cross the network) | OpenCL throughput and network round trip | idea | — |
| C8 | Split weights into high/low bit planes; run a pass with only the high plane as a draft, verify with both planes (identical to the full weights) | Agreement of the high-plane model with the full model | idea | — |
| C9 | Parallel drafting/verification arrangements | — | to read | PEARL, arXiv:2408.11850; Block Verification, arXiv:2403.10444 |

## D. Memory and placement (value-preserving)

| # | Idea | Smallest test | Status |
|---|---|---|---|
| D1 | Sliding-window K cache as a 128-entry ring | **done: bit-identical at 32K/65K** | measured |
| D2 | Stripe each expert across four readers (two GPUs, two NUMA nodes) and balance per layer | One layer striped, 1 and 8 rows | idea |
| D3 | Reuse the KV cache across conversation turns (needs identical token prefixes; see the tokenizer finding) | Prefix-match length per turn on public multi-turn data | planned |
| D4 | Keep 1M-token context feasible: compute indexer scores as exact INT8 matrix products, with exact pruning by score upper bounds | Indexer timing at 32K / 240K / 1M keys | idea |

## E. Changes that would alter outputs (kept separate; judged by KL against the baseline)

Q4_K dense weights; lower-bit storage for rarely used experts; activation format compatible with off-the-shelf INT8 GEMM; fewer experts per token. None of these is adopted.

## F. Decisions on official approximations

| # | Item | Status |
|---|---|---|
| F1 | Accept DeepSeek's SWA Bounded Replay (approximate rebuild of second-half SWA KV from the last `n_win` prompt tokens, described in the official technical report) as part of the baseline; measure its KL against our equivalence line and its prefill speed-up; keep looking for a fast exact path. See [decision-swa-bounded-replay.md](decision-swa-bounded-replay.md). | accepted, measurement planned |
