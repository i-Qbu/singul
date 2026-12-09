# Research findings log: 2026-12-09 afternoon (hardware limits, engine stage-2b, and negative results)

Date: 2026-12-09
Scope: Standalone c++20 engine full-layer verification, memory/bandwidth hardware audit, negative results on output-head bounding and green-function low-rank hypothesis, and hardware-limit salvage audit.

## 1. Standalone c++20 engine full 40-layer pass (pass)

- Implemented an independent c++20 forward pass covering all 40 transformer layers and the output projection head without relying on external inference graph schedulers.
- Verified zero NaN/Inf across all 129,280 output logits and exact bit-for-bit reproducibility across 3 consecutive runs (0 bit-diff).
- Initial unoptimized cpu 24-core baseline measured 0.71--0.84 s/token, with routed expert f32 unpacking taking 51% of runtime and remote storage lookups taking 23%.

## 2. Persistent 40-layer synchronization skeleton (cpu verified, sm_61 built)

- Built a persistent 40-layer synchronization kernel skeleton for `sm_61` (`nvcc` exit code 0).
- Cpu simulation verified 18/18 test cases and all 24 arrival-order permutations with 0 bit-diff.
- Physical dual-gpu latency measurement is queued as the next isolated run.

## 3. Full 1,042-tensor ledger and dual-socket memory-channel discovery (pass)

- Audited all 1,042 tensors (305.6 GB total) across 14 tensor categories with 0-byte discrepancy.
- Hardware edac inspection revealed that socket 0 has only 2 dimms across 2 channels (measured streaming bandwidth 37.9 GB/s), whereas socket 1 delivers 110.6 GB/s.
- This explains the asymmetric socket bandwidth ratio (roughly 25:75) and dictates asymmetric numa work partitioning for all cpu kernels.

## 4. Two-plane exact argmax upper bound on output head (rejected)

- Tested exact argmax pruning on the bf16 output projection (`129,280 x 5,120`, 1.324 GB) using a two-plane mantissa split.
- Although accuracy was 64/64 exact (0 bit-diff), pure bf16 weights leave 79.10% of weight mass in plane 2, yielding 0% plane-2 read reduction and 2.11x total byte overhead.
- Conclusion: Two-plane bit-splitting does not accelerate pure bf16 output heads; hierarchical cluster-bound pruning (k-means centroid + residual radius) is queued as the replacement test.

## 5. Delayed-flush int32 window for sm_61 dp4a accumulation (partial pass)

- Implemented a `K=1,024` delayed-flush int32 accumulation window to reduce 64-bit arithmetic pressure on `sm_61`.
- Verified 0 bit-diff across 21 cpu reference cases and clean `sm_61` compilation, reducing ptx 64-bit instructions (`shl.b64` 9 -> 3, `add.s64` 19 -> 12).
- With 1 output per thread, register count only dropped from 44 to 40; a 4x4 output-tiled kernel with bank-conflict-free shared memory layout is queued for physical gpu measurement.

## 6. Four-gram green-function differential low-rank hypothesis (rejected)

- Measured participation ratio of hidden-state differences across layers under controlled 4-gram perturbations.
- Layer 0 showed concentration (participation ratio 64 -> 34), but layers 2 through 39 spread to match the control distribution.
- Conclusion: Deep layers do not exhibit a global low-rank differential subspace under 4-gram shifts; the low-rank differential shortcut is rejected.

## 7. Historical hardware-limit salvage audit (completed)

- Audited prior cpu, gpu, and concurrency logs to catalog unexploited hardware headroom:
  - Cpu routed kernels in stage-2b were unpacking to f32 at 10.5 GB/s instead of reusing existing bit-exact avx-512 vnni kernels (~10x below socket-1 peak).
  - Socket 0 (24 cores, 37.9 GB/s, 26% of total cpu bandwidth) was left completely idle in recent runs, and stage-2b used `mutex+condvar` wakeups instead of the verified 2-level tree barrier.
  - Physical dual-gpu ecc-on streaming ceiling is 251 GB/s per card (502 GB/s combined), while earlier gpu kernels suffered 16-way shared-memory bank conflicts and excessive shared-load to dp4a ratios.
- Consolidated all findings into a shared pre-implementation hardware-limit checklist for future cpu/cuda kernels.
