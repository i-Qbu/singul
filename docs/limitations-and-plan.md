# Known limitations and plan

## Limitations
- One machine, one model, one configuration. No results on other hardware.
- The measured weights are a locally modified variant (80 dense tensors differ from the official release); results with the official weights are pending.
- Most numbers in `results.md` are labeled *reported*: they come from internal agent reports and were not all re-checked against raw records for this document.
- No end-to-end speedup has been demonstrated yet.
- Desk estimates below rely on assumed values (draft acceptance, batch cost) that have not been measured.

## Estimates (label: estimate — not results)
Internal desk calculations suggest that removing measured inefficiencies (GPU layer imbalance, serialized GPUs, fixed per-pass overhead of roughly 18–25 ms, expert pre-issue being disabled for batched verification) and verifying several drafted tokens per pass could reach a few hundred tokens/s for output. Reaching 1,000 tokens/s would additionally require faster value-preserving batched kernels (≈1.3× the current per-row compute rate), long verification batches with high draft acceptance, and reduced per-row expert reads. These figures are uncertain and may be revised by measurement.

## Plan (subject to change)
1. Measure batched verification cost per row count and fix the identified kernel-path issues; make a drafted pass faster than a non-drafted one.
2. Rebalance GPU layers and run both GPUs within a layer; reduce fixed per-pass overhead (fewer launches, fused small kernels).
3. Store the sliding-window KV cache as a 128-entry ring; measure prefix KV reuse across turns.
4. Rebuild the model from the official weights in formats that keep values unchanged.
5. Quality check: teacher-forced KL / top-1 on fixed text for each change; a 960-question public set at the start and end.
