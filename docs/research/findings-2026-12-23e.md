# Exact W=8 serving waves 16 and 17: 46.54 tok/s on ja1 and 36.27 tok/s on code1 (552B MoE)

Date: 2026-12-23. Status: isolated prototype runs (waves 16 and 17 complete, `0 bit-diff` exact, not deployed to production). Continues from `findings-2026-12-23d.md` (waves 13 to 15).

## Hypothesis & goal

After wave 15 reached `44.57 tok/s` (`ja1`) and `35.10 tok/s` (`code1`), we executed two lossless (`0 bit-diff`) waves:
- **Wave 16**: decompose and hide the remaining `7.39 ms` unprofiled `diff` (mostly Engram TCP fetch), fuse `lm_head` postprocessing into 1 pass, issue early local-half D2D in `launch_chain`, and switch `wait()` to completion-order `memcpy`.
- **Wave 17**: parallelize the router CPU phase across 8 tokens, verify whether completion-order `wait()` polling should be reverted, and refit dynamic GPU-to-CPU offload (`g_sh_dyn_offload=1`) to current wave 16 timings.

Go/no-go gate: strict byte-identical logits (`66,708,480 B`, `cmp=IDENTICAL`, `mismatch=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs the previous wave's `W=1` baseline, plus same-day quiet ABBA (`gen=128`, `W=8`, `K=2`).

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, 384 routed experts, 6 active + 1 shared per token, dense FP8/Q8_0, routed MXFP4), temperature 0.
- Hardware: dual-socket xeon 8259CL (48 cores, 448 GiB DDR4), two tesla p40 GPUs (`sm_61`, ECC on).
- Build: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`, `warn_cpp=0`, `warn_nvcc=0`.
- Binary SHA-256 prefixes:
  - Wave 15 baseline `opt15`: `4d1839d11fc9`
  - Wave 16 `opt16`: `5bed56a1c88e` (`mlp2_x<16,3,true>`: `48 regs, 0 B spill`)
  - Wave 17 `opt17`: `bf3161ba4b02` (CPU-only diff; `gpu_exact.cu` unchanged from wave 16)
- Hygiene: exclusive lock, `gen=128`, `W=8`, `K=2`, `GX_SPLIT=0`.

## Measured results (ABBA & bandwidth)

| Wave | Input | Round ms (A -> B) | ms/tok (A -> B) | tok/s (A -> B) | Change | `p95` (ms) | vs prod |
|---|---|---:|---:|---:|---:|---|---:|
| 16 (4/4 clean) | `ja1 W=8` | 179.00 -> 174.71 | 22.39 -> 21.86 | 44.66 -> 45.76 | +2.45% | 188.02 to 188.07 (B) | +78.32% |
| 16 (clean cmp)* | `code1 W=8` | 227.83 -> 223.71 | 28.49 -> 27.98 | 35.10 -> 35.74 | +1.82% | 253.07 to 254.01 (B) | +72.66% |
| 17 | `ja1 W=8` | 175.22 -> **171.77** | 21.91 -> **21.49** | 45.63 -> **46.54** | +2.00% | **183.61 to 187.80** (B) | **+81.38%** |
| 17 (4/4 clean) | `code1 W=8` | 223.34 -> **220.46** | 27.93 -> **27.57** | 35.80 -> **36.27** | +1.30% | **250.05 to 250.80** (B) | **+75.21%** |

\* Notes:
- Wave 16 `ja1`: `B1/B2` spread was only `0.011 ms` (`174.713 / 174.702 ms`).
- Wave 16 `code1`: `A1/B1/B2` `lean=clean` (`A1` had `vm_pgfault=136.4K`, `A2` had `bg_seen_post`); `B2` reached `35.83` tokens/s (`223.16 ms`), full 4-run mean `233.76 -> 223.71 ms` (`-4.30%`). Table compares wave 16 `B` vs clean wave 15 mean `227.83 ms`.
- Wave 17 `ja1`: `B1/B2/A2` `lean=clean` (`A1` had `bg_seen_post`); `B1` reached `46.73` tokens/s (`171.08 ms`).
- Wave 17 `code1`: `4/4` `lean=clean`; `B2` reached `36.31 tok/s` (`220.23 ms`), `p95` improved by `-3.39 ms`.

### Key implemented changes (all 0 bit-diff)

- **Wave 16**:
  - **CPU-1a (Engram TCP async hide)**: measured remaining `diff 7.39 ms` as `eg_tcp=5.03 ms`, `post=0.85 ms`, `lg_alloc=0.58 ms`, `fin=0.15 ms`. In `v1`, a persistent worker fetched `miss0/miss1` behind `layer 0` and `layers 1 to 13` (`eg_tcp 5.27 -> 2.54 ms` on `ja1`, `5.24 -> 2.43 ms` on `code1`). In `v2`, moving `decode_row` and `fnv_f32` onto the worker collapsed `eg_tcp` by **92%** (`ja1 5.25 -> 0.44 ms`, `code1 5.40 -> 0.39 ms`) and total `diff` to **`2.59 ms`** (`ja1`) / **`2.63 ms`** (`code1`).
  - **CPU-1b**: fused `lm_head` postprocessing (`argmax + isfinite + fnv1a`, preserving exact seed `1469598103934665603ULL`) into 1 pass, cutting `5.2 MB` re-reads (`ja1 178.63 -> 177.13 ms`, `code1 226.12 -> 224.16 ms`).
  - **GPU-1**: early local-half D2D in `launch_chain` plus completion-order `wait()` `memcpy` (`ja1 q 22.62 -> 22.27, o 28.46 -> 28.11 ms`; `code1 q 23.67 -> 23.07, o 29.63 -> 29.16 ms`).
- **Wave 17 (CPU-only diff)**:
  - **CPU-B (router parallelization)**: parallelized `std::sqrt(softplus_stable) + topk_desc_into + wsel` across 8 tokens with `thread_local` buffers (`ja1 rt 13.77 -> 10.46 ms`, **`-24.0%`**; `code1 rt 14.11 -> 10.83 ms`, **`-23.2%`**).
  - **CPU-A (refit dynamic offload)**: linear profiling on wave 16 `ja1 B2` (`600` layer rounds) showed `85%` of `w_dn=4.18 ms/rnd` (`3.56 ms/rnd`) concentrated in `p_gpu >= 40` (`190/600` layers; `g_dn ~ 260 + 25*p_gpu`, `c_tot ~ 100 + 180*u_cpu`). Refitting `g_sh_dyn_offload=1` with `L-hot` priority and ascending `np` (`ja1 fb=292/519`, `code1 fb=12/17`) cut `ja1 w_dn` by **76.1%** (`3.72 -> 0.89 ms`) and `g_dn` by **`-1.12 ms`** (`47.07 -> 45.95 ms`), with near-zero impact on `code1` (`w_dn 0.65 -> 0.53 ms`).

### Policy check & socket balance

- **Cold-input policy preserved (wave 16 CPU-2)**: `--shelf-prebuild 1` runs during `run_gen()` prefill, so no input-independent `shelf` set exists at startup. Startup `L-hot` exclusion was skipped to preserve strict cold-input policy.
- `imc_rd0` ratio rose further on `ja1`: wave 17 `14.44% -> 15.40%` (`code1` stable).

## Quality & integrity

- Both wave 16 and wave 17 passed strict byte-identical `0 bit-diff` checks (`66,708,480 B` logits, `cmp=IDENTICAL`, `mismatch=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs the previous wave's `W=1` baseline.
- `logits_fnv_chain` matched exactly after async Engram decoding and fused 1-pass `lm_head` postprocessing.

## Negative results & limits

1. **Wave 17 GPU-1b (reverting `cudaStreamQuery` to `cudaStreamSynchronize`)**: rejected because `ja1 q` regressed `22.37 -> 22.75 ms`, `g_dn 47.07 -> 47.24 ms`, `code1 q 23.35 -> 23.96 ms`, `o 29.41 -> 29.73 ms`. Confirmed wave 16 completion-order `wait()` `memcpy` is beneficial and restored `gpu_exact.cu`.
2. **Startup `shelf_lhot_overlap` exclusion skipped**: incompatible with cold-input policy; dynamic swap during idle decode windows remains future work.
3. **Not deployed**: production serving binary remains unchanged.

## Discussion

Across waves 16 and 17, exact `W=8` throughput climbed to **`46.54 tok/s`** (`ja1`, **`+81.38%`** vs production `25.66`) and **`36.27 tok/s`** (`code1`, **`+75.21%`** vs production `20.70`) at `0 bit-diff`. Notably, refitting `g_sh_dyn_offload=1` (previously rejected in wave 6) worked decisively once calibrated to wave 16's faster CPU timings and combined with `L-hot` priority.

Top three remaining bottlenecks (`ja1 B1 / code1 B2`):
1. **`routed` (`c_gu+c_dn`)**: `ja1 76.57 ms` (`43.36 + 21.59`) / `code1 123.37 ms` (`74.14 + 37.02`), where `28.3% to 30.8%` `L-hot` overlap with GPU `shelf` remains the largest structural headroom.
2. **`attn`**: `ja1 66.81 ms` (`q=22.02, c=14.65, o=28.11`) / `code1 68.96 ms` (`q=22.78, c=14.91, o=29.23`).
3. **`shelf g_dn` (`w_dn`)**: `ja1 45.85 ms` (`w_dn=0.88`) / `code1 38.63 ms` (`w_dn=0.53`), alongside `router 10.48 / 10.71 ms`, `lm 3.47 / 3.49 ms`, and `diff 2.57 / 2.60 ms`.

## Reproducibility

- Build flags: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`.
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` on `ja1`/`code1` x `W=1`/`W=8` against the previous wave's `W=1` baseline, then run quiet solo same-day ABBA (`gen=128`, `W=8`, `K=2`, `GX_SPLIT=0`, exclusive lock).
- Binary SHA-256 prefixes are listed in Fixed setup. Model weights are not distributed in this repository.
