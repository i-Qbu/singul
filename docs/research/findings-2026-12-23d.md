# Exact W=8 serving waves 13 to 15: 44.57 tok/s on ja1 and 35.10 tok/s on code1 (552B MoE)

Date: 2026-12-23. Status: isolated prototype runs (waves 13, 14, and 15 complete, `0 bit-diff` exact, not deployed to production). Continues from `findings-2026-12-23c.md` (waves 11 and 12).

## Hypothesis & goal

After wave 12 pushed exact `W=8` `ja1` serving to `40.26 tok/s`, we executed three lossless (`0 bit-diff`) waves:
- **Wave 13**: remove the `118.6 MB/rnd` single-threaded `std::memcpy` in `sh_wait(2)` via parallel direct reads (`shelf_down_wait_direct`), revert no-gain wave 12 micro-tweaks, and widen `--L-hot` safe per-node margins (`5 and 10 GiB -> 3 and 6 GiB`).
- **Wave 14**: full-source audit covering attention overlap (`mv_launch(b2)`), `core` Phase 3 `K64` blocking, `mx_rows16_batch` alignment, `mlp2_x` `xc` double-buffering, and `mvR_f8_r8_lds128` register scale retention.
- **Wave 15**: fill the remaining `3.35 GB` free headroom on `node0` with `node0`-only overflow experts, eliminate P2P double writes inside `sh_swiglu_kernel`, remove small host allocations/zero-fills, parallelize `lm_head` postprocessing, and measure `shelf_lhot_overlap`.

Go/no-go gate: strict byte-identical logits (`66,708,480 B`, `cmp=IDENTICAL`, `mismatch=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs the previous wave's `W=1` baseline, plus same-day quiet ABBA (`gen=128`, `W=8`, `K=2`).

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, 384 routed experts, 6 active + 1 shared per token, dense FP8/Q8_0, routed MXFP4), temperature 0.
- Hardware: dual-socket xeon 8259CL (48 cores, 448 GiB DDR4), two tesla p40 GPUs (`sm_61`, ECC on).
- Build: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`, `warn_cpp=0`, `warn_nvcc=0`.
- Binary SHA-256 prefixes:
  - Wave 12 baseline `opt12`: `7a433e46b3e2`
  - Wave 13 `opt13`: `3e8ff4ccdc19` (`mlp2_x<16,3,true>`: `48 regs, 0 B stack, 0 B spill, occ=5`)
  - Wave 14 `opt14`: `47bfe7918d9e` (`mlp2_x<16,3,true>`: `48 regs, 0 B spill, smem=17664 B, occ=5`; `mvR_f8_r8_lds128<1 and 2>`: `64 regs, 0 B spill, occ=4`)
  - Wave 15 `opt15`: `4d1839d11fc9` (`sh_swiglu_kernel`: `24 regs, 0 B spill`; `mlp2_x<16,3,true>`: `48 regs, 0 B spill, occ=5`)
- Hygiene: exclusive lock, `gen=128`, `W=8`, `K=2`, `GX_SPLIT=0`.

## Measured results (ABBA & bandwidth)

| Wave | Input | Round ms (A -> B) | ms/tok (A -> B) | tok/s (A -> B) | Change | `p95` (ms) | vs prod |
|---|---|---:|---:|---:|---:|---|---:|
| 13 (4/4 clean) | `ja1 W=8` | 198.70 -> 191.69 | 24.85 -> 23.98 | 40.24 -> 41.71 | +3.65% | 213.19 -> 205.87 | +62.54% |
| 13 (clean slice)* | `code1 W=8` | 248.94 -> 242.72 | 31.12 -> 30.36 | 32.12 -> 32.94 | +2.55% | 279.02 (B) | +59.14% |
| 14 | `ja1 W=8` | 192.42 -> 185.69 | 24.07 -> 23.23 | 41.55 -> 43.05 | +3.62% | 197.88 to 199.16 (B) | +67.79% |
| 14 | `code1 W=8` | 244.51 -> 235.09 | 30.58 -> 29.40 | 32.71 -> 34.01 | +3.98% | 264.68 to 278.42 (B) | +64.31% |
| 15 (vs clean A2)* | `ja1 W=8` | 185.35 -> **179.39** | 23.17 -> **22.44** | 43.13 -> **44.57** | +3.32% | **191.83 to 192.01** (B) | **+73.68%** |
| 15 (vs A2)* | `code1 W=8` | 242.47 -> **227.83** | 30.31 -> **28.49** | 32.98 -> **35.10** | +6.43% | **257.27 to 257.35** (B) | **+69.55%** |

\* Notes:
- Wave 13 `code1`: full ABBA had background `vm_pgfault` bursts (`93K to 330K`) on `B` runs; clean comparison uses `opt12` clean mean (`248.94 ms`) vs `opt13 m3/6 r5` (`242.72 ms`, `35.5K`).
- Wave 14 `ja1`: `A1/B1/A2` `lean=clean`, `B2` `bg_seen_post`. Wave 14 `code1`: `B1/B2/A2` `lean=clean`, `A1` `bg_seen_post` (`-5.79 ms`, `-2.41%` vs clean `A2`).
- Wave 15 `ja1`: `B1/B2/A2` `lean=clean` (`B1=44.60` tokens/s, `179.23 ms`; `B2=44.53` tokens/s, `179.55 ms`); full 4-run mean `193.31 -> 179.39 ms` (`A1` had `bg_seen_post`).
- Wave 15 `code1`: `4/4` `lean=clean` (`B1=35.14 tok/s / 227.57 ms`, `B2=35.06 tok/s / 228.08 ms`); `A2` had slightly elevated `rtd=129.17 ms`, so pure net gain vs `step_b` is roughly `-8.2 ms`.

### Key implemented changes (all 0 bit-diff)

- **Wave 13**:
  - Reverted no-gain `sh_e2m1_pair_exact` -> `sh_e2m1_i8_exact` and neutral `core` Phase 3 `PV` `keys[j+4]` prefetch.
  - Added `shelf_down_wait_direct` removing `118.6 MB/rnd` single-threaded `std::memcpy` (`S_RCOMB` 24-thread parallel direct read): `ja1 w_dn 9.00 -> 3.93 ms` (`-3.81 ms` round), `code1 w_dn 4.73 -> 0.64 ms` (`-4.21 ms` round).
  - Expanded `--L-hot` safe margin `5 and 10 -> 3 and 6 GiB` (`experts 2703 -> 3072 to 3080`, `Swap=0B`, `kswapd=0`, `node0/1 free = 6.14 to 6.51 / 6.45 to 6.50 GB`): added `-3.20 ms` (`ja1`) / `-2.01 ms` (`code1`).
- **Wave 14**:
  - **CPU-1**: overlapped `mv_launch(b2)` with `kvr`/`kvh`/`skvh`/`ssch`/`compress_latent_exact`/`comp_norm`, batched `idx_k` `matvecT`, shared `rope_cache`, parallelized `q` `rope_rotate` (`ja1 -1.68 ms`, `code1 -1.22 ms`).
  - **CPU-2a**: `core` Phase 3 `K64` (`ov0 to ov3[4]`), removed `heads.assign(0)` at `j0==0`, used `_mm_div_ps` for `sc/den` (`ja1 core 18.84 -> 13.99 ms`, `-25.7%`; `code1 core 20.82 -> 14.67 ms`, `-29.5%`).
  - **CPU-2b**: aligned `mx_rows16_batch` `base + j*rb` and `_mm_setr_epi8` pack (`code1 rtd -0.30 ms`).
  - **GPU-1a v2**: `mlp2_x<16,3,true>` `xc` double-buffer (`17,664 B`, 5 blk/SM, `0 B spill`, barriers `3 -> 2`; `ja1 g_dn 46.87 -> 46.56 ms`, `code1 38.26 -> 38.13 ms`).
  - **GPU-2a**: `mvR_f8_r8_lds128<1 and 2>` register scale `s0/s1` + dual-issue `a0/a1` (`64 regs, 0 B spill, occ=4`; `ja1 q/o -0.06/-0.05 ms`, `code1 q -0.27 ms`).
- **Wave 15**:
  - **CPU-A1**: `node0`-only overflow filling remaining `3.35 GB` (`experts +170 to +185`, `on_target=100%`, `kswapd=0`, `majfault=0`; `ja1 rtd 77.34 -> 76.16 ms`, `-1.18 ms`; `code1 rtd 123.06 -> 121.27 ms`, `-1.79 ms`).
  - **GPU-A**: removed `f.dact` P2P double write in `sh_swiglu_kernel` and switched peer `cudaMemcpy2DAsync` to direct PULL (`24 regs, 0 B spill`).
  - **CPU-B**: `topk_desc_into`, `LayerProf::reset_keep_cap`, direct `ffn_out` write at `kk==0`, 1-pass `ids`, reused `journal`, and parallelized `lm_head` postprocessing (`argmax/fnv1a/isfinite`) -> unprofiled `diff` dropped `ja1 14.14 -> 7.64 ms` (`-6.50 ms`), `code1 14.03 -> 7.49 ms` (`-6.54 ms`).

### Socket balance & overlap diagnostic

- `imc_rd0` ratio climbed steadily: wave 13 `12.95% / 10.33%` -> wave 15 `14.56% / 11.63%` (`ja1 / code1`).
- **Wave 15 CPU-A2 diagnostic (`shelf_lhot_overlap`)**: measured `L-hot` entries duplicated in GPU `shelf` after prefill: **`ja1 577/1875 (30.77%)`**, **`code1 530/1875 (28.27%)`** -- roughly **`10.0 to 10.8 GB`** of `L-hot` overlaps GPU `shelf` (not rebuilt post-prefill here to honor cold-input rules; major wave 16 target).

## Quality & integrity

- All three waves (13, 14, 15) passed strict byte-identical `0 bit-diff` checks (`66,708,480 B` logits, `cmp=IDENTICAL`, `mismatch=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs the previous wave's `W=1` baseline.
- No approximation, quantization, pruning, or router change was introduced.

## Negative results & limits

1. **Wave 14 CPU-3 (`break -> continue` in `--L-hot`)**: rejected because `node1` filled first (`34.59 GB`, `2.98 MB` left) while `node0` still had `3.35 GB` free; only resolved in wave 15 via `node0`-only overflow.
2. **Wave 14 GPU-1b (`mlp2_x` inner loop flip + `ex_pack`)**: rejected due to `ptxas` `24 B` stack / `24 B` spill stores / `44 B` spill loads.
3. **Wave 14 GPU-2b (`gate_t8_lds128` `#pragma unroll 1`)**: reduced spill (`104 and 80 -> 40 and 24 B`) but regressed `rt` by `+0.62 ms` (`ja1`) / `+0.41 ms` (`code1`). Reverted.
4. **Wave 15 `--routed-share0 0.43 and 0.46`**: regressed `rtd` by `+0.91 and +8.29 ms` (`0.43`) and `+4.96 and +9.92 ms` (`0.46`) due to UPI crossings on `L-hot` misses. Kept default `0.40`.
5. **Interference & deployment limits**: wave 13 `code1` lacked a clean 4/4 ABBA due to background `vm_pgfault` bursts; none of waves 13 to 15 are deployed to production.

## Discussion

Waves 13 to 15 lifted exact `W=8` throughput from `40.26 -> 44.57 tok/s` (`ja1`, **`+73.68%`** vs production `25.66`) and `31.86 -> 35.10 tok/s` (`code1`, **`+69.55%`** vs production `20.70`) while staying strictly `0 bit-diff`. Two large opportunities remain:
1. **`shelf_lhot_overlap` (`28.27% to 30.77%`, ~`10.0 to 10.8 GB`)**: roughly one-third of CPU `L-hot` replicates experts already held in GPU `shelf`, leaving room to expand effective miss coverage without extra DRAM.
2. **Remaining core components (`ja1 B1 / code1 B1`)**: `routed` (`76.10 / 122.53 ms`), `attn` (`67.73 / 69.02 ms`, `q=22.91/23.39, c=14.63/14.52, o=28.18/29.29`), `shelf g_dn` (`46.55 / 38.10 ms`, `w_dn=4.02/0.63`), `router` (`13.39 / 13.68 ms`), and unprofiled `diff` (`7.51 to 7.70 ms`: `lg` zero-fill, `fnv1a`, `faults()`).

## Reproducibility

- Build flags: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`.
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` on `ja1`/`code1` x `W=1`/`W=8` against the previous wave's `W=1` baseline, then run quiet solo same-day ABBA (`gen=128`, `W=8`, `K=2`, `GX_SPLIT=0`, exclusive lock).
- Binary SHA-256 prefixes are listed in Fixed setup. Model weights are not distributed in this repository.
