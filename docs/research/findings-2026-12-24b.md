# Exact W=8 serving wave 19: 49.47 tok/s on ja1 and 38.88 tok/s on code1 (552B MoE)

Date: 2026-12-24. Status: isolated prototype run (wave 19 complete, `0 bit-diff` exact, not deployed to production). Continues from `findings-2026-12-24.md` (wave 18).

## Hypothesis & goal

Diagnostics (`EXDIAG2`, `n=3,312`) showed two large host-side overheads inside `gpu_exact.cu`: serial `launch_core` `memcpy` (`mc0=218.75 ms` for `833.5 MB` at `3.8 GB/s`, `mc1=143.74 ms` at `5.8 GB/s`), and a `cudaSetDevice` spin inside `wait()` (`262.94 ms`). Wave 19 tested a symmetric `23+1` / `23+1` core layout with a dedicated hybrid-spin GPU0 worker (`cpu 23`, `node0`), parallel GPU0/GPU1 launches for `launch_core` and `launch_chain`, and `cudaEventQuery` inside `wait()`.

Go/no-go gate: strict byte-identical logits (`66,708,480 B`, `cmp=IDENTICAL`, `mismatch=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs wave 18 `W=1`, plus same-day quiet ABBA (`gen=128`, `W=8`, `K=2`).

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, 384 routed experts, 6 active + 1 shared per token, dense FP8/Q8_0, routed MXFP4), temperature 0, strict cold input (`0%` cache).
- Hardware: dual-socket xeon 8259CL (48 cores, 448 GiB DDR4), two tesla p40 GPUs (`sm_61`, ECC on).
- Build: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`, `warn_cpp=0`, `warn_nvcc=0`, `0 B spill` on `mlp2` and `mvR`.
- Binary SHA-256 prefixes: wave 18 baseline `opt18` `55b0a9558078`, wave 19 `opt19` `2bf6e421398a`.
- Diff scope: `gpu_exact.cu` (`494` lines) and `engine_gs.cpp` (`24` lines); `gpu_shelf.inc`, `gpu_gate.inc`, and `shelf_state.inc` unchanged from wave 18.
- Hygiene: exclusive lock, `load1=2.84 (< 4.0)` at start, `8/8` runs `lean=clean`, `Swap=0B` (`node0_free_after>=3.47 GB`, `node1_free_after>=10.82 GB`), `gen=128`, `W=8`, `K=2`, both `A` and `B` at `L-hot=4000` experts.

## Measured results (ABBA & bandwidth)

Same-day quiet ABBA (`A=opt18`, `B=opt19`, `gen=128`, `W=8`, `K=2`, `8/8 lean=clean`, both at `L-hot=4000`):

| Input | A1 / A2 (ms/rnd) | B1 / B2 (ms/rnd) | B mean (ms/rnd) | B mean (ms/tok) | B mean (tok/s) | `p95` (A -> B, ms) | vs prod |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ja1 W=8` | 167.22 / 166.88 | **161.39 / 161.77** | **161.58** | **20.21** | **49.47** | 179.27 -> **172.39** | **+92.80%** |
| `code1 W=8` | 210.57 / 208.89 | **205.26 / 206.03*** | **205.65** | **25.72** | **38.88** | 238.19 -> **237.64** | **+87.82%** |

\* `code1 B1/B2` had elevated `vm_pgfault=85.7K / 74.1K` yet still beat `A` decisively; the low-fault `gx2` single run measured `204.26 ms/rnd`. Production baselines from 2026-12-19: `ja1 25.66` and `code1 20.70` tokens/s.

### Stage breakdown (A -> B mean, ms/rnd)

- `ja1`: `gl 18.94 -> 13.01 (-5.93)`, `bw 94.01 -> 88.34`, `at 67.71 -> 63.05` (`q 22.49 -> 21.42`, `c 14.57 -> 14.81`, `o 28.65 -> 24.90`), `rt 10.52 -> 10.31`, `rtd 71.30 -> 70.84`.
- `code1`: `gl 20.70 -> 13.40 (-7.30)`, `bw 107.79 -> 102.23`, `at 68.92 -> 64.02` (`q 22.80 -> 21.63`, `c 14.75 -> 15.02`, `o 29.29 -> 25.39`), `rt 10.49 -> 10.23`, `rtd 113.11 -> 114.31`.

### Worker pinning ablation (`gx1b`, `ja1 / code1` ms/rnd)

- `ev_only`: `166.11 / 211.23`
- `pin47`: `166.16 / 211.31`
- `unpin`: `162.26 / 207.90` (`c +1.5 to +1.9 ms`)
- `pin23` (overlapping `SpinPool`): `725.68 / 730.82`
- **`sym23_23` (adopted: `24-46,0-22` + `exw=23`)**: **`161.66 / 204.86`**

Auto-excluding `cpu 23` from `SpinPool` when `gpu_mode==dense` preserves the existing `--cpus 24-46,0-23` CLI invocation as a symmetric `23+1 (node0) / 23+1 (node1)` drop-in (`cpu 23` dedicated to GPU0, `cpu 47` dedicated to shelf).

### Bandwidth telemetry

- `node1` IMC during `routed` CPU work is near saturation at ~`89 to 92 GB/s`; `imc_rd0 = 16.3%` (`ja1`) / `12.8%` (`code1`).
- Dual-P40 effective bandwidth on `shelf g_dn` remains ~`236 GB/s` (**42 to 44%** of peak).

## Quality & integrity

- All four conditions (`ja1`/`code1` x `W=1`/`W=8`) matched wave 18 `W=1` byte-for-byte (`66,708,480 B` logits, `cmp=IDENTICAL`, `mismatch=0`).
- Cold-input (`0%` cache) policy strictly preserved.

## Negative results & limits

1. **`W19_MISS_S0` + `W19_N0_ALL` split tuning rejected**: `W19BAL` confirmed default `0.40` is already balanced (`n0 - n1 = +6.0 us` on `ja1`, `+4.0 us` on `code1`). At `0.45+`, `node0` UPI saturated (`158 to 797 us`); at `0.30`, `c_tot` regressed `+10.6 to +13.9 ms`.
2. **`mv1` (`mvR_f8_r8_lds128` single-chunk double buffer) rejected**: cut `q` by `-0.36 / -0.16 ms` but regressed `o` by `+1.94 / +1.98 ms` with `warn_nvcc=2`.
3. **`c1` (`core` Phase 1 `keys[j+4 to j+7]` `_MM_HINT_T1` prefetch) rejected**: neutral to slight regression (`c +0.19 / +0.04 ms`).
4. **Limits**: `code1 B1/B2` saw minor `vm_pgfault` bursts (`85.7K / 74.1K`), and production serving binary remains unchanged.

## Discussion

Wave 19 removed the serial `launch_core` and `cudaSetDevice` spin bottlenecks, pushing exact `W=8` throughput to **`49.47 tok/s`** (`ja1`, **`+92.80%`** vs prod `25.66`) and **`38.88 tok/s`** (`code1`, **`+87.82%`** vs prod `20.70`) with `0 bit-diff`. Notably, the symmetric `23+1 / 23+1` topology required auto-excluding `cpu 23` from `SpinPool` to avoid the catastrophic contention seen in `pin23` (`725 ms`).

Top three remaining bottlenecks for wave 20:
1. **`gpu_exact` remaining `gl = 13.0 to 13.4 ms/rnd`**: single-thread `memcpy` throughput remains low (`3.8 to 5.8 GB/s`), leaving ~`10 to 11 ms/rnd` in `memcpy`. Async `memcpy`, pinned `x` buffers, or parallel copy inside `q` (`21.4 to 21.6 ms`) and `o` (`24.9 to 25.4 ms`) are the primary targets.
2. **`hot-skip1875.txt` hit the 4,000-line ceiling**: `node1` still has `10.8 GB` free and `node0` starts with `32.3 GB` free, so extending the ranking list unlocks additional `L-hot` capacity.
3. **`shelf g_dn` (`ja1 45.4 ms, w_dn=2.50 ms` / `code1 37.9 ms, w_dn=0.77 ms`)**: dual-P40 bandwidth remains ~`236 GB/s` (42 to 44% of peak).

## Reproducibility

- Build flags: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`.
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` on `ja1`/`code1` x `W=1`/`W=8` against `opt18` `W=1`, then run quiet solo same-day ABBA (`gen=128`, `W=8`, `K=2`, exclusive lock, `load1 < 4.0`).
- Binary SHA-256 prefixes are listed in Fixed setup. Model weights are not distributed in this repository.
