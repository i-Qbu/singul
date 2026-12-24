# Exact W=8 serving wave 20: 51.59 tok/s (2.01x) on ja1 and 40.34 tok/s on code1 (552B MoE)

Date: 2026-12-24. Status: isolated prototype run (wave 20 complete, `0 bit-diff` exact, not deployed to production). Continues from `findings-2026-12-24b.md` (wave 19).

## Hypothesis & goal

After wave 19 reached `49.47 tok/s` (`ja1`) and `38.88 tok/s` (`code1`), `gpu_exact` still spent roughly `10 to 11 ms/rnd` in CPU `memcpy` to staging buffers (`d.hx`). Wave 20 tested whether moving the four hot input buffers (`heads`, `qr`, `normed`, `sh_act`) onto independent `2 MB HugePage node1 mmap + cudaHostRegisterPortable` allocations (`PinF32Buf`) with direct 1D/2D H2D DMA (`GX_ZERO_COPY=2`) would eliminate those CPU copies while preserving strict `0 bit-diff` parity and zero page-fault regression.

Go/no-go gate: strict byte-identical logits (`66,708,480 B`, `cmp=IDENTICAL`, `nonfinite=0`, `mismatch=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs wave 19 `W=1`, plus same-day quiet ABBA (`gen=128`, `W=8`, `K=2`).

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, 384 routed experts, 6 active + 1 shared per token, dense FP8/Q8_0, routed MXFP4), temperature 0, strict cold input (`0%` cache).
- Hardware: dual-socket xeon 8259CL (48 cores, 448 GiB DDR4), two tesla p40 GPUs (`sm_61`, ECC on).
- Build: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`, `warn_cpp=0`, `warn_nvcc=0`, `mlp2_x` `48 regs / 0 B spill / occ=5`, `mvR_f8_r8_lds128` `64 regs / 0 B spill`.
- Binary SHA-256 prefixes: wave 19 baseline `opt19` `2bf6e421398a`, wave 20 `opt20` `bfc27dbdc6f9`.
- Diff scope: `gpu_exact.cu` + `gpu_exact.h` (`131` lines) and `engine_gs.cpp` (`247` lines); `gpu_shelf.inc`, `gpu_gate.inc`, and `shelf_state.inc` unchanged from wave 19.
- Hygiene: exclusive lock, `load1=1.32 (< 4.0)` at start, `vm_pgscan_kswapd=0`, `node0_free_after=3.78 to 3.97 GB`, `node1_free_after=10.93 to 11.10 GB`, `vm_pgfault=28K to 41K`, `vm_pgmajfault=0` (`1` on `ja1 B1`), `gen=128`, `W=8`, `K=2`, `L-hot=4000`.

## Measured results (ABBA & bandwidth)

Same-day ABBA (`A=opt19`, `B=opt20`, `gen=128`, `W=8`, `K=2`, `L-hot=4000`):

| Input | A1 / A2 (ms/rnd) | B1 / B2 (ms/rnd) | B mean (ms/rnd) | B mean (ms/tok) | B mean (tok/s) | `p95` (A -> B, ms) | vs prod |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ja1 W=8` | 161.27 / 161.99 | **154.88 / 155.04*** | **154.96** | **19.39** | **51.59** | 171.85 -> **165.81** | **+101.04% (2.01x)** |
| `code1 W=8` (4/4 clean) | 203.71 / 203.88 | **197.62 / 198.81** | **198.22** | **24.79** | **40.34** | 231.77 -> **224.98** | **+94.86%** |

\* `ja1 B2` saw `bg_seen_post` after completion, but stayed within `0.157 ms/rnd` of clean `B1` (`154.879 ms`, `51.613` tokens/s). Production baselines from 2026-12-19: `ja1 25.66` and `code1 20.70` tokens/s.

### Stage breakdown (A mean -> B mean, ms/rnd)

- `ja1`: `gl 12.89 -> 7.92 (-4.97)`, `gw 37.06 -> 36.25 (-0.81)`, `bw 88.32 -> 82.52 (-5.80)`, `at 63.03 -> 58.23 (-4.80)` (`q 21.30 -> 20.23`, `c 14.71 -> 14.42`, `o 25.07 -> 21.68 (-3.39)`), `rt 10.25 -> 9.60 (-0.65)`, `rd 71.01 -> 70.01 (-1.00)`, `g_dn 45.47 -> 45.11`, `w_dn 2.51 -> 2.44`, `lm 3.46 -> 3.48`, `rd0 16.2%`.
- `code1`: `gl 13.49 -> 7.86 (-5.63)`, `gw 36.95 -> 36.20 (-0.75)`, `bw 101.33 -> 95.67 (-5.66)`, `at 63.71 -> 59.26 (-4.45)` (`q 21.54 -> 20.40`, `c 15.05 -> 15.06`, `o 25.16 -> 21.75 (-3.41)`), `rt 10.23 -> 9.60 (-0.63)`, `rd 112.78 -> 112.54 (-0.24)`, `g_dn 38.50 -> 37.87`, `w_dn 0.76 -> 0.74`, `lm 3.48 -> 3.49`, `rd0 12.6% -> 12.7%`.

### Zero-copy buffer ablation (`zc3`, `ja1`, ms/rnd)

Individual `PinF32Buf` toggles against `opt19` (`161.63 ms`):
- `qr` only: `161.58 ms`
- `normed` only: `160.17 ms`
- `sh_act` only: `161.06 ms`
- `heads` only: `158.27 ms`
- **All 4 (`zc3`, adopted)**: **`154.96 ms` (`-6.67 ms`, `-4.13%`)**; `code1` **`-5.58 ms` (`-2.74%`)**.

Fix for multi-buffer registration crash: the earlier dynamic `std::vector<PinRange>` caused `corrupted double-linked list (exit 134)` on reallocation during multiple `cudaHostRegister` calls. Replacing it with a fixed array `g_pin_ranges[64]` guarded by `std::mutex` resolved it cleanly (`RC=0`).

## Quality & integrity

- All four conditions (`ja1`/`code1` x `W=1`/`W=8`) matched wave 19 `W=1` byte-for-byte (`66,708,480 B` logits, `cmp=IDENTICAL`).
- Part B (8 runs) matched exact `chain_fnv` hashes (`ja1=5d38156f89574477`, `code1=b802332a55d0f9f6`, `nonfinite=0`, `mismatch=0`).
- Cold-input (`0%` cache) policy strictly preserved.

## Negative results & limits

1. **`GX_NT_COPY=1` (AVX2 non-temporal stores) rejected**: regressed `ja1` from `161.55 -> 165.21 ms` (`gl +3.23 ms`) due to bypassing L3 PCIe DMA snoop coherence.
2. **Direct `std::vector` `cudaHostRegister` rejected**: regressed `c` by `+1.52 ms` (4 KB paging) and aborted at exit.
3. **`--L-hot-max` expansion not needed**: `hot-skip1875.txt` has `13,485` lines, but `node0`'s `3.0 GB` safety margin binds before `max=4000` (`max=4000`: `ja1 3,971` experts / `165.71 ms`, `code1 3,997` / `210.30 ms` vs `max=10000`: `ja1 3,806` / `168.87 ms`, `code1 3,939` / `216.47 ms`). Kept unchanged.
4. **Not deployed**: production serving binary remains unchanged.

## Discussion

Wave 20 marks two major exact (`0 bit-diff`) serving milestones on the frozen 552B MoE model: **`ja1 W=8` crossed `51.59 tok/s` (`+101.04% = 2.01x` vs production `25.66 tok/s`)**, and **`code1 W=8` broke both `40 tok/s` and `200 ms/rnd` (`40.34 tok/s`, `198.22 ms/rnd`, `+94.86%` vs production `20.70 tok/s`)**. Using `2 MB HugePage node1 mmap + cudaHostRegisterPortable` avoided both the 4 KB paging penalty and CPU staging `memcpy`, cutting `gl` by roughly `5.0 to 5.6 ms/rnd` and `attn o` by `3.4 ms/rnd`.

Top three remaining bottlenecks:
1. **`routed` CPU (`ja1 70.01 ms`: `c_gu 42.22 + c_dn 20.78`; `code1 112.54 ms`: `c_gu 71.79 + c_dn 35.33`)**: `imc_rd0` remains `16.2% / 12.7%` (still `node1`-skewed).
2. **`attn` (`ja1 58.23 ms` / `code1 59.26 ms`: `q=20.23 to 20.40, c=14.42 to 15.06, o=21.68 to 21.75`)**: remaining `gl=7.9 ms` (`hid` pinning and `cudaMemcpyAsync` launch overhead), `gw=36.2 ms`, and `core P1`.
3. **`shelf g_dn` (`ja1 45.11 ms, w_dn=2.44 ms` / `code1 37.87 ms, w_dn=0.74 ms`)**: dual-P40 bandwidth ceiling and hiding `ja1 w_dn`.

## Reproducibility

- Build flags: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`.
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` on `ja1`/`code1` x `W=1`/`W=8` against `opt19` `W=1`, then run quiet solo same-day ABBA (`gen=128`, `W=8`, `K=2`, `L-hot=4000`, exclusive lock, `load1 < 4.0`).
- Binary SHA-256 prefixes are listed in Fixed setup. Model weights are not distributed in this repository.
