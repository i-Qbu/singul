# Exact W=8 serving wave 7: GPU shelf kernel and P2P exchange (552B MoE)

Date: 2026-12-21. Status: isolated prototype pause checkpoint (wave 7 GPU gains verified with `0 bit-diff`; full-round ABBA wall time remains inconclusive due to background CPU contention and requires a quiet rerun later; not deployed to production).

## Hypothesis & goal

Following waves 3 to 6, `shelf_mx_kernel_c` on tesla p40 (`sm_61`) ran at roughly 34..45% of HBM read bandwidth and `shelf_fused_launch` exchanged buffers through pinned host memory. Wave 7 tested whether an ALU-exact E2M1 decode with 3-row tiling (`shelf_mx_kernel_mlp2<16, 3>`) and direct bidirectional GPU P2P exchange could cut GPU shelf latency while keeping strict `0 bit-diff` and 0 B extra memory.

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, dense FP8/Q8_0, routed MXFP4), temperature 0.
- Hardware: dual-socket xeon 8259CL, two tesla p40 GPUs (`sm_61`, `ROOF_HBM_READ = 248.9 GB/s` single-GPU microbench).
- Build: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`, `warn_cpp=0`, `warn_nvcc=0`, `0 B stack`, `0 B spill`.
- Binaries (SHA-256 prefixes): wave 6 baseline `opt6` `25d817965252`, wave 7 `opt7` `ea94f67f48de` (`gpu_shelf.inc` only, 173 lines changed).
- Microbench & ABBA: exclusive lock, initial `load1=0.97`, `gen=128`, `W=8`, `K=2`, `A=opt6`, `B=opt7`.

### Implemented changes (0 bit-diff, 0 B extra memory)

1. `sh_e2m1_i8_exact`: byte-perm + int8 sign-extend + `__int2float_rn` (code 8 maps to `+0.0f` exactly), eliminating shared-memory lookup bank conflicts (startup self-check enabled).
2. `shelf_mx_kernel_mlp2<16, 3>`: `rt=2, BC=16, R=3` row tile with `float4` input loads, `uint4` 3-row prefetch, 3-warp reduction (`57 regs, 0 B spill, smem=14,400 B, occ=4` in engine; `48 regs, occ=5` in microbench).
3. Direct bidirectional P2P `cudaMemcpy2DAsync(..., DeviceToDevice)` in `shelf_fused_launch` when `g_p2p=1`, removing pinned-host D2H/H2D bounce.

## Measured results (ABBA & bandwidth)

Single-GPU microbench (`ROOF_HBM_READ = 248.9 GB/s`): `BASE_c2_e8alu` `53.34 ms/rnd` (`148.0 GB/s`) -> `mlp_c2_BC16_R3_D2_f4x` **`37.95 ms/rnd` (`208.1 GB/s`, `83.6%` of roof)**.

Full-engine same-day ABBA (`gen=128`, `W=8`, `K=2`, `A=opt6`, `B=opt7`):

| Input | Metric | A1 | B1* | B2 | A2 | A mean | B mean | B2 - A2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ja1 W=8` | ms/rnd | 229.89 | 250.59 | 229.86 | 226.80 | 228.35 | 240.23 | +3.06 |
| `ja1 W=8` | tok/s | 34.77 | 31.90 | 34.78 | 35.25 | 35.01 | 33.34 | -0.47 |
| `ja1 W=8` | `g_dn` ms/rnd | 60.28 | **52.23** | **51.28** | 60.27 | 60.28 | **51.76 (-8.52)** | **-8.99 (-14.9%)** |
| `ja1 W=8` | `w_dn` ms/rnd | 9.86 | **7.59** | **7.87** | 10.10 | 9.98 | **7.73 (-2.25)** | **-2.23 (-22.1%)** |
| `code1 W=8` | ms/rnd | 285.26 | 300.88 | 290.00 | 288.00 | 286.63 | 295.44 | +2.00 |
| `code1 W=8` | tok/s | 28.03 | 26.57 | 27.57 | 27.76 | 27.90 | 27.07 | -0.19 |
| `code1 W=8` | `g_dn` ms/rnd | 49.02 | **42.13** | **42.20** | 48.93 | 48.98 | **42.17 (-6.81)** | **-6.73 (-13.8%)** |
| `code1 W=8` | `w_dn` ms/rnd | 4.72 | 4.64 | 4.52 | 4.75 | 4.74 | 4.58 (-0.16) | -0.23 (-4.8%) |

Note: `ja1` `w_dn` mean fell `-22.5%` (`9.98 -> 7.73 ms/rnd`, `B2-A2` `-22.1%`).

Per-layer GPU breakdown (`ja1 B2 vs A2`, 640 paired layers):
- `gpu_down_us`: mean **`-224.7 us/layer`**, **`640/640` layers (100%) faster**, total **`-8.99 ms/rnd`**.
- `gpu_bound` layers (`w_dn > 250 us`): `132` (`5.87 ms/rnd`) -> `84` (`3.16 ms/rnd`), `-48` layers (`-46.2%`).
- `wait_down_us` p90: `654.0 -> 381.1 us` (`-41.7%`).

## Quality & integrity

- Strict `0 bit-diff` verified against wave 6 `W=1` baseline (`66,708,480 B` logits, `cmp=IDENTICAL`, `mismatch=0`, `rt2=100%`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`).
- Startup `sh_alu_check_kernel` confirms exact bit equivalence for ALU E2M1 decode.

## Negative results & limits

1. **Inconclusive full-round ABBA wall time**: During `PART B`, background CPU activity (including a concurrent `lean` run) raised `load1` and slowed pure-CPU sections simultaneously by `+10..15%` (`ja1 B1: c_gu 56.25 -> 64.31 ms, a_c 16.04 -> 18.56 ms, mhc 3.42 -> 4.02 ms`; `code1 B1: c_gu 95.05 -> 102.80 ms, a_c 16.45 -> 17.78 ms`), while `gpu_wait_us` stayed flat (`36.3 -> 36.0 ms`). A quiet solo rerun of `opt6 vs opt7` is required before claiming end-to-end wall-time improvement.
2. **Register/occupancy gap**: Engine integration compiled `shelf_mx_kernel_mlp2` to `57 regs, occ=4` instead of the microbench's `48 regs, occ=5`.
3. **Not deployed**: Production serving binary remains unchanged; wave 7 is paused at this checkpoint.

## Discussion

Wave 7 shifts the remaining bottleneck decisively onto the CPU: `86.9..100%` of layers are now CPU-bound (`ja1`: `c_gu 56.3 + c_dn 28.2 = 84.5 ms/rnd`, `code1`: `c_gu 96.5 + c_dn 49.1 = 145.6 ms/rnd`), while the `cpu_bound` GPU floor sits near `138..139 us/layer` (`hy` D2H + `memcpy`). Therefore the next highest-leverage step (wave 8) is physical placement of hot experts into node0's free `32.85 GB` DRAM (currently `imc_rd0` is only `2.9%`), combined with a quiet rerun of `opt6 vs opt7` and tuning `shelf_mx_kernel_mlp2` to `48 regs, occ=5`.

## Reproducibility

- Build flags: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`.
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` against `opt6` `W=1` on `ja1`/`code1` x `W=1`/`W=8`, then rerun quiet solo same-day ABBA (`load1 < 4.0`, no background CPU jobs).
- Model weights are not distributed in this repository.
