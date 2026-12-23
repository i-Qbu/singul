# Exact W=8 serving waves 11 and 12: breaking 40 tok/s on ja1 (552B MoE)

Date: 2026-12-23. Status: isolated prototype runs (waves 11 and 12 complete, `0 bit-diff` exact, not deployed to production). Continues from `findings-2026-12-23b.md` (wave 10b).

## Hypothesis & goal

Following wave 10b (`ja1 37.92 tok/s`, `code1 30.89 tok/s`), we tested two lossless (`0 bit-diff`) waves:
- **Wave 11**: compress duplicate `xs` H2D transfers inside `shelf_fused_launch` (`compact_x`), apply 4-key blocking to `node1` attention `core` Phase 1 (QK), and isolate the source of `vm_pgfault` spikes (`32K..464K`).
- **Wave 12**: expand `--L-hot` safe per-node memory margins (`7 and 14 GiB -> 5 and 10 GiB`), hoist `xp[u]` in `mxL16_m` / `dot_mx16_batch`, and test `sh_e2m1_pair_exact` and `PV` key prefetching.

Go/no-go gate: byte-identical logits (`66,708,480 B`, `cmp=IDENTICAL`, `nonfinite=0`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs the previous wave's `W=1` baseline, plus same-day quiet ABBA (`gen=128`, `W=8`, `K=2`).

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, 384 routed experts, 6 active + 1 shared per token, dense FP8/Q8_0, routed MXFP4), temperature 0.
- Hardware: dual-socket xeon 8259CL (48 cores, 448 GiB DDR4), two tesla p40 GPUs (`sm_61`, ECC on).
- Build: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`, `warn_cpp=0`, `warn_nvcc=0`.
- Binary SHA-256 prefixes:
  - Wave 10b baseline `opt10b`: `0ee981849d5b`
  - Wave 11 `opt11`: `a33629c779e0` (`shelf_mx_kernel_mlp2_x<16,3,true>`: `48 regs, 0 B stack, 0 B spill, occ=5`)
  - Wave 12 `opt12`: `7a433e46b3e2` (`shelf_mx_kernel_mlp2_x<16,3,true>`: `48 regs, 0 B stack, 0 B spill, cmem[2]=16 B, occ=5`)
- Hygiene: exclusive lock, `load1 < 4.0` (wave 11 start `3.74`, wave 12 start `3.85`), GPU0/1 `0%`, `gen=128`, `W=8`, `K=2`, `--L-hot hot-skip1875.txt`, `GX_SPLIT=0`.

## Measured results (ABBA & bandwidth)

| Wave | Input | Round ms (A -> B) | ms/tok (A -> B) | tok/s (A -> B) | Change | `p95` (A -> B) | vs prod |
|---|---|---:|---:|---:|---:|---:|---:|
| 11 (8/8 clean) | `ja1 W=8` | 207.38 -> 200.47 | 25.94 -> 25.07 | 38.55 -> 39.88 | +3.45% | 223.15 -> 221.53 | +55.43% |
| 11 (8/8 clean) | `code1 W=8` | 260.25 -> 251.91 | 32.55 -> 31.50 | 30.73 -> **31.74** | +3.31% | 289.75 -> 281.94 | +53.35% |
| 12 (4/4 clean) | `ja1 W=8` | 201.47 -> **198.58** | 25.20 -> **24.84** | 39.69 -> **40.26** | +1.44% | 217.20 -> **212.98** | **+56.90%** |
| 12 (full mean)* | `code1 W=8` | 252.93 -> 253.64 | 31.64 -> 31.72 | 31.62 -> 31.53 | -0.28% | -- | +52.32% |
| 12 (clean A1 vs B2)* | `code1 W=8` | 251.05 -> **250.97** | 31.40 -> **31.39** | 31.85 -> **31.86** | +0.03% | 281.28 -> **280.42** | +53.91% |

\* Wave 12 `ja1` broke the `40 tok/s` and sub-`200 ms/rnd` barrier (`B1=40.41 / B2=40.11 tok/s`, `197.84 / 199.32 ms/rnd`). For wave 12 `code1`, `B1` (`256.31 ms`) and `A2` (`254.82 ms`) experienced background `bg_seen_post` interference; clean-vs-clean (`A1` vs `B2`) lowered `c_gu+c_dn` from `117.53 -> 115.51 ms` (`-2.02 ms`) and `routed` from `133.99 -> 132.20 ms` (`-1.79 ms`).

### Wave 11 details (adopted vs rejected)

- **Adopted -- `compact_x`**: reused `a.slots` (`0 B` extra `ShArgs`), shrinking H2D and `memcpy` from `58 -> 13 MB/rnd` (1/4.5x). Cut `g_dn` by `-3.69 ms` (`ja1 50.54 -> 46.85`) and `-2.51 ms` (`code1 40.76 -> 38.25`), and `routed` by `-5.76 ms` (`ja1`) / `-5.25 ms` (`code1`).
- **Adopted -- `node1` `core` Phase 1 (QK) 4-key blocking**: cut `q` loads by 4x with exact summation order. Reduced `sub_a_core_us` by `-1.53 ms` (`ja1 20.47 -> 18.94`) and `-2.71 ms` (`code1 22.84 -> 20.13`).
- **Host-wide `vm_pgfault` root cause confirmed**: spikes of `32K..464K` came from system-wide background bursts (`lean`, `lake`, `looper`, `git`), not `engine_gs`. Adding `looper` to `wait_no_lean` stabilized Part B mostly to `28K..50K` (`code1 B2` hit `82K`).
- **Rejected**: `mlp4` / `mlp8` (`ja1 g_dn 51.3 -> 61.7 / 72.8 ms`), `mlp4_2x2` (`50.4 -> 60.2 ms`, +39..+55% block count), and `mlp2_x<16,4>` (`64 regs, occ=4`, `ja1 g_dn 47.03 -> 47.88 ms`).

### Wave 12 details (adopted vs no-gain)

- **Adopted -- `L-hot` safe margin expansion (`7 and 14 GiB -> 5 and 10 GiB`)**: increased placed hot experts from `2,313 -> 2,705`, raising `imc_rd0` share from `10.7% -> 11.7%` (`ja1`) and `8.4% -> 9.5%` (`code1`) while keeping safe free memory (`node0=9.18 to 9.30 GB`, `node1=10.77 to 10.79 GB`). Lowered `c_gu+c_dn` by `-2.14 ms` (`ja1`) and `-2.02 ms` (`code1` clean).
- **Adopted -- `mxL16_m` / `dot_mx16_batch` `xp[u]` hoist**: contributed to the `c_gu+c_dn` reduction with `0 bit-diff`.
- **No gain (revert candidate) -- `sh_e2m1_pair_exact`**: shrank `cmem[2]` from `32 -> 16 B`, but `g_dn` drifted `46.87 -> 46.95 ms` (`+0.08`, `ja1`) and `38.28 -> 38.48 ms` (`+0.20`, `code1`).
- **Neutral -- `PV` `keys[j+4]` prefetch**: `sub_a_core_us` moved `-0.76 ms` (`ja1 19.71 -> 18.95`) and `+0.25 ms` (`code1 20.05 -> 20.30`).

## Quality & integrity

- Both wave 11 and wave 12 passed strict `0 bit-diff` verification (`66,708,480 B` logits, `cmp=IDENTICAL`, `nonfinite=0`, `mismatch=0`) on all four conditions (`ja1`/`code1` x `W=1`/`W=8`).
- Part B (8 runs per wave) matched exact `chain_fnv` hashes (`ja1=5d38156f89574477`, `code1=b802332a55d0f9f6`).
- Wave 12 passed exhaustive 256-byte validation of `sh_e2m1_pair_exact`.

## Negative results & limits

1. **Wave 11 rejected kernels**: `mlp4`, `mlp8`, `mlp4_2x2`, and `mlp2_x<16,4>` all regressed `g_dn` due to idle threads, ALU pressure, block-count inflation, or occupancy drop.
2. **Wave 12 `code1` background interference**: `B1` (`256.31 ms`) and `A2` (`254.82 ms`) saw `bg_seen_post` events, leaving the full `code1` mean slightly above baseline (`+0.70 ms`) even though clean-vs-clean improved.
3. **Wave 12 `sh_e2m1_pair_exact` no gain**: serial `LOP3+IADD` dependency prevented speedup; candidate for revert.
4. **Not deployed**: production serving binary remains unchanged.

## Discussion

Waves 11 and 12 pushed exact `W=8` `ja1` serving past **`40 tok/s` (`198.58 ms/rnd`, `+56.90%` vs production)** and `code1` to **`31.74 tok/s`** (quiet wave 11 mean) / **`31.86 tok/s`** (clean wave 12 `B2`). Three bottlenecks remain for subsequent waves:
1. **CPU `routed` and `L-hot` (`c_gu+c_dn`: `ja1 63.7 ms`, `code1 115.5 ms`)**: `imc_rd0` is still only `11.7% / 9.5%`. Further `L-hot` expansion (`4 and 8 GiB` reached `code1 250.83 ms`, `31.88 tok/s` in pre-sweeps) retains headroom.
2. **`shelf g_dn` (`47.0 ms / 38.4 ms`, `w_dn=9.1 ms / 4.7 ms`)**: isolated decode micro-tweaks (`sh_e2m1_pair_exact`) stalled; tile redesign or `sh_swiglu` / P2P overlap is needed.
3. **`attn` (`q=22.7, c=18.9..20.1, o=28.1..29.3 ms`)**: GPU execution inside `q+o` (`gk ~44.8 ms` total) and `node1` `core` Phase 2 (scalar `std::exp`) remain the primary targets.

## Reproducibility

- Build flags: `nvcc -O3 -arch=sm_61 -fmad=false`, `g++ -O3 -march=native`.
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` on `ja1`/`code1` x `W=1`/`W=8` against the previous wave's `W=1` baseline, then run quiet solo same-day ABBA (`gen=128`, `W=8`, `K=2`, `--L-hot hot-skip1875.txt`, `GX_SPLIT=0`, exclusive lock, `load1 < 4.0`).
- Binary SHA-256 prefixes are listed in Fixed setup. Model weights are not distributed in this repository.
