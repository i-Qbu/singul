# Exact W=8 serving wave 10b: CPU bubble elimination and refactoring (552B MoE)

Date: 2026-12-23. Status: isolated prototype run (wave 10b complete, `0 bit-diff` exact, not deployed to production). Continues from `findings-2026-12-23.md` (waves 7-quiet to 10a).

## Hypothesis & goal

After wave 10a reached `37.82 tok/s` (`ja1`) and `30.45 tok/s` (`code1`), we tested four CPU-side lossless (`0 bit-diff`) bubble removals on top of `opt10a`: splitting `SpinPool` per NUMA node, replacing `vgatherdps` with an exact bit-op `e8m0_half_ps`, eliminating per-layer scratch zero-fills/allocations/`FwdResult` copies, and setting `attention()` `BOTH_NODES=false` to avoid cross-socket UPI snoop on `heads`.

Go/no-go gate: strict byte-identical logits (`66,708,480 B`, `cmp=IDENTICAL`) across all four conditions (`ja1`/`code1` x `W=1`/`W=8`) vs wave 10a `W=1`, plus same-day quiet ABBA (`gen=128`, `W=8`, `K=2`).

## Fixed setup

- Model: frozen 552B sparse MoE (40 layers, 384 routed experts, 6 active + 1 shared per token, dense FP8/Q8_0, routed MXFP4), temperature 0.
- Hardware: dual-socket xeon 8259CL (48 cores, 448 GiB DDR4), two tesla p40 GPUs (`sm_61`, ECC on, `346 GB/s` peak per GPU).
- Build: `g++ -std=c++20 -O3 -march=native -Wall -Wextra`, `warn_cpp=0`; `gpu_exact.o` unchanged from wave 10a.
- Binaries (SHA-256 prefixes): wave 10a baseline `opt10a` `f604edd3796c`, wave 10b `opt10b` `0ee981849d5b` (`462` CPU lines changed).
- Hygiene: exclusive lock, `load1=3.79 (< 4.0)`, GPU0/1 `0%`, `8/8` runs `lean=clean`, `gen=128`, `W=8`, `K=2`, `--L-hot hot-skip1875.txt`, `GX_SPLIT=0`.
- `layoutL_hot`: `experts=2277..2301/15360`, `on_target=100%`, `node0_free_after=11.63..12.19 GB`, `node1_free_after=15.03..15.12 GB`, `decode_hit_pct=59.97% (ja1) / 45.36% (code1)`.

## Measured results (ABBA & bandwidth)

Same-day quiet ABBA (`A=opt10a`, `B=opt10b`, `gen=128`, `W=8`, `K=2`, `8/8 lean=clean`):

| Input | Metric | A1 | A2 | B1 | B2 | A mean | B mean | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `ja1 W=8` | ms/rnd | 211.27 | 211.43 | **207.55** | 214.23* | 211.35 | **210.89** | `-0.46 ms` (`-0.22%`); quiet `B1`: `-3.80 ms` (`-1.80%`), `r1=194.7 ms` (`41.09 tok/s`) |
| `ja1 W=8` | ms/tok | 26.43 | 26.45 | **25.96** | 26.79* | 26.44 | **26.38** | quiet `B1`: `26.44 -> 25.96 ms/tok` |
| `ja1 W=8` | tok/s | 37.84 | 37.81 | **38.52** | 37.32* | 37.82 | **37.92** | `+47.79%` vs prod `25.66`; quiet `B1`: `+50.13%` vs prod |
| `code1 W=8` | ms/rnd | 262.30 | 277.39* | 259.56 | **258.19** | 269.85 | **258.88** | `-10.97 ms` (`-4.07%`); vs quiet `A1`: `-3.43 ms` (`-1.31%`) |
| `code1 W=8` | ms/tok | 32.81 | 34.70* | 32.46 | **32.29** | 33.76 | **32.38** | `p95`: `290.76 -> 288.89 ms` |
| `code1 W=8` | tok/s | 30.48 | 28.82* | 30.81 | **30.97** | 29.65 | **30.89** | `+49.22%` vs prod `20.70` |

\* `ja1 B2` hit a process-wide `vm_pgfault=150,180` spike (~4.5x normal; `B1=33K`, `A1=32K`, `A2=41K`). `code1 A2` hit `vm_pgfault=98K` (`A1=29K`, `B1=40K`, `B2=37K`).

### Accepted vs kept items (isolated ablations)

1. **Accepted -- `SpinPool` `node0` / `node1` split**: reversed-order check improved `211.91 -> 210.60 ms` (`-1.32 ms`), `mhc -0.33..-0.59 ms`, `nrm -0.20 ms` (`futex=0` kept).
2. **Accepted -- MXFP4 `e8m0_half_ps` bit-op replacing `vgatherdps`**: exhaustive `0..255` bit-exact (`bad=0`, covering subnormals `e=0,1`); `c_gu+c_dn` dropped `ja1 66.25 -> 65.42 ms`, `code1 125.55 -> 119.77 ms` (final ABBA `-0.61` / `-0.89 ms`).
3. **Accepted -- per-layer scratch zero-fill, heap-alloc, and `FwdResult` copy removal**: `attention()` `.assign(0) -> .resize` cut `sub_a_q_us` by `-2.0 ms` (`ja1 26.44 -> 24.35`, `code1 27.01 -> 25.00`). Reusing `step_logits` regressed `lm_head` by `+0.34 ms` (`3.50 -> 3.84 ms`) on all 6 checks, so `std::vector<float> lg` was reverted (`3.49..3.53 ms`).
4. **Accepted -- `attention()` `BOTH_NODES=false`**: removed cross-socket `node0` UPI snoop on `heads`; `q` dropped `-1.8..-2.1 ms` and `o` dropped `-2.8..-3.3 ms` against `c +4.0..+5.3 ms`, giving net `attn` gains (`ja1 76.53 -> 74.14 ms`, `-2.39 ms`; `code1 79.08 -> 77.67 ms`, `-1.41 ms`).
5. **Kept default (`fmix_at=1`)**: sweep measured `1: 217.41 ms` (`hide_forced=0, gw=35.22`), `4: 215.96 ms` (`hide_forced=240, gw=41.45`), `0: 218.51 ms` (`mhc=10.27`). Already hidden behind `mv_wait(1)` under `gate_fused`, so no code change.

### Bandwidth telemetry

- GPU timer profile (`opt10b`, `--gpu-timers 1`, `ja1 W=8`, `gen=128`): `batch_wall=105.83 ms/rnd`, `gk=44.76 ms/rnd` over `gpu_weight_bytes=8.50 GB` -> **`190.0 GB/s` total** (`95.0 GB/s` per GPU = **27.5%** of `346 GB/s` peak).
- CPU `imc_rd0`: `10.9%` (`ja1`) / `8.3%` (`code1`).

## Quality & integrity

- All four conditions (`ja1`/`code1` x `W=1`/`W=8`) matched wave 10a `W=1` byte-for-byte (`66,708,480 B` logits, `cmp=IDENTICAL`, `nonfinite=0`, `mismatch=0`).
- Part B (8 runs) matched exact `chain_fnv` (`ja1=5d38156f89574477`, `code1=b802332a55d0f9f6`).
- Exhaustive `e8m0_half_ps` check over `0..255` passed with `bad=0`.

## Negative results & limits

1. **`ja1 B2` and `code1 A2` page-fault spikes**: `vm_pgfault=150,180` (`ja1 B2`, `214.23 ms`) and `98K` (`code1 A2`, `277.39 ms`) skewed means and `p95` (`minflt` stayed `~31K` in both `B1` and `B2`).
2. **`step_logits` vector reuse reverted**: regressed `lm_head` by `+0.34 ms` (`3.50 -> 3.84 ms`) across all 6 checks.
3. **`fmix_at=4` not adopted**: shifted `gw` up by `+6.2 ms` (`35.22 -> 41.45 ms`) with `hide_forced=240`.
4. **Not deployed**: production serving binary remains unchanged.

## Discussion

Wave 10b cleanly characterizes the top three remaining bottlenecks (`opt10b`, `ja1 W=8`, `gen=128`):
1. **GPU bandwidth and batch boundaries**: `batch_wall=105.83 ms/rnd` vs `gk=44.76 ms/rnd` leaves **`+61.07 ms/rnd`** in batch boundaries, H2D/D2H, sync, and `mhc_hide` across `223 batches/rnd` (`launch=22.62 ms`, `wait=36.92 ms`), while total GPU bandwidth is only `190.0 GB/s` (**27.5%** peak). `shelf g_dn` remains `50.5 ms` (`ja1`) / `40.8 ms` (`code1`).
2. **Timer wait and page-fault spikes**: `v5a2 win_wait_us=20.18 ms` (`win_timeouts=8/14`) and `vm_pgfault` spikes (`32K..150K`) drive run-to-run jitter and `p95` variance.
3. **CPU `routed` and `node1` `core`**: `c_gu+c_dn` remains `65.2 ms` (`ja1`) / `117.1 ms` (`code1`) with `imc_rd0 = 10.9% / 8.3%`, plus `core` at `20.4..22.0 ms` after switching to `BOTH_NODES=false`.

## Reproducibility

- Build flags: `g++ -std=c++20 -O3 -march=native -Wall -Wextra` (`gpu_exact.o` unchanged from wave 10a).
- Gate: verify `66,708,480 B` logits `cmp=IDENTICAL` on `ja1`/`code1` x `W=1`/`W=8` against `opt10a` `W=1`, then run quiet solo same-day ABBA (`gen=128`, `W=8`, `K=2`, `--L-hot hot-skip1875.txt`, `GX_SPLIT=0`, exclusive lock, `load1 < 4.0`).
- Binary SHA-256 prefixes are listed in Fixed setup. Model weights are not distributed in this repository.
