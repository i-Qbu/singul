# Findings 2026-12-26: Staton (paper 3) formal proofs and synthetic C++20/CUDA verification

- Paper title: Staton: a shared free-energy functional for constrained sequence operations, relational delegation, and local identification
- Author: independent researcher (see repository profile)
- Zenodo record ID: 25653291
- Version DOI: 10.5281/zenodo.25653291
- Concept DOI: 10.5281/zenodo.25653290
- Date: 2026-12-26

## Hypothesis & goal

We ask whether constrained sequence-model operations, zero-distortion block skipping, order-preserving single-step updates, box-constrained relational delegation, and local linear column identification can be formulated around one closed-form free-energy functional (`E_Staton`) paired with explicit update and probing rules, rather than separate ad-hoc modules.

Go/no-go criteria across the synthetic verification suites (no language-model perplexity claims):
- Lean 4 formalization: all primary modules compile with zero `sorry`, zero warnings under `-DwarningAsError=true`, and standard axioms only.
- MVE-1a (exact-zero boundary): pass >= 619 of 640 panels.
- MVE-1b (two-horizon timing reversal): verify paired reversal on both sides of the calibrated crossover horizon `T* = 19,605.13`.
- MVE-2 (forgetting window, zero-retrain slot expansion, exact-zero dormancy): pass equilibrium retention checks and confirm algebraic exact zeros vs. Softmax underflow zeros.
- MVE-4 (resolution-priced pruning vs. MLP baseline): verify resolution-charged pruning (`mechanism=GO`, 24/24 tasks) and test pre-registered superiority over the MLP baseline (`>= 0.01` loss margin and `>= 20/24` wins).
- MVE-6 and MVE-6b (delegation, block skipping, and blind local-effort monitoring): verify exact skipping tolerances and test whether local effort `u` ranks environment swaps above normal conditions better than scalar output residuals `e - T u` across 256 noisy two-column environment pairs.

## Fixed setup

- Formal proof toolchain: Lean `v4.38.0-rc2` (`-DwarningAsError=true`), 13 primary modules totaling 444 declarations (417 designated items plus 27 internal helper lemmas).
- Implementation policy: 100% C++20/CUDA benchmarks with zero Python execution and zero cloud compute credits (0 CCU).
- GPU benchmarks (MVE-1, MVE-2, MVE-4): single Tesla P40 (`sm_61`, ECC enabled), CUDA driver 13.0 / runtime 12.9, run solo under quiet conditions.
- CPU benchmarks (MVE-6, MVE-6b): deterministic IEEE-754 double precision (`g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra`).
- Memory bandwidth note: these suites are small synthetic kernel/mechanism verifications (not full-model batch-1 serving sweeps), so peak HBM bandwidth utilization % is not measured or claimed for paper 3.

## Measured results (ABBA & bandwidth)

Because these suites test mathematical boundaries, exact-zero counts, and ranking comparisons rather than DRAM-bound serving throughput, bandwidth utilization (%) is N/A. Paired timing reversals in MVE-1b used interleaved paired comparisons across `n = 30` pairs per horizon.

- **MVE-1a (exact-zero phase boundary, n = 640 panels, 83.233 s):** GO. Staton succeeded on `627/640` panels (`0.979688`, Clopper-Pearson 95% interval `[0.965515, 0.989141]`), above the `619/640` cutoff. All 13 failures occurred outside the predicted theoretical boundary.
- **MVE-1b (two-horizon wall-clock crossover at B = 8, 174.642 s):** SUPPORTED (preliminary due to unresolved `initcheck`, see below). Across `7,680` replayed configurations (`5,120 = 640 x 4 x 2` eligible adaptive runs, `7,372,800` evaluated queries), calibration predicted crossover `T* = 19,605.13`. On held-out seeds (`n = 30` pairs per horizon):
  - At `T_low = 9,802`: fixed baseline was faster in `30/30` pairs (median `Fixed - Staton = -0.004055 s`, 95% CI `[-0.004415, -0.003801]`, sign test `p = 1.863e-9`).
  - At `T_high = 39,211`: Staton was faster in `30/30` pairs (median `Fixed - Staton = +0.006036 s`, 95% CI `[+0.003974, +0.007457]`, sign test `p = 1.863e-9`).
- **MVE-2a (forgetting window, 14.711 s):** GO. Across `N = 640` panels (`rows=40,446`), all `60/60` grid rows matched analytical equilibrium predictions; across `40,320` inherited rows, all `10,321,920` clean hits survived (`changed_hits=0, missing=0`).
- **MVE-2b (zero-retrain slot expansion and exact-zero dormancy, 15.321 s):** GO. Expanding slot capacity `4 -> 8` and `8 -> 16` passed `640/640` panels with `old_retrained=0` and `broken_old=0`. Across `23,040` rows per direction, Staton produced `194,560` algebraic exact zeros per sweep direction (`0` FP32 underflows), `10,240` branch closures, and `10,240` lossless reopenings, whereas KL/Softmax produced `0` algebraic exact zeros (`10,240` FP32 underflows).
- **MVE-4 (resolution-priced memorizer pruning, 13.763 s, 24 tasks):** mechanism=GO (`24/24`). Resolution pricing rejected all `48` high-resolution candidates (`48/72` proposals overall), keeping an average of `8.00` coefficients (`72.0 B` payload) with train/val/test accuracy `0.187561 / 0.7500`. Pre-registered `over_MLP` result: **STOP** (see negative results and limits below).
- **MVE-6 (Schur delegation, block skipping, calibration sign, deterministic FP64 CPU):**
  - Phase 1 (8-condition calibration audit, `0.226 ms`): residual monitoring fired `0` alarms (`4/8` accuracy) while effort monitoring achieved `8/8` (`0` FP, `0` FN).
  - Phase 2A (block skipping, `4.993 ms`): estimated solver FLOPs dropped by `61.6%` summed across 120 epochs (`382,381.5 / 995,809.5 = 0.383991`) and `62.9%` at epoch 120 (`3,056.5 / 8,243 = 0.370799`), matching unskipped runs on `480/480` evaluations.
  - Phase 2B (brake degradation and feedback conflict, `0.495 ms`): effort monitoring detected all 20 degraded events on first occurrence (`100.0%` detection, `0.0%` FP at `sigma = 0.05`) vs. `0.0%` detection for residual monitoring (`sigma = 0.05`, `1,000` trials). Target tracking (`t = e`) and measured calibration (`t = y`) moved the column estimate in opposite directions as predicted.
- **MVE-6b (blind noisy 256-environment-pair comparison, 21.274 ms, CPU FP64):** across `1,024` paired comparisons, local effort `u` ranked swaps above normal conditions in `929/1,024` comparisons (`0.907227`) vs. `527/1,024` (`0.514648`) for realized plant residuals `e - T u` (gain `+0.392578`, 95% CI `[0.3555, 0.4287]`, `256`-pair win/loss/tie `215/13/28`, cross-pair AUROC `0.905098` vs. `0.501464`). Post-hoc probe diagnostics using the learned estimate `B_hat` and direction `B_hat / ||B_hat||` scored `923/1,024` and `936/1,024`, respectively.

## Quality & integrity

- **Lean 4 formal verification (`v4.38.0-rc2`):** 13 primary modules, `444` declarations (`417` designated items + `27` internal helper lemmas), `0` `sorry`, `0` warnings under `-DwarningAsError=true`. All 444 declarations depend only on standard axioms (`propext`, `Classical.choice`, `Quot.sound`; `F03-11` uses `propext, Quot.sound`; `F11-04` uses none).
- **Numerical calibration (STEP 0):**
  - MVE-1: discrete diff `0`, max `|q_gpu - q_ref| = 3.293e-8`, max KKT `4.799e-8`.
  - MVE-2: max abs diff `7.105e-15`, discrete diff `0`, all 4 compute-sanitizer tools (`memcheck`, `initcheck`, `synccheck`, `racecheck`) `0` errors / `0` hazards.
  - MVE-4: FP64/113-bit Jacobi replay bitdiff `0`; `memcheck`, `initcheck`, `synccheck` `0` errors (see `racecheck` timeout below).
  - MVE-6 / MVE-6b: Phase 2A max `|du| = 1.11e-16`, max `|dr_res| = 3.12e-17`, max `|dV| = 1.39e-17`; MVE-6b `3,072` solves max KKT `2.22e-16`, duplicate-record null AUROC `0.5000`.
- **Causal replay controls (MVE-6b):** locking lookup to `key0` reduced wins to `511/1,024`; swapping `k0 <-> k1` reduced wins to `89/1,024`; restoring keys recovered `929/1,024` identically.

## Negative results & limits

- **MVE-1 unresolved `initcheck` failure:** while `memcheck`, `synccheck`, and `racecheck` reported `0` errors/hazards, `initcheck` exited with code `1` (`95,932` errors). All `100` displayed entries pointed to an uninitialized `21,504 B` device-to-host copy in unused tail slots of the harness. The remaining `95,832` suppressed entries were not enumerated. Therefore, **MVE-1b GPU timings are preliminary** until re-audited with an expanded print limit.
- **MVE-4 `over_MLP=STOP` and `racecheck` timeout:** the MLP baseline (`2,048` coefficients, `16,392 B`) triggered `overfit_signal=1` on `24/24` tasks and achieved mean test loss `0.189875` (acc `0.7478`) vs. `0.187561` (acc `0.7500`) for Staton (`D`). Although `D` used `227.7x` less memory and lower mean test loss by `dL = +0.002314` (`15/24` test wins, `17/24` validation wins), it fell short of the pre-registered superiority bar (`>= 0.01` loss margin and `>= 20/24` wins) and is recorded as **`over_MLP=STOP`**. In addition, `racecheck` timed out at `120.004 s` (exit `124`; `0` error lines printed before timeout), so MVE-4 does not constitute a completed race-free pass.
- **MVE-6b uncalibrated fixed cutoff:** at a fixed cutoff `g >= 0.5` without calibration, local effort kept `FP = 0` but detected only **`43/1,024` swaps (`4.20%`, `FN = 981`, accuracy `0.5210`)**.
- **Scope limits and eight unproven dynamic assumptions:** fixed-point existence and local identification do not prove global structure learning, end-to-end language-model perplexity gains, or general wall-clock superiority. In particular, preserving `m > 0` during outer-loop training, connecting clamped equilibrium loss to autoregressive next-token cross-entropy, discovering partitions/cues/probe axes autonomously, post-halt re-exploration (`Cycle.step` freezes after `d` steps), and finite-precision rounding safety near parent-ball boundaries remain unproven.

## Discussion (required)

The formal and synthetic results clarify why combining sequence operations inside one variational functional matters -- and where the theory stops. First, relaxing entropic regularization (`tau_1 = 0, tau_2 > 0`) turns soft underflow zeros into algebraic exact zeros (`194,560` vs. `0` in MVE-2b) and permits parent-ball block skipping without altering multi-step trajectories (`61.6%` cumulative estimated FLOPs savings in MVE-6 Phase 2A). Second, MVE-1b illustrates the expected crossover: per-query overhead loses on short horizons (`T_low = 9,802`) and wins on long horizons (`T_high = 39,211`), though those timings remain preliminary until `initcheck` is fully resolved.

Third, MVE-6b provides an informative correction to naive intuition about internal effort monitoring. While local effort `u` decisively outperformed scalar output residuals in pairwise ranking (`929/1,024` vs. `527/1,024`), post-hoc diagnostics using the learned estimate `B_hat` (`923/1,024`) and direction `B_hat / ||B_hat||` (`936/1,024`) scored comparably. That means the gain comes from preserving two-axis directional information lost when collapsing feedback to a scalar output residual, not from a unique magic property of box solving itself. Next work (paper 4) must address threshold calibration, autonomous probe-axis selection, post-halt re-exploration, and controlled natural-language evaluation.

## Reproducibility

- Preprint PDF and LaTeX source: Zenodo record ID `25653291` (version DOI `10.5281/zenodo.25653291`, concept DOI `10.5281/zenodo.25653290`).
- Lean 4 verification command (Lean `v4.38.0-rc2`): run `lake build` and `lake env lean -j1 -DwarningAsError=true` on all 13 primary modules (`StatonEnergyCore`, `StatonFourLimits`, `StatonInvertConnect`, `StatonLifecycleMeta`, `StatonAuditSuite`, `StatonAstraRefinement`, `StatonSingleUpdate`, `StatonBlockSkip`, `StatonMinParent`, `StatonParentProbe`, `StatonOrderCrystal`, `StatonDelegationSchur`, `StatonAutonomousDiscovery`), then collect axioms across all 444 declarations with `Lean.collectAxioms`.
- C++20/CUDA suites: build and run `MVE-1`, `MVE-2`, and `MVE-4` solo on Tesla P40 (`sm_61`) with `STEP 0` and NVIDIA `compute-sanitizer`; compile `MVE-6` and `MVE-6b` with `g++ -std=c++20 -O3 -ffp-contract=off -Wall -Wextra` on CPU.
- Checksums: full 64-character SHA-256 checksums for all 13 Lean modules and all five MVE suites are included in Appendices B and C of the paper.
