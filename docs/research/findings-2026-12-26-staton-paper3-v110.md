# Findings 2026-12-26 (v1.1.0 update): Staton paper 3 revised preprint with 4 figures

- Paper title: Staton: a shared free-energy functional for constrained sequence operations, relational delegation, and local identification
- Author: independent researcher (see repository profile)
- Release version: v1.1.0 (49 pages, 4 figures, overview-to-detail revision)
- Zenodo record ID (v1.1.0): 25655038
- Version DOI (v1.1.0): 10.5281/zenodo.25655038
- Concept DOI: 10.5281/zenodo.25653290
- Previous release (v1.0.0): record ID 25653291 (version DOI: 10.5281/zenodo.25653291)
- Public PDF SHA-256 (v1.1.0): 52c5cb93edeca2b061c83854cc158296b8d44dfefad141afa461f82e5128352a
- Independent audit status: PASS on all text, tables, figures, and publication hygiene checks
- Date: 2026-12-26

## Hypothesis & goal

This note records the v1.1.0 release of paper 3 (Staton), superseding v1.0.0 (record ID `25653291`). The scientific claims, formal proofs, and benchmark measurements are unchanged from v1.0.0. The revision reorganizes the presentation into an overview-to-detail narrative and adds four vector figures plotted directly from measured TSV logs and verified theorems.

## Fixed setup

- Formal proof toolchain: Lean `v4.38.0-rc2` (`-DwarningAsError=true`), 13 primary modules totaling 444 declarations (417 designated items plus 27 internal helper lemmas).
- Implementation policy: 100% C++20/CUDA benchmarks with zero Python execution and zero cloud compute credits (0 CCU).
- Hardware: Tesla P40 (`sm_61`) for MVE-1/2/4; deterministic IEEE-754 double precision CPU for MVE-6/6b.
- Memory bandwidth note: these suites are synthetic mechanism verifications rather than full-model serving sweeps; peak HBM bandwidth utilization (%) is N/A.

## Measured results (ABBA & bandwidth)

All measured numbers match the v1.0.0 note (`findings-2026-12-26-staton-paper3.md`):
- MVE-1a: `627/640` exact-zero boundary passes (above `619/640` cutoff).
- MVE-1b: paired crossover `30/30` at both `T_low = 9,802` (`-4.055 ms`) and `T_high = 39,211` (`+6.036 ms`, `p = 1.863e-9`; GPU timings remain preliminary pending unresolved `initcheck`).
- MVE-2a/2b: `10,321,920` clean hits survived; `0` old-slot retraining on expansion; `194,560` algebraic exact zeros per sweep direction (`23,040` rows per method per direction; `17 < r < 256` explicitly marked unmeasured in figure 2b) vs. `0` for Softmax.
- MVE-4: `48/72` proposals rejected (`72.0 B` payload, `mechanism=GO` 24/24); `over_MLP=STOP`.
- MVE-6: `61.6%` cumulative (`62.9%` final epoch) estimated solver FLOPs saved; `480/480` OFF/ON match; brake shift `1,000/1,000` detected (`0/1,000` false alarms) vs. `0/1,000` for residual at `sigma = 0.05`.
- MVE-6b: local effort `u` ranked swaps above normal in `929/1,024` (`0.907227`, AUROC `0.905098`) vs. `527/1,024` (`0.514648`, AUROC `0.501464`) for realized output residuals (`95%` CI `[0.3555, 0.4287]`).

## Quality & integrity

- Four new vector/raster figures added to the 49-page v1.1.0 PDF:
  - Figure 1: overview diagram of `E_Staton`, four constrained operator limits, and three emergent mechanisms (exact `Sigma q_i = 1`, `min_{z in [0,1]^k}`, and `F02-09/10/12` labels).
  - Figure 2: MVE-1b paired crossover and MVE-2b exact-zero sweep with shaded unmeasured gap (`17 < r < 256`) and external legend.
  - Figure 3: MVE-6 mastery/block skipping and Phase 2B noiseless trace (`t=40` switch, `t=41` detection, `C0` drift `0.000e+00`) separated from noisy `1,000`-trial box.
  - Figure 4: MVE-6b 256-pair gain histogram and 7-condition ranking/AUROC comparison (`1,024x1,024` swap-normal combinations).
- Public PDF SHA-256: `52c5cb93edeca2b061c83854cc158296b8d44dfefad141afa461f82e5128352a`.

## Negative results & limits

Unchanged from v1.0.0:
- MVE-1 `initcheck` remains unresolved (`95,932` errors; GPU timings preliminary).
- MVE-4 remains `over_MLP=STOP` with a `120.004 s` `racecheck` timeout.
- MVE-6b uncalibrated fixed cutoff `g >= 0.5` detects only `43/1,024` swaps (`4.20%`, `FP = 0`).
- All eight dynamic assumptions (including `m > 0` preservation during training, autoregressive LM loss, autonomous discovery of cues/probe axes, and post-halt re-exploration) remain unproven.

## Discussion (required)

Adding four figures directly sourced from measured TSVs makes the boundary between verified claims and open gaps visually explicit. In particular, marking the unmeasured gap (`17 < r < 256`) in MVE-2b and separating the noiseless trace from noisy trials in MVE-6 Phase 2B prevents readers from over-interpreting sparse sweep points or conflating noiseless timing lags with noisy trial statistics.

## Reproducibility

- Preprint PDF and LaTeX source (v1.1.0, 49 pages, 4 figures): Zenodo record ID `25655038` (version DOI `10.5281/zenodo.25655038`, concept DOI `10.5281/zenodo.25653290`, PDF SHA-256 `52c5cb93edeca2b061c83854cc158296b8d44dfefad141afa461f82e5128352a`).
- Previous version (v1.0.0): Zenodo record ID `25653291` (version DOI `10.5281/zenodo.25653291`).
- Verification commands and full 64-character SHA-256 checksums for all 13 Lean 4 modules and all five MVE suites appear in Appendices B and C of the v1.1.0 preprint.
