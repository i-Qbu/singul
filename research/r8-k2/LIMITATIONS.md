# Limitations, Applicability Boundaries, and Paper 2 Errata

> **Correction to the dataset description and Table 3 (Paper 2, DOI: `10.5281/zenodo.25288871`).** "Japanese News" and "JA News" in Paper 2 (`paper2_r8k2_public.tex`, lines 215 and 300) refer to Japanese Wikipedia (`wikimedia/wikipedia`, `20231101.ja`, shard 0, top 45,000 candidate articles; splits: 11,396 `train_main`, 918 `train_sel`, 320 `dev`, 954 `sealed_test`). The reported results use this Wikipedia split. This notice corrects the dataset labels only; no experimental numbers are altered.

## 1. Preprint Status

Both papers associated with this repository—Paper 1 (`10.5281/zenodo.25216582`) and Paper 2 (`10.5281/zenodo.25288871`)—are **unrefereed preprints posted on Zenodo (not peer-reviewed)**.

## 2. Scale and Scope Boundaries

- **Small-scale regime only:** All R8-K2 experiments are at `4.51M` parameters (`4,511,046`) and context length `ctx = 512` (`V = 4,096`). Scaling behavior to larger models (`>100M`, `1B+`) or long contexts (`>512`) is **untested**.
- **Do not extrapolate Exp. 085 speeds to 552B MoE:** The Tesla P40 single-conversation speedups in Exp. 085 (`2.8195x` prefill, `1.6871x` free-generation decode) are measured strictly on `4.51M` FP32 Cooperative Launch kernels and do not transfer to the frozen 552B MoE serving track in [docs/research/](../../docs/research/).

## 3. Domain Boundaries (Python Code & English Wikipedia)

- **Python code defeat (Exp. 086, `py_code`):** Although dynamic halting (`0.8B` vs. `Fmix`, `+2.1862%`) and Loop-1 row reduction (`91.93%`) still function on Python, `R8-K2-Full` Fixed-2 **loses substantially in absolute bpb to the 16-layer `T_std_eq` baseline**: `-3.1250%` at 8,192 steps and `-12.6459%` at 9,734 steps. In addition, Fixed-2 vs. `RandEMA` is `+0.0688%` (95% CI `[-0.1240, +0.2615]`, crossing zero). Shallow shared-layer capacity and coarse chunking appear poorly suited to fine-grained syntactic dependencies in Python code.
- **English Wikipedia (`en_wiki`, Exp. 086):** Against step-matched `T_std_eq` (8,192 steps), Fixed-2 leads by `+4.0270%`, but against train-FLOPs-matched `T_std_eq_match` (9,734 steps) the difference is `-0.3340%` (`[-0.9463, +0.2461]`, 95% CI crosses zero).
- **Single-seed cross-domain evidence:** Exp. 086 was run with a single seed (`seed 67`) on `dev` only; multi-seed and `sealed_test` cross-domain replication has not been run.

## 4. Inference Speed & Context-Reset Boundaries (Exp. 085)

- **512-token context reset:** The 4,000-token streaming benchmark resets context and KV state every 512 tokens; it does not evaluate streaming attention or KV management beyond `ctx = 512`.
- **Dynamic halting alone does not establish a free-generation speedup:** On the 4,000-token stream under greedy free generation, `Dyn08B / Fixed2 = 1.0062x` (`95% CI [0.9941, 1.0221]`), which crosses `1.0x`. The `1.7625x` free-generation speedup over `T_std_eq_match` comes primarily from the 2-loop shallow-width architecture rather than dynamic early exit alone. Under teacher-forced execution, `Dyn08B / Fixed2 = 1.1457x` (`[1.1354, 1.1551]`), reaching `1.9742x` over `T_std_eq_match`.

## 5. Errata & Reconciliation Notes (Paper 2 vs. Raw Aggregated Logs)

The following discrepancies and subtle experimental details were audited between Paper 2 (`10.5281/zenodo.25288871`) and the raw JSON logs in [results/](results/). They are recorded transparently here without altering the published preprint:

1. **Dataset label (`Japanese News` -> Japanese Wikipedia):** Paper 2 (`paper2_r8k2_public.tex`, lines 215 and 300) mislabeled the primary Japanese corpus as "Japanese News" / "JA News". The actual corpus built in [experiments/068/build.py](experiments/068/build.py) is `wikimedia/wikipedia` (`20231101.ja`, shard 0, top 45,000 candidate articles). Note also that Exp. 068 applies frequency-filtered candidate selection when constructing the splits.
2. **Table 2 JA `dev` effective FLOPs (`1.0B` and `0.8B` rows):** In the public preprint TeX (`paper2_r8k2_public.tex`, lines 243–265), the JA `dev` `Eff. FLOPs` column in Table 2 lists the nominal `1.000B` budget for the `1.0B` rows, whereas the realized 3-seed mean effective FLOPs in [summary_084.json](results/summary_084.json) are `0.9708B` (`coop_cal`) and `0.8955B` (`coop_direct`). Likewise, the Table 2 footnote (`†`) for the `0.8B` `coop_direct` row lists the nominal `0.8B` budget, while the realized 3-seed mean effective FLOPs are `0.7999B`.
3. **Loop-1 row reduction range across splits:** The JA `dev` 3-seed mean Loop-1 row reduction is `92.55%` (Exp. 084), whereas single-seed runs across EN `dev`, PY `dev`, and JA `sealed_test` fall in `90.86%–91.95%` (Exps. 086 and 087).
4. **`T_std_eq` 8,192-step cosine LR schedule difference:** In Exp. 084 (`seed 67`) and Exp. 086 (`en_wiki` and `py_code`), the 8,192-step `T_std_eq` checkpoint was extracted as `w_mid` at step 8,192 of a 9,734-step cosine LR schedule. By contrast, Exp. 083 (`seed 67`) and Exp. 084 (`seeds 68, 69`) completed a standalone 8,192-step cosine LR schedule.
5. **Cross-domain `match_steps` reuse (Exp. 086):** Exp. 086 reused the Japanese train-FLOPs-matched step count (`match_steps = 9,734`) for both English Wikipedia and Python Code rather than recalibrating `match_steps` per domain.
6. **Exp. 085 fixed `lambda` vs. Exp. 084 5-fold `dev bpb`:** The single fixed `lambda` threshold used in Exp. 085 yields `1.860064 bpb` on `dev`, compared to `1.860071 bpb` under 5-fold calibration in Exp. 084 (both round to `1.8601`).
7. **Exp. 077 `R6a` reported failure values:** The negative-result numbers reported for `R6a` in Paper 2 correspond to the stabilized `R6a-fix` configuration (`w_rate = 0.04, eps = 0.05`) in [summary_077.json](results/summary_077.json).

## 6. Withheld Artifacts & Impact on Reproducibility

The following artifacts are intentionally excluded from this public repository:

- **`sealed_test` split data (Exp. 087):** Withheld to preserve one-shot evaluation integrity against accidental contamination. Evaluation scripts and frozen `dev` thresholds are provided, along with SHA-256 commitments in [experiments/087/SEALED_FREEZE_MANIFEST_PUBLIC.sha256](experiments/087/SEALED_FREEZE_MANIFEST_PUBLIC.sha256).
- **Raw Wikipedia / Python corpora and derived BPE dumps:** Excluded to avoid redistributing upstream CC-BY-SA-3.0 / GFDL and Apache-2.0 datasets; corpus construction scripts are provided in [experiments/068/](experiments/068/) and [experiments/086/](experiments/086/).
- **Binary checkpoints (`.pt` / `.bin`), compiled `sm_61` binaries, and the 4,096-byte `RandEMA` hazard binary:** Excluded for size and binary-redistribution hygiene; regeneration instructions are in [REPRODUCING.md](REPRODUCING.md).
- **Raw private execution logs:** Summarized in [results/](results/) (`summary_073.json` through `summary_087.json`). Automated verification in [tests/test_results_integrity.py](tests/test_results_integrity.py) runs 18 checks comparing the aggregated JSON summaries (`084`–`087`) against fixed reference values; it does not directly parse the manuscript or private raw logs.
