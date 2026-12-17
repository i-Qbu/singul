# How AI agents were used

## Track 1: Frozen 552B MoE Inference Study

The human author set goals and constraints, approved anything requiring administrator rights or external communication, and decided acceptance criteria. AI agents did most of the hands-on work:

| Role | Agent | Work |
|---|---|---|
| Experiment orchestration, GPU runs, ik_llama.cpp patches | OpenAI Codex | building, patching, running, and recording measurements |
| Desk work, tooling, model-file preparation | a second Codex instance | analysis of raw records, scripts, file conversion and verification |
| Verification | Anthropic Claude Code | quality tools, cross-checking reported numbers against raw records |
| Coordination | Anthropic Claude Code | reading reports, maintaining a plan and idea ledger, dispatching requests |
| Design analysis | Claude models (incl. Claude Opus), GPT-6.2-Astra | estimates and critiques of assumptions |
| Literature search | Google Gemini (via Antigravity) | web research with sources |

Agent outputs were frequently corrected by cross-checking against raw records; several early estimates in internal notes were wrong and were revised. Usage limits of the agent services directly affected the pace of the work.

## R8-K2 Hierarchical Recursion Study (Paper 2, Dec 2026)

In the companion R8-K2 study ([research/r8-k2/](../research/r8-k2/), Zenodo preprint DOI `10.5281/zenodo.25288871`, not peer-reviewed), work was divided across the human author and multiple AI agents with explicit verification gates:

| Role | Contributor / Agent | Verified Scope of Work |
|---|---|---|
| Research direction & final governance | Human author (`chitatap_lab`) | Research goals, architectural direction, scope and approval boundaries, dataset/evidence verification, and final public release decisions |
| Early verification, advisory reviews & pre-release audit | OpenAI Codex (`GPT-6.3-Astra`) | Exp. `068` BPE/split verification and CPU tests; Exp. `069` synchronization fix and initial P40 4,096-step run/reproduction; subsequent GPU-free design consultations (consultation IDs `070`–`073`); pre-release manuscript audit (consultation `074`, identifying 5 P0 issues before Zenodo release). Note: consultation IDs `070`–`074` are distinct from experiment IDs `068`–`087`; execution of Exps. `084`–`087` and manuscript edits were not performed solely by Codex |
| Orchestration, implementation & verification | Antigravity (Gemini), Anthropic Claude Code, DeepSeek / OpenCode | Experiment orchestration, CUDA/C++20 and PyTorch implementation, log aggregation, and cross-checking |

### Error-Detection & Verification Mechanisms

- **PyTorch–CUDA numerical parity checks:** Step-0 and inference parity checks (`max |Δlogit| <= 3.58e-5` vs. PyTorch FP32) plus exact integer-CDF arithmetic decoding (`2,429 / 2,429` tokens, `3/3` articles).
- **Memory-decoupling negative controls:** Explicit verification that `|J - F| = |M - I| = |w_t| = 0.000` on both `dev` (3 seeds) and `sealed_test` (seed 67), and `0.000` Loop-1 leak when mutating upper Loop-2 FFN channels.
- **One-shot `sealed_test` freeze:** SHA-256 manifest commitments ([SEALED_FREEZE_MANIFEST_PUBLIC.sha256](../research/r8-k2/experiments/087/SEALED_FREEZE_MANIFEST_PUBLIC.sha256)) with `dev`-frozen halting thresholds (`lambda`) and zero recalibration.
- **Aggregated-summary integrity checks:** [test_results_integrity.py](../research/r8-k2/tests/test_results_integrity.py) runs 18 checks comparing the aggregated JSON summaries (`084`–`087`) in [research/r8-k2/results/](../research/r8-k2/results/) against fixed reference values (it does not directly parse the manuscript or private raw logs); all audited discrepancies between the manuscript and raw JSON logs are documented in [LIMITATIONS.md](../research/r8-k2/LIMITATIONS.md).
