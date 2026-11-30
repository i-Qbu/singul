# Singul

**Status: early-stage, independent research in progress (2026-11-30). Nothing here is a finished product.**

Singul studies how to run a large Mixture-of-Experts (MoE) language model — DeepSeek V4.1 Flash — for a *single conversation* on older hardware (two NVIDIA Tesla P40 GPUs and two Intel Xeon CPUs with a large amount of RAM). The work measures where time goes per generated token and tries changes that do not alter the model's output.

Japanese summary: [README.ja.md](README.ja.md)

## What exists today

- A measured baseline and a per-token time breakdown on this hardware (see [docs/results.md](docs/results.md)).
- A small number of patches to [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) that apply cleanly on the upstream commit they were written against (see [patches/](patches/)). Their individual speed effects have **not** been measured in isolation.
- Two small quality-comparison tools (KL divergence / top-1 agreement between two runs' full-vocabulary logits) in [tools/](tools/).
- A second snapshot of findings from the same day (sliding-window ring cache, idle-time breakdown, tracing overhead, a tokenizer metadata issue, kernel-path boundaries): [docs/findings-2026-11-30.md](docs/findings-2026-11-30.md).
- A running log of ideas with sources and status: [docs/ideas.md](docs/ideas.md).

What does **not** exist yet: any end-to-end speedup over the baseline, a reproducible benchmark script that runs outside the author's machine, or results on other hardware.

## Model and configuration measured

| Item | Value |
|---|---|
| Model architecture | DeepSeek V4.1 Flash (40 layers, 384 routed experts, 6 per token + 1 shared; config from the official Hugging Face repository) |
| Weights actually used | A locally modified variant of `deepseek-ai/DeepSeek-V4.1-Flash-1017` (revision `08c8657f…`) converted to GGUF, in which 80 dense tensors (`attn_output_b` and `ffn_down_shexp` in each of 40 layers) differ from the official values. Measurements with the unmodified official weights are pending. Weights are **not** distributed here. |
| Quantization | Dense tensors Q8_0; routed experts MXFP4 |
| Inference engine | ik_llama.cpp, upstream commit `c9643ae` plus local patches (daily build at local commit `79cd3d7`) |
| GPU expert placement | 1,340 routed experts held in GPU memory ("shelf"); the rest read by the CPUs |
| Sampling | Temperature 0 for all measurements reported here |

## Hardware

Two Intel Xeon Platinum 8259CL (24 cores each, AVX-512 VNNI), 448 GB DDR4-2666 split unevenly across NUMA nodes (64 GB on 2 channels / 384 GB on 6 channels), two NVIDIA Tesla P40 (24 GB GDDR5 each, ECC on, PCIe gen3 x16, attached to different CPU sockets, no P2P). Details and theoretical limits: [docs/hardware.md](docs/hardware.md).

## Baseline

| Measurement | Value | Status |
|---|---|---|
| Single-conversation decode, Japanese, 499 timed tokens after a 39-token prompt | **12.853 tokens/s** (77.80 ms/token) | Measured (baseline configuration above) |
| Same run with Nsight tracing | 12.015 tokens/s (83.23 ms/token) | Measured; tracing adds overhead |

The breakdown of the 83.23 ms (dense matmuls, expert matmuls, CPU expert time, idle time, overlap between the two GPUs) is in [docs/results.md](docs/results.md).

## Quality metric

Changes are compared against the baseline by teacher-forcing fixed text and computing, at each position, the KL divergence of the full-vocabulary distribution and top-1 agreement. Two independent baseline runs gave KL 0 and 20/20 top-1 agreement on a 20-position sample. A larger public question set (960 questions) is planned for the start and end of the work.

## Goals (not achieved)

The long-term exploratory targets are 1,000 tokens/s output and 2,000 tokens/s input for a single conversation, sustained up to a 1M-token context, without changing outputs. **These are targets, not results.** Current measured output speed is about 13 tokens/s. Desk estimates of what may be reachable are in [docs/limitations-and-plan.md](docs/limitations-and-plan.md) and are labeled as estimates.

## Use of AI agents

Most implementation and measurement work was carried out by AI coding agents (OpenAI Codex; Anthropic Claude Code, including Claude Opus and other Claude models used for design analysis; Google Gemini via Antigravity for literature search), directed and reviewed by the human author. See [docs/ai-agents.md](docs/ai-agents.md).

## Licenses and attribution

- Code in this repository (tools, patches): MIT, see [LICENSE](LICENSE). The patches modify ik_llama.cpp, which is MIT-licensed (© the ggml, llama.cpp and ik_llama.cpp authors); see [NOTICE.md](NOTICE.md).
- DeepSeek V4.1 Flash model weights are MIT-licensed by DeepSeek and are not included here.
