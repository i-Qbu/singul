# Decision: accept the official SWA Bounded Replay approximation (2026-12-01)

## What it is

DeepSeek V4.1 Flash computes the global (compressed) KV cache in the first half of its layers, so a long prompt only needs layers 0–20 for most positions. The sliding-window attention (SWA) layers in the second half still need their own local KV. Rebuilding that local KV exactly requires replaying the most recent `L × n_win` tokens through those layers.

DeepSeek's own deployment does not do the exact replay. The technical report describes an approximation:

> "In DeepSeek-V4.1-Flash, we introduce SWA Bounded Replay, which approximately reconstructs the required SWA KV states by replaying only the most recent n_win tokens. Our experiments show that this incurs only negligible performance degradation."
> — *DeepSeek-V4.1-Flash Technical Report*, section "SWA Bounded Replay"

> "we introduce Decoder SWA Bounded Replay, which only prefills the last n_win tokens of the prompt for the SWA computation, thereby significantly reducing the computational cost."
> — *DeepSeek-V4.1-Flash Technical Report*, section on the causal encoder–decoder (CED) layout

Source: the technical report PDF published with the model at `huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash` (`DeepSeek_V41_Tech_Report.pdf`). The reference inference code in the same repository (`inference/model.py`) does **not** implement the replay; it computes the exact result.

## Our decision

- We accept Bounded Replay as part of the "official behaviour" baseline: a result that matches DeepSeek's deployed behaviour counts as equivalent for this project, even though it differs from the exact reference code.
- Before enabling it by default we still measure it against our equivalence line (KL divergence and top-1 agreement spread between value-preserving changes) and record the numbers. **[planned]**

## What we found in our own runner [reported]

- The replay path existed in our ik_llama.cpp-based runner but never ran in the configurations we measured: it was disabled by an explicit `replay_keep = 0`, by a missing SWA-compression flag, and by a prefill batch size (64) smaller than the replay window, so the condition for triggering it was never met. Input-speed numbers reported so far therefore pass every prompt row through all 40 layers.
- The layer boundary in our GGUF is layer 20 (the compressors sit in layers 2, 8, 14 and 20).

## Still open

1. How much faster prefill becomes with the approximation, for short, medium and long prompts, compared with the exact path. **[planned]**
2. Whether the exact computation can be made fast enough by other means (scheduling, kernels, overlapping the replay with other work) to reach the input-speed target without the approximation. A plausible reading of why the exact reference code is published separately is that it leaves room for others to find a better exact solution; we keep that question open.
