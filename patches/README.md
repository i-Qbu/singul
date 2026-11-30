# Patches to ik_llama.cpp

Each patch applies cleanly, on its own, to upstream ik_llama.cpp commit `c9643ae` (checked with `git apply --check` on an exported tree). They were written by an AI coding agent (OpenAI Codex) under the author's direction while working on DeepSeek V4.1 Flash on Pascal GPUs. **Their individual effect on speed and output has not been measured in isolation.** Treat them as proposals, not as tested contributions.

| Patch | Subject | Size |
|---|---|---|
| `6786557.patch` | Allow opt-in CUDA graph launches on Pascal 6.1 | 1 file |
| `302eb29.patch` | Support DeepSeek V4.1 attention sinks on Pascal | 2 files |
| `d382bd6.patch` | Use four output rows per Pascal Q8 vector block | 1 file |
| `1c6dc33.patch` | Keep CPU routed Expert reads and workers local to their NUMA node | 9 files |

License: these modify ik_llama.cpp and are offered under the same MIT license (see ../NOTICE.md).
