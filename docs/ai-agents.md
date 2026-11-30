# How AI agents were used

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
