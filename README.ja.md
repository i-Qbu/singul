# Singul（日本語の概要）

**状態: 開発中の独立研究（2026-11-30 時点）。完成した製品ではありません。**

Singul は、大規模な Mixture-of-Experts（MoE）言語モデル DeepSeek V4.1 Flash を、旧世代の機材（NVIDIA Tesla P40 ×2、Intel Xeon ×2、大容量 RAM）で、**1 本の会話**を速く動かす方法を調べる研究です。1 語を出すのにかかる時間の内訳を測り、モデルの出力を変えない改善を試しています。

## 今あるもの
- この機材での基準の測定と、1 語あたりの時間の内訳（[docs/results.md](docs/results.md)）。
- ik_llama.cpp への小さなパッチ 4 つ（上流のコミットにそのまま当たることを確認済み。個別の速度の効果は未測定）。
- 2 つの走の全語彙の logits を比べる品質の道具（KL・1 位一致）。
- 同じ日の 2 回目の発見（窓の K の輪、GPU が止まる時間の内訳、計器の上乗せ、追加の語の型の問題、核の道の境目）: [docs/findings-2026-11-30.md](docs/findings-2026-11-30.md)。
- アイデアの記録（出典と状態つき）: [docs/ideas.md](docs/ideas.md)。

## まだ無いもの
基準を上回る全体の高速化、他の機材での結果、外の環境でそのまま動くベンチマークの手順。

## 測ったモデルと構成
- 構造は DeepSeek V4.1 Flash（公式の config）。
- 重みは、公式 `deepseek-ai/DeepSeek-V4.1-Flash-1017`（改訂 `08c8657f…`）を手元で一部変更した版（40 層の `attn_output_b` と `ffn_down_shexp`、計 80 テンソルが公式と異なる）を GGUF にした物です。公式のままの重みでの測定はこれからです。重みはここには含めません。
- 密は Q8_0、Expert は MXFP4。エンジンは ik_llama.cpp（上流 `c9643ae` ＋ 手元のパッチ）。温度 0。

## 基準
- 1 本の会話の生成（日本語、39 語の入力の後の 499 語）: **12.853 tokens/s**（77.80 ms/語）。この構成での実測です。

## 目標（未達成）
文脈 1M まで、出力を変えずに、1 本の会話で出力 1,000・入力 2,000 tokens/s。**探索の目標で、達成していません。** 今の実測は約 13 tokens/s です。

## AI エージェントの利用
実装と計測の多くは AI のコーディングエージェント（OpenAI Codex、Anthropic Claude Code、Antigravity 経由の Google Gemini）が行い、人間の著者が方針を決め、確かめています（[docs/ai-agents.md](docs/ai-agents.md)）。

## ライセンス
このリポジトリのコード（道具・パッチ）は MIT。ik_llama.cpp（MIT）への帰属は [NOTICE.md](NOTICE.md)。モデルの重みは含みません（DeepSeek の公開ライセンスは MIT）。
