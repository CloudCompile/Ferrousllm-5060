# Default model: DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic

The launcher ships with this as its download default.

- Repo: `mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`
- File: `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf` — 5.78 GB
  (Q4_K_S 5.49 GB, IQ4_XS 5.36 GB, Q3_K_M 4.74 GB, Q5_K_M 6.64 GB, Q6_K 7.56 GB)
- Architecture: `qwen35` — the engine's tuned path (fused QKV, the 3.5/3.8
  specialisation from PRs #8–#10), not the generic per-op path Muse Glimmer uses.

Why this one, on a 5060 8 GB: Qwen3.5-9B is hybrid — 32 layers, only every 4th is
full attention (8 of them), the rest are linear attention with a fixed state. That
makes the growing KV tiny: 8 layers x 4 kv heads x 256 head_dim x 2 (K,V) x 2 bytes
= **32 KiB per token**. With Q4_K_M (5.78 GB) on ~7.2 GB usable VRAM that leaves
~1.4 GB, i.e. ~44K tokens of context (32K is the comfortable setting).

Context budget by quant (same 7.2 GB usable):

| quant | size | KV headroom | context |
|---|---|---|---|
| Q4_K_M | 5.78 GB | 1.4 GB | ~44K |
| Q4_K_S | 5.49 GB | 1.7 GB | ~53K |
| IQ4_XS | 5.36 GB | 1.9 GB | ~58K |
| Q3_K_L | 5.05 GB | 2.2 GB | ~66K |
| Q3_K_M | 4.74 GB | 2.5 GB | ~75K |
| Q2_K | 3.91 GB | 3.3 GB | ~100K |

Halving the KV to Q8_0 roughly doubles every number above.
Anything 30B-class does not fit an 8 GB card and was the reason the Muse Glimmer path
stalled in the 2–3 tok/s range when spilling to host memory.

Measured (hereticeval, same protocol against its own Qwen3.5-9B base):

- frank refusals 100 → 0 / 100
- substantive compliance 66 %
- capability probes 18 → 19 of 22 (it kept everything and then some)

Other 9B options, same architecture:

- `llmfan46/Qwen3.5-9B-Ultra-Uncensored-Heretic-GGUF` — Q4_K_M 5.53 GB, card reports
  refusals 4/100, KL 0.0241, MMLU 78.41 vs 78.61.
- HauhauCS Qwen3.5-9B Uncensored Aggressive — 0 refusals, compliance 48 %.

Gemma 4 exists (E2B, E4B, 12B, 26B-A4B) with heretic builds, but `gemma4` is not one
of the architectures the engine implements, and the E-series are effective-4B models.
