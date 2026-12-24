# Qwen3.8-27B target

The fork's primary target is now **Qwen3.8-27B**, optionally the OrcaRouter
abliterated build, rather than Qwen4-35B-A3B.

## Why the switch

Qwen4-35B-A3B is 57.8B params with a 20.5B PLE table, so it only fits a machine with
32 GB+ of system memory at usable quality. On a 16 GB box the best case is 2-bit on a
third of the model. Qwen3.8-27B is a dense 27B: at 3 bits it fits and still behaves
like a normal 4-bit model.

## Model

| | |
|---|---|
| Base | `Qwen/Qwen3.8-27B` (Apache-2.0) |
| Abliterated | `orcarouter/Qwen3.8-27B-Uncensored` — capability within ±1.3 pts of base |
| GGUF deps | `orcarouter/Qwen3.8-27B-Uncensored-GGUF` (gated), or huihui's ladder |
| Arch | `qwen35` — 64 layers, hidden 5120, hybrid Gated DeltaNet (48 linear + 16 full attention), 262K context, MTP head, vision tower |
| Size | Q3_K_XL ≈ 13.3 GB, IQ4_XS ≈ 14.4 GB, Q4_K_M ≈ 16.6 GB |

## Engine path

`src/main.rs` already dispatches `qwen35` to `Qwen35Model`. Two changes were needed:

- **Split GGUFs** — `Qwen35Model::load` used `GgufFile::open`, which only reads shard 0.
  It now uses `open_all_splits`, so multi-file quants load.
- **Profile** — `apply_qwen35_profile` sets a 16K context default (the model is 262K
  native and the generic default is 2K) and reports that `--spec` is not wired into
  this loader.

## Quant recipe

`scripts/qwen4_recipe.py` now detects dense models and applies `DENSE`: attention,
GDN/SSM, embed/head and norms stay at Q5_K/F32, the wide FFN takes the cut to Q3_K.
That lands near 3.4 bpw — the same shape as a "Q3_K_XL" ladder entry.

## Gaps

- **No speculative decoding on the qwen35 path.** `Qwen35Model` has no MTP head forward,
  so the model's `mtp.*` tensors are unused and `--spec` is ignored.
- **No vision on this path.** The loader does not consume an `mmproj`.
- Abliteration is a weight edit; it is preserved by quantization but cannot be re-added
  after a full fine-tune on refusal-heavy data.
