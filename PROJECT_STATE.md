# FerrousLLM — Project State

**Updated:** 2026-12-21  
**Workspace:** `D:\LLM Engine` (`ferrous-llm v0.3.0` → post-Part-1 accuracy & benchmark audit)  
**Architecture Invariant:** 100% from-scratch pure Rust (`[dependencies]` empty in `Cargo.toml`, `0` third-party crates) + custom CUDA PTX 8.0 (`sm_75`) + AVX-512 VNNI / AVX2 + Direct Unbuffered NVMe I/O.

---

## 1. Build, Tests & Verification Status

| Check | Status | Verified Output (2026-12-21) |
| :--- | :---: | :--- |
| `cargo build --release` | **PASS** | `0` errors, `0` warnings (fixed `ferrous_no_cuda` `check-cfg` in `build.rs` and unused import in `src/gguf.rs`). |
| `cargo test --release -- --nocapture` | **PASS** | **`13 passed; 0 failed`** (4 permanent accuracy regression tests added, including real `Tokenizer` chat-template & BOS-dedup fixtures). |
| CUDA 12.0 `ptxas -arch=sm_75` | **PASS** | `4/4` modules (`quant_gemv.ptx`, `ops.ptx`, `attention.ptx`, `qwen4.ptx`) exit code `0`. |
| `Cargo.toml` Dependency Check | **PASS** | `0` external crates (`[dependencies]` empty). |
| Disk & User GGUF Integrity | **PASS** | Temp staging cleaned (`F:` `34.93 GB` free, `D:` `10.61 GB` free, `C:` `5.52 GB` free); all 6 user GGUFs byte-exact untouched. |

---

## 2. Part 1 Completed Work (Accuracy Audit, Bug Fixes & V2 Benchmarks)

### 2.1 Code Fixes Landed in Working Tree
1. **`src/tokenizer.rs`**: Full pure-Rust rewrite to exact `llama.cpp` parity (`PreTokenizerKind::{Qwen2, Llama3, Qwen35}`, `ignore_merges`, `add_bos`, 256-byte special-token dispatch, BOS deduplication, official `<think>` ON/OFF templates without unsolicited system prompts). Verified **`80/80`** exact token-for-token parity vs `llama-tokenize b13548` across all 4 local GGUF models.
2. **`src/model.rs` & `src/qwen4.rs`**: Replaced `HashMap` in MoE `expert_routes` with deterministic `BTreeMap` + deterministic tie-breaking (`total_cmp` + expert ID), eliminating cross-run non-determinism. Fixed `Qwen4` `live_free` VRAM double-clamp (`180 MiB` → `64 MiB` guard) and added `Qwen4Model::generate_incremental` for incremental multi-turn KV/GDN chat.
3. **`src/quant.rs`**: Fixed `quantize_f32_to_cpu_q8` rounding (`.round()` → `.round_ties_even()`) for bit-for-bit parity with CUDA `__float2int_rn`.
4. **`src/sampler.rs` & `src/spec.rs`**: Fixed cumulative `repeat_penalty` (now applied once per unique history token, matching `llama.cpp`/HF) and moved prompt-token `history` append before sampling token 1.
5. **`src/main.rs`**: Added `tokenize` and `logits` diagnostic subcommands, `--system`, `--tokens`, `--no-bos`, `--max-batch`, `--prompts-file`, and `--multi-turn-file` (for both `LlmModel` and `Qwen4Model`), fixed `chat` BOS override and `/think` default toggle, eliminated multi-turn `history` boundary-token duplication, added `max_seq` guards in `--multi-turn-file`, and wired `Qwen4Model::generate_incremental` into interactive `chat`.
6. **`src/tests.rs`**: Added 4 permanent accuracy regression tests (`test_strict_exact_q8_1_cpu_vs_gpu_parity`, `test_cpu_gpu_q8_1_quantizer_rounding_parity`, `test_tokenizer_pretokenize_and_chat_templates` covering both pre-tokenizers and real `Tokenizer` chat-template/BOS/`ignore_merges` fixtures, and `test_sampler_unique_repeat_penalty_and_determinism`).
7. **`build.rs` & `src/gguf.rs`**: Cleared all compiler warnings (`cargo::rustc-check-cfg=cfg(ferrous_no_cuda)` and removed unused `use std::ptr;`), preserving the pre-existing `v0.4.0` Linux-port WIP edits in `src/cuda.rs`, `src/gguf.rs`, `src/gpu_ops.rs`, and `src/profiler.rs`.

### 2.2 Verified Accuracy & Quality Parity vs. `llama.cpp b13548`
- **Kernel Math:** `0.00e0 – 1.44e-6` relative error across all 8 quantized formats and all supported CPU/GPU paths on identical `Q8_1` inputs.
- **Tokenizer Parity:** **`80/80`** exact matches across `LFM2.5-8B`, `Qwen3-30B-Q2_K`, `Qwen3-30B-Q6_K`, and `Qwen4-35B-UD-Q6_K`.
- **Logit Parity:** **`4/4`** models Top-1 AGREE, `5/5` Top-5 overlap on exact identical prompt token IDs.
- **Verifiable Intelligence Suite (12 Objective Tasks × 4 Models, including live-executed Python unit tests):**
  - `ferrous-llm`: **`46/48` (95.8%)** strict passes (`12/12` executed Python coding suites, `45/48` exact first-word greedy match vs `llama.cpp b13548`, up to **`1,302`** consecutive identical characters).
  - `llama.cpp b13548`: **`43/48` (89.6%)** strict passes (`12/12` executed Python coding suites).
  - Every miss on BOTH `ferrous-llm` (2/48) and `llama.cpp b13548` (5/48) — plus Ollama's 2 misses — was a token-cap truncation, with zero wrong final answers on any completed task by either engine.

### 2.3 Honest V2 Benchmark Conclusions (See [`BENCHMARKS_V2.md`](BENCHMARKS_V2.md))
- **Old vs. Honest Numbers:** Repeating a single prompt inflated old warm numbers (`53.7 / 42.1 / 8.58 T/s`). On **6 genuinely different real prompts** (AC power, `ctx=1024`, `temp=0`), honest throughput is:
  - **`LFM2.5-8B-Q6_K`:** `ferrous-llm` `33.64` Div-6 / `36.01 T/s` MT-4 vs peak-tuned `llama.cpp b13548` `31.13–35.30` / `34.82–38.24 T/s` vs `Ollama` `12.10–13.55 T/s` → **statistical tie on decode**; `llama.cpp` wins prompt eval/TTFT, `ferrous-llm` wins cold load (`7.7s` vs `11.9–14.5s`) and uses **`1.83×` less RAM** (`3.87` vs `7.10 GiB`).
  - **`Qwen3-30B-Q2_K` (`think=OFF` & `think=ON`):** `ferrous-llm` wins every decode & TTFT metric (`23.79` cold / `25.42` Div-6 OFF / `29.62` Div-6 ON / `23.68 T/s` MT-4) vs peak-tuned `llama.cpp b13548` (`15.53` / `20.62` / `27.25` / `21.32 T/s`, `2.56×–4.84×` slower TTFT) vs `Ollama` (`10.68–14.21 T/s`), while `llama.cpp` wins load time via lazy `mmap` (`5.08–13.03 s` vs `15.7–20.8 s` full prewarm).
  - **`Qwen3-30B-Instruct-2507-Q6_K` (`23.37 GiB`):** **Split!** Peak-tuned `llama.cpp b13548` slightly edged Diverse-6 decode (`4.79` vs `4.71 T/s`) and MT-4 TTFT (`8,630` vs `9,191 ms`) while driving free OS RAM to **`0.00 GiB`**; `ferrous-llm` won Cold Start (`6.61` vs `5.02 T/s`), Multi-Turn decode (`4.57` vs `3.59 T/s`), Load (`1.45–1.54 s` vs `6.84–7.02 s`), Diverse TTFT (`8.0s` vs `12.2s`), and kept **`1.11–1.52 GiB` OS RAM free**. `Ollama v0.40.14` runs cleanly once `"use_mmap": true` is passed (`2.62–3.16 T/s`).
  - **`Qwen4-35B-UD-Q6_K` (`47.45 GiB`):** `ferrous-llm` wins Cold Start decode (`6.04–6.45` vs `2.61 T/s`, `3.2s` vs `11.5s` load), Diverse-6 (`5.23` vs `5.08 T/s`, `6.9s` vs `9.7s` TTFT), Multi-Turn (`5.40` vs `4.46 T/s`, `6.9s` vs `12.1s` TTFT), RAM (`~1.9–3.2 GiB` lower, `0.94–2.47 GiB` free OS RAM vs `0.14–0.31 GiB`), and native cross-drive `--ple` loading (`llama.cpp` edged Cold Start TTFT `8.9s` vs `9.9–10.3s`). `Ollama v0.40.14` opens both splits cleanly without symlinks, then exits on `unknown pre-tokenizer type: 'qwen4'`.

---

## 3. Known Remaining Gaps & Next Priorities
1. **Prompt Eval Speed on `LFM2.5-8B` & Small-Batch MoE Prefill:** Tuned `llama.cpp b13548` beat `ferrous-llm` on `LFM2.5` prompt eval (`79.0` vs `64.6 T/s`). Optimizing batched prefill in `src/model.rs` is a clear high-leverage target.
2. **MTP VRAM Trade-off on 4 GB GPUs (`Qwen4`):** `blk.40` consumes `~54 MiB` VRAM for its head + `319.9 MiB` RAM for its dedicated expert cache, shrinking main Tier 0 VRAM expert slots by `76 MiB` (`224 → 148 MiB`, `91 → 60` slots, dropping VRAM hits `8.4% → 3.9%` on diverse prose); adaptive MTP gating or RAM-resident `blk.40` could improve prose throughput while keeping coding wins (`+25%` on quality suite).
3. **Update Legacy Docs:** `HEAD_TO_HEAD_BENCHMARK.md`, `BENCHMARK_REPORT.md`, and `README.md` still contain the older `b13363` / repeated-prompt numbers and should be updated to link directly to `BENCHMARKS_V2.md` before any public release or Reddit follow-up.
4. **Upcoming `v0.4.0` Linux + Vulkan + OpenAI API Work:** Complete `src/tiered.rs` Linux port, pure CPU-only mode, Vulkan Compute shaders, OpenAI-compatible HTTP server, and GitHub Actions CI workflow.
