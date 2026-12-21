# FerrousLLM Benchmarks V2 — Accuracy Parity, Bug Audit & Strict Apples-to-Apples Benchmarks

**Date:** 2026-12-21  
**Machine:** Windows 11 Home (`10.0.26300`), Intel Core i5-11260H (6C/12T, AVX-512 VNNI), **1×16 GiB Single-Channel DDR4-2667** (`15.73 GiB` usable), **NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` VRAM, Driver `610.60`)**, KIOXIA 512 GB NVMe SSD.  
**Power & Memory State During All Head-to-Head Speed Runs:** **AC Power (`BatteryStatus=2`, `100%` charge)**, `8.97–9.97 GiB` free physical RAM at start/end, sequential single-engine execution (never two engines running concurrently).

**Tested Engines (All Running Exact Same GGUF Files):**
| Engine | Exact Version & Build | Tuning Applied |
| :--- | :--- | :--- |
| **`ferrous-llm`** | Pure from-scratch Rust (`0` external crates in `Cargo.toml`) + custom CUDA PTX 8.0 (`sm_75`) + AVX-512 VNNI + Win32 Overlapped Direct I/O (`target\release\ferrous-llm.exe`, post-audit build) | Default production flags (`--ctx 1024 --threads 6 --temp 0 --repeat-penalty 1.0`). On `Qwen4-35B`, benchmarked BOTH `--spec none` (1-tok/step parity) and `--spec mtp --spec-k 3` (clearly labeled). |
| **`llama.cpp`** | Official **`b13548`** Windows CUDA 13.5 + AVX-512 Icelake (`ggml-cuda.dll` + `ggml-cpu-icelake.dll`) | Aggressively tuned across **47 configurations** using `b13548`'s GPU MoE expert cache (`--moe-cache-mib`, `--moe-cache-cpu-share`, `-lm none|mmap`, `-lzm on`, `-fa on`, `-np 1`), achieving **2×–3×** faster decode than legacy `-cmoe` / `-ncmoe` / `--moe-cache-fit`! |
| **`Ollama`** | Installed **`v0.40.14`** (`llamacpp` runner, `build 1 (39febd2ad)`) | Fair tuned config: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_GPU_OVERHEAD=256–512 MiB`, explicit **`"use_mmap": true`** (fixing Ollama's Windows `load_mode=none` OOM on 25 GB models!), exact raw chat-formatted prompts (`raw: true`), zero Windows symlinks. |

---

## Executive Summary & Honest Verdict (Did Results Flip?)

**Short answer: YES — properly tuning upstream `llama.cpp b13548` closed almost the entire old `4.8×–5.9×` decode gap and made steady-state diverse-prompt throughput a tight race on 3 of 4 models, even slightly edging `ferrous-llm` on one workload (`Qwen3-30B-Q6_K` Diverse-6 decode: `4.79` vs `4.71 T/s`). However, `ferrous-llm` still holds decisive real-world advantages in cold-start decode (`1.14×–2.31×` at strict 1-tok/step parity; `2.47×` with Qwen4 MTP `K=3`), Diverse-6 TTFT on 30B/35B models (`1.40×–4.84×` faster; note `llama.cpp` beat `ferrous-llm` on `LFM2.5` Cold/Diverse TTFT, `Qwen4` Cold TTFT `8,949` vs `10,290 ms`, `Qwen3-Q6_K` MT-4 TTFT `8,630` vs `9,191 ms`, and `Qwen3-Q2_K` load time), memory efficiency (`1.83×` lower RAM on `LFM2.5` and `0.94–1.64 GiB` free OS RAM preserved on 25–51 GB models where `llama.cpp`'s `mmap` hits `0.00–0.31 GiB` free RAM), and native cross-drive split loading.**

Every single legitimate Reddit critique was audited and resolved directly:

1. **Unfair Synthetic `llama-bench` vs. Real Prompts → FIXED.** All engines now run the exact same natural-language prompts (`llama-server /completion` SSE streaming, `Ollama /api/generate` NDJSON streaming, `ferrous-llm run / bench --prompts-file / --multi-turn-file`) with **100% verified identical prompt token counts** between `ferrous-llm` and `llama.cpp b13548` across every single prompt and model.
2. **Repeated-Prompt Cache Inflation → FIXED.** Zero repeated prompts anywhere in this report. Repeating the same prompt previously inflated `ferrous-llm` to `53.7 T/s` (`LFM2.5`), `42.1 T/s` (`Qwen3-Q2_K`), and `8.58 T/s` (`Qwen3-Q6_K`). On **6 genuinely different natural-language topics**, honest throughput is **`33.64 T/s`** (`LFM2.5`), **`25.42–29.62 T/s`** (`Qwen3-Q2_K`), **`4.71 T/s`** (`Qwen3-Q6_K`), and **`5.23 T/s`** (`Qwen4-35B`).
3. **Misattributed Ollama Failure on `Qwen4` (and `Qwen3-Q6_K`) → CORRECTED OPENLY.**
   - Reddit was **100% right** that the prior `D:\` `"No such file or directory"` failure on `Qwen4` was a Windows symlink/split-path issue, NOT an Ollama OOM bug. When both `Qwen4` splits are registered cleanly in Ollama without Windows symlinks via `/api/create` (`50 GB` manifest), Ollama `v0.40.14` opens `split.count = 2` cleanly — and then its bundled older `llama-server` (`39febd2ad`) exits with a real version/support error: `error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'`.
   - Furthermore, our prior claim that Ollama "crashes on load (OOM)" on `25.09 GB` `Qwen3-30B-Instruct-2507-Q6_K` was caused by Ollama disabling `mmap` by default on Windows (`sched.go:1183`). Passing `"use_mmap": true` lets Ollama `v0.40.14` load and run `Qwen3-30B-Q6_K` cleanly (`2.62–3.16 T/s`, `4/4` quality subset, `True` multi-turn recall).
4. **Reasoning (`<think>`) Mismatch → FIXED.** `LFM2.5-8B` runs in its native thinking mode on all 3 engines; `Qwen3-30B-Q2_K` is benchmarked in **BOTH** matched `think=OFF` AND matched `think=ON` modes across all 3 engines (confirming that `think=ON` runs ~17–32% faster than `think=OFF` on both `ferrous-llm` and `llama.cpp` due to higher MoE expert locality in CoT prose!).
5. **Untuned `llama.cpp` Baseline → FIXED (47-Config Sweep).** Upstream `llama.cpp b13548`'s newly merged GPU MoE cache (`--moe-cache-mib` + `--moe-cache-cpu-share`) boosts `llama.cpp` **2×–3×** over legacy `-cmoe` / `-ncmoe` / `--moe-cache-fit` (`LFM2.5`: `11.2 -> 31.1–35.3 T/s`, `Qwen3-Q2_K`: `7.2 -> 20.6–27.3 T/s`, `Qwen3-Q6_K`: `1.59 -> 4.79 T/s`, `Qwen4-35B`: `5.08 T/s` once staged in a unified directory).
6. **Unproven Accuracy & Intelligence → AUDITED, BUGS FIXED, & PROVEN.** We caught and fixed **5 real accuracy/determinism bugs** in `ferrous-llm` (including broken `LFM2.5`/`Qwen3` tokenization and `HashMap` routing non-determinism), achieved **`80/80` exact tokenizer parity**, **`4/4` Top-1 logit agreement**, **`0.00e0–1.44e-6` exact CPU/GPU kernel parity**, and **`46/48` strict passes** (vs `43/48` for `llama.cpp b13548`, with zero wrong final answers on completed tasks by either engine) across 12 objective math, **live-executed Python coding**, logic, and CS QA tasks on all 4 models.

---

## 1. Accuracy Audit & Bugs Found and Fixed (Before vs. After)

Before running a single V2 speed benchmark, we performed a full-path accuracy audit of `ferrous-llm` against `llama.cpp b13548` on the exact same GGUF files. We uncovered and fixed **5 genuine bugs** (plus 2 multi-turn/chat bugs caught during independent adversarial review):

| # | Subsystem & File | Bug Found During Audit | Fix Implemented | Before → After Proof |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Tokenizer & Chat Templates** (`src/tokenizer.rs`) | Missing per-architecture pre-tokenizer rules (1-digit splitting, contractions, whitespace runs), missing `ignore_merges` (`lfm2`/`qwen4`), missing `add_bos` default for `lfm2`, unsolicited default `"You are a helpful assistant."` system prompt, and mismatched `<think>` defaults. | Pure-Rust 7-branch pre-tokenizers (`Qwen2`, `Llama3`/`Lfm2`, `Qwen35`/`Qwen4`), `ignore_merges`, 256-byte special-token dispatch, BOS deduplication, exact official chat templates. | 20-case torture parity vs `llama-tokenize b13548`: `LFM2.5` `0/20 → 20/20`, `Qwen3-Q2_K` `11/20 → 20/20`, `Qwen3-Q6_K` `11/20 → 20/20`, `Qwen4` `20/20` (**`80/80` = 100.0% EXACT**). |
| 2 | **MoE Routing Determinism** (`src/model.rs`, `src/qwen4.rs`) | `HashMap<usize, Vec<(usize, f32)>>` in `expert_routes` used randomized `RandomState` hashing, changing floating-point reduction order across runs (`0.3–1.4` logit drift over 48 layers!). | Replaced with `BTreeMap` + deterministic tie-breaking (`total_cmp` + expert ID). | Cross-run greedy outputs and logits are now **100% bit-identical** across repeated runs. |
| 3 | **CPU vs. GPU `Q8_1` Rounding** (`src/quant.rs`) | `quantize_f32_to_cpu_q8` used Rust `.round()` (ties away from zero) while CUDA `__float2int_rn` uses IEEE round-to-nearest-even. | Switched to `.round_ties_even()`. | Bit-for-bit identical `Q8_1` bytes on all half-integer ties (`test_cpu_gpu_q8_1_quantizer_rounding_parity`). |
| 4 | **Cumulative `repeat_penalty`** (`src/sampler.rs`, `src/spec.rs`, `src/qwen4.rs`) | Applied `repeat_penalty` once per *occurrence* (`pen^k`) instead of once per *unique* token in history, and appended prompt tokens to `history` *after* sampling token 1. | Deduplicated `history[start..]` before penalizing and appended prompt tokens before sampling token 1. | Matches `llama.cpp`/HuggingFace semantics (`test_sampler_unique_repeat_penalty_and_determinism`). |
| 5 | **Qwen4 VRAM Double-Clamp, Incremental Chat & History Sync** (`src/qwen4.rs`, `src/main.rs`) | `live_free = f - 180 MiB` double-clamped VRAM slots on WDDM jitter; `Qwen4` lacked incremental multi-turn KV/GDN chat; `LlmModel` `/think` toggle defaulted `false`; multi-turn `history` could duplicate the boundary token when feeding an un-cached final token. | Reduced `live_free` guard to `64 MiB`, wired `Qwen4Model::generate_incremental`, fixed `/think` default for thinking models, added `history.pop()` deduplication + `max_seq` guard in `--multi-turn-file`. | Restored VRAM slots cleanly; all 4 models pass 4-turn `Kestrel-7` incremental KV/GDN recall cleanly. |

### 1.1 Automated Regression Test Suite (`cargo test --release -- --nocapture`)
All **13 unit tests pass** (`0` compiler warnings, `0` external crates in `Cargo.toml`, and `4/4` generated `.ptx` modules validated with CUDA 12.0 `ptxas.exe -arch=sm_75`):
- **Exact `Q8_1` CPU vs. GPU Kernel Parity (`test_strict_exact_q8_1_cpu_vs_gpu_parity`):** Across all 8 quantized formats (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`) and all supported execution paths (`2-row VNNI`, `multi B=1/4/9`, `CUDA B=1/4/9`, `batched MoE`, `indirect graphed MoE`), max relative error on identical `Q8_1` bytes is **`0.00e0 – 1.44e-6`** (literal FP32 machine epsilon; unsupported MoE-kernel formats explicitly reported as `n/a`).
- **Tokenizer & Chat Template Regression (`test_tokenizer_pretokenize_and_chat_templates`):** Verifies all 3 pre-tokenizer families (`Llama3`, `Qwen2`, `Qwen35`), `ignore_merges` (`true` vs `false`), `add_bos`, BOS deduplication, and exact `format_chat_ex` / `format_chat_followup_ex` outputs for `LFM2`, `Qwen3` (thinking vs non-thinking), and `Qwen4`.
- **Qwen4 Kernel Suite:** Hyper-Connections (`0.00e0`), GDN + Conv + zero-copy rollback (`0.00e0`), PLE + dilated conv + rollback (`0.00e0`), FullAttn HD=256 (`1.58e-4`), live GDDR6 bandwidth `179.6 GB/s` (`Q8_0`) / `174.1 GB/s` (`Q6_K`).

### 1.2 Live Logit Parity vs. `llama.cpp b13548` (Exact Identical Prompt Token IDs)
| Model | Prompt Token Parity | Top-1 Token Agreement | Top-1 Logit Diff | Top-5 Overlap | Top-10 Overlap | Mean Top-10 Logit Diff |
| :--- | :---: | :---: | ---: | :---: | :---: | ---: |
| **`LFM2.5-8B-A1B-Q6_K`** | `20/20` (100%) | **AGREE** (`<think>`) | `0.0000` | `5/5` (exact order) | `10/10` | `0.1548` (GPU) / `0.2088` (CPU) |
| **`Qwen3-30B-A3B-Q2_K`** | `20/20` (100%) | **AGREE** (`**`) | `0.0584` | `5/5` | `10/10` | `1.89`* |
| **`Qwen3-30B-Instruct-2507-Q6_K`** | `20/20` (100%) | **AGREE** (`To`) | `0.0003` | `5/5` (exact order) | `10/10` | `0.2152` (GPU) / `0.2647` (CPU) |
| **`Qwen4-35B-A3B-UD-Q6_K`** | `20/20` (100%) | **AGREE** (`##`) | `0.0269` | `5/5` | `9/10` | `0.3691` |

*\*On 2.5-bit `Q2_K`, even `llama.cpp` shifts ~1–2 logits internally between `-fa off` and `-fa on` due to FP32/FP16 accumulation sensitivity; Top-10 ranking remained `10/10` identical.*

---

## 2. Verifiable Intelligence & Output Quality Scorecard

To prove intelligence and answer quality (not just fast text), all engines ran **12 objective, programmatically graded tasks** (`temp=0.0`, `repeat_penalty=1.0`, `ctx=1024`, exact matched prompt token IDs between `ferrous-llm` and `llama.cpp b13548`; note Ollama's `raw: true` prepended `+1` extra BOS token on `LFM2.5` only) spanning:
- **Math (3):** `M1_arith` (`17*23+145 = 536`), `M2_word` (two-segment train average speed = `66.67 km/h`), `M3_mod` (`(2^10 + 3^5) mod 13 = 6`).
- **Live-Executed Python Coding (3):** `C1_prime` (`is_prime` tested on 12 edge cases including `-5, 0, 1, 2, 25, 7919`), `C2_twosum` (4 test cases including duplicates & negatives), `C3_rle` (6 test cases including `""` and `"aabaa"`). **Every code block was extracted and executed via Python subprocess assertions.**
- **Logic & Reasoning (3):** `R1_order` (height ordering → `Alice`), `R2_lily` (doubling lily pad → `47`), `R3_calendar` (Jan 1 Wed → Feb 1 `Saturday`).
- **Factual & Systems CS QA (3):** `Q1_http` (`429`), `Q2_chem` (Gold atomic number `79`), `Q3_cs` (binary search worst-case `O(log n)`).

**Per-Model Token Budgets & Strict Zero-False-Positive Grading Policy:** Any thinking response that failed to close `</think>` before the token cap was graded **FAIL** (zero credit for intermediate reasoning text). Budgets: `LFM2.5-8B` (`384` base + `768` top-up on `M2/M3/R1/R3` that hit 384 inside `<think>`), `Qwen3-30B-Q2_K` `think=OFF` (`224` base + `384` top-up on `M3_mod`), `Qwen3-30B-Q2_K` `think=ON` (`768`), `Qwen3-30B-Instruct-2507-Q6_K` (`288`), and `Qwen4-35B-UD-Q6_K` (`288`). Raw outputs and verdicts are archived in `benchmarks/raw_logs_v2/quality/{quality_part5a.json, quality_part5b.json, qwen4_llama_exact_tpl.json}`.

| Model (Exact Same GGUF & Prompt Tokens) | `ferrous-llm` | `llama.cpp b13548` | `Ollama v0.40.14` | Executed Python Coding (`ferrous` / `llama.cpp`) | Exact Prompt Token Match (`ferrous` vs `llama.cpp`) | Exact First-Word Greedy Match | Max Verbatim Identical Prefix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`LFM2.5-8B-A1B-Q6_K`** *(native `think=ON`)* | **`12/12`** | `11/12` *(R1 trunc)* | `11/12` *(C2 trunc)* | **`3/3`** / **`3/3`** | **`12/12`** | **`12/12`** | **`1,302 chars`** |
| **`Qwen3-30B-A3B-Q2_K`** *(`think=OFF`)* | **`12/12`** | `11/12` *(M3 trunc)* | `11/12` *(M3 trunc)* | **`3/3`** / **`3/3`** | **`12/12`** | **`11/12`** | **`450 chars`** |
| **`Qwen3-30B-Instruct-2507-Q6_K`** | **`11/12`** *(M3 trunc)* | `10/12` *(M3, R3 trunc)* | `4/4` *(4-task subset)* | **`3/3`** / **`3/3`** | **`12/12`** | **`11/12`** | **`679 chars`** |
| **`Qwen4-35B-A3B-UD-Q6_K`** *(`think=OFF`, `--spec none`)* | **`11/12`** *(M2 trunc)* | **`11/12`** *(M2 trunc)* | N/A *(pre-tok `'qwen4'`)* | **`3/3`** / **`3/3`** | **`12/12`** | **`11/12`** | **`866 chars`** |
| **`Qwen4-35B-A3B-UD-Q6_K`** *(`think=OFF`, `--spec mtp K=3`)* | **`11/12`** *(M2 trunc)* | *(see above)* | N/A | **`3/3`** | **`12/12`** | — | *(5/12 verbatim vs `--spec none`, same 11/12 answers)* |
| **4-Model Primary Total (`48` tasks)** | **`46/48` (95.8%)** | **`43/48` (89.6%)** | — | **`12/12` (100%)** / **`12/12`** | **`48/48` (100%)** | **`45/48` (93.8%)** | **Up to `1,302 chars`** |

*Notes:*
- **All misses across BOTH `ferrous-llm` (2/48) AND `llama.cpp b13548` (5/48) — as well as Ollama's 2 misses — were token-cap truncations** (zero mathematically or logically wrong final answers on any completed task by either `ferrous-llm` or `llama.cpp b13548`). On `Qwen4` `M2_word`, **both** engines produced **866 consecutive identical characters** right up to `*   $45` at token `288`.
- On the 4-task `Qwen3-30B-Q2_K` **`think=ON`** subset (`768`-token cap), all 3 engines exhibited identical long-CoT behavior (`ferrous-llm` `1/4`, `llama.cpp` `2/4`, `Ollama` `1/4`, `4/4` exact first-word match, up to `382` identical chars inside `<think>`, with `M3_mod` and `C1_prime` exceeding `768` CoT tokens on all 3 engines).
- On `Qwen4` `--spec mtp K=3` vs `--spec none`, all 12 tasks achieved the **exact same 11/12 pass/fail outcomes** and identical answers (`5/12` character-for-character identical; on the other 7, `blk.40` slightly changed which experts sat in VRAM vs RAM across consecutive prompts, shifting ~`1e-6` FP32 tie-breaks into minor formatting/wording variations after `0–531` identical characters — specifically `M3_mod` diverged at char 0 between `"Step 1:"` and `"**Step 1:**"` while reaching the exact same answer `6`, and the other 6 matched `42–531` chars verbatim).

---

## 3. Aggressive `llama.cpp b13548` Tuning Sweep (47 Configs) & Fair Ollama Setup

To genuinely try to make `llama.cpp` beat `ferrous-llm`, we swept **47 configurations** of official `llama.cpp b13548` across `-cmoe`, `-ncmoe`, `--moe-cache-fit`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `-lm none|mmap|dio`, `-lzm on`, `-ctk q8_0`, and `-t 6|10` on two different real prompts (`P1`, `P2`; decode limits: `96/96` tok on `LFM2.5`, `83–91 (EOS)/96` tok on `Qwen3-Q2_K`, `64/64` tok on `Qwen3-Q6_K`, `48/48` tok on `Qwen4-35B`; raw logs in `benchmarks/raw_logs_v2/tuning/`).

**Critical Discovery:** On Windows 4 GB VRAM / 16 GB RAM laptops, `--moe-cache-fit` defaults `--moe-cache-cpu-share 0.00`, causing severe PCIe upload stalls on unpinned mmap misses (`4.8–7.7 T/s` on `Qwen3-Q2_K`, `1.35–1.59 T/s` on `Qwen3-Q6_K`). Explicitly sizing `--moe-cache-mib` right up to VRAM headroom **and raising `--moe-cache-cpu-share` to `0.50` (`-lm none`) or `0.95–0.99` (`-lm mmap`)** sped up `llama.cpp b13548` by **2.1×–4.6×**!

| Model | Selected Representative Configs Tested in `llama.cpp b13548` | Decode `P1` / `P2` (T/s) | Prompt Eval `P1` / `P2` (T/s) | Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **`LFM2.5-8B-Q6_K`** *(14 configs, 96/96 tok)* | `-cmoe -lm mmap -t 6` (baseline CPU MoE) | `9.32` / `9.36` | `24.8` / `56.8` | Baseline |
| | `-ncmoe 14 -t 6` (layer offload) | `26.29` / `23.87` | `43.6` / `96.2` | Legacy best |
| | `--moe-cache-fit -fitt 256` (auto fit) | `26.83` / `24.63` | `24.1` / `48.9` | Under-tuned `cpu-share=0` |
| | **`-cmoe --moe-cache-mib 2850 --moe-cache-cpu-share 0.5 -t 6 -lm none`** | **`42.77` / `44.87`** | `42.6` / `98.7` | **WINNER (`4.6×`–`4.8×` vs `-cmoe`)** |
| **`Qwen3-30B-Q2_K`** *(17 configs, 83–91/96 tok)* | `-cmoe -lm mmap -t 6` | `9.22` / `7.29` | `6.1` / `20.0` | Baseline |
| | `--moe-cache-fit -fitt 256` | `7.70` / `4.75` | `7.4` / `8.4` | Slow (`cpu-share=0`) |
| | `-ncmoe 38 -t 6` | `12.72` / `8.52` | `3.5` / `18.0` | Legacy layer offload |
| | `--moe-cache-mib 2200 --moe-cache-cpu-share 0.5 -lm none` / `-lm dio` | **OOM / alloc err** | — | Exceeds free RAM / buffer limit |
| | **`-cmoe --moe-cache-mib 2300 --moe-cache-cpu-share 0.95 -t 6 -lm mmap`** | **`26.44` / `19.62`** | `15.3` / `48.7` | **WINNER (`2.7×`–`2.9×` vs `-cmoe`)** |
| **`Qwen3-30B-Q6_K`** *(9 configs, 64/64 tok)* | `-cmoe -lm mmap -t 6` | `2.27` / `2.08` | `1.3` / `2.1` | Baseline |
| | `--moe-cache-fit -fitt 256` | `1.59` / `1.35` | `2.3` / `3.3` | Slower than `-cmoe` |
| | `--moe-cache-mib 2000 --moe-cache-cpu-share 0.5 -lm dio` | `1.93` / `1.75` | `2.2` / `2.6` | `-lm dio` slower here |
| | **`-cmoe --moe-cache-mib 2200 --moe-cache-cpu-share 0.99 -t 6 -lm mmap`** | **`4.79` / `3.77`** | `1.3` / `2.4` | **WINNER (`1.8×`–`2.1×` vs `-cmoe`)** |
| **`Qwen4-35B-UD-Q6_K`** *(7 configs, 48/48 tok)* | `-cmoe -lzm on -lm mmap -t 6` | `4.25` / `3.65` | `1.7` / `1.8` | Slow 22.9s TTFT |
| | `--moe-cache-fit -lzm on` | `2.30` / `2.17` | `5.2` / `6.1` | Slow (`cpu-share=0`) |
| | **`-cmoe --moe-cache-mib 450 --moe-cache-cpu-share 0.95 -lzm on -lm mmap -t 10`** | **`4.19` / `4.87`** | `4.5` / `5.4` | **WINNER (best TTFT + P2 dec)** |

### Fair Ollama `v0.40.14` Resolution (Zero Symlinks + `use_mmap=true`)
- All 5 GGUF files were registered in an isolated `OLLAMA_MODELS=F:\bench_tools\ollama_models` store using 0-byte NTFS hardlinks (`OLLAMA_NOPRUNE=1`) and zero Windows symlinks.
- **`Qwen3-30B-Instruct-2507-Q6_K` (`25.09 GB`):** Ollama `v0.40.14` disables `mmap` by default on Windows (`sched.go:1183`), causing its prior `CUDA_Host` OOM crash. Passing `"use_mmap": true` + `OLLAMA_GPU_OVERHEAD=536870912` completely fixes the crash and lets Ollama run `25.09 GB` Q6_K cleanly (`2.62–3.16 T/s`).
- **`Qwen4-35B-A3B-UD-Q6_K` (`50.95 GB`):** Registering both split blobs via `/api/create` (`50 GB` manifest) without symlinks allowed Ollama to open `split.count = 2` cleanly — proving the prior `D:\` error was indeed a Windows symlink issue, NOT an Ollama split/OOM failure. Ollama `v0.40.14`'s bundled `llama-server` (`39febd2ad`) then exited with `unknown pre-tokenizer type: 'qwen4'` (version predates upstream `qwen4` support).

---

## 4. Strict Apples-to-Apples Real-World Speed & Memory Benchmarks

**Protocol (All Engines Identical):**
- **Power:** AC Power (`BatteryStatus=2`, `100%` charge) start-to-finish across all runs (`speed_part6a.json`, `speed_part6b.json`).
- **Common settings:** `ctx=1024`, `temp=0.0`, `repeat_penalty=1.0`, exact matched natural-language prompts & chat templates (`100%` exact prompt token count match between `ferrous-llm` and `llama.cpp b13548` on every single prompt; note Ollama's `raw: true` prepended `+1` extra BOS token on `LFM2.5` only and matched `100%` on all `Qwen3` runs).
- **Workload A (Cold Start):** Brand-new process, 1 real prompt (`max_tokens=128` on 8B/30B-Q2_K; `96` on 30B-Q6_K/35B-Q6_K). **Total Load Time** includes prewarm + CUDA graph capture (`ferrous-llm`'s `Total ready` line, never header-only).
- **Workload B (Diverse 6-Prompt):** **6 completely different real topics** (virtual memory/TLB, Python merge-two-sorted-lists, thermodynamics, B-tree vs hash DB indexes, Rust borrow checker, Treaty of Westphalia) in one persistent session with **KV cache reset between every prompt** (`cache_prompt: false` in `llama.cpp`, `reset_kv=true` in `ferrous-llm`). **Zero repeated prompts.**
- **Workload C (4-Turn Conversation):** Coherent 4-turn conversation reusing KV cache across turns (`--multi-turn-file` / `cache_prompt: true`), automatically verifying Turn-4 recall of 3 facts from Turn 1 (`Kestrel-7`, UDP port `9142`, `250 ms` batch interval). **Every single engine on every single model passed Turn-4 recall (`True`)!** *(Note: Ollama's `MT-4` `Total Load` is marked `—` because the harness did not record a top-level `load_s` field on multi-turn Ollama runs.)*
- **Steady Decode T/s:** Identical formula on all 3 engines — decode throughput over tokens `6..N` (excluding cold tokens `1..5`), computed natively in `ferrous-llm` and from per-token SSE/NDJSON timestamps in `llama.cpp` and `Ollama`. *(Bold values in Tables 4.1–4.4 always mark the single best metric per workload group.)*
- **Memory & Thermals:** Sampled every `250 ms` via `nvidia-smi` (Peak VRAM & Peak GPU Temp) and Win32 `GetProcessMemoryInfo` (full process tree Working Set / Peak WS) + `GlobalMemoryStatusEx` (Min System Free Physical RAM).

### 4.1 `LFM2.5-8B-A1B-Q6_K` (`6.48 GiB`, native `think=ON`, `max_tokens=128` A/B, `192` C)
| Workload | Engine | Total Load | TTFT | Prompt Eval | Overall Decode | Steady Decode (6+) | Peak VRAM | Peak RAM | Min Free OS RAM | Peak GPU Temp | Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Cold Start** | **`ferrous-llm`** | **`7.78 s`** | `1,038 ms` | `27.9 T/s` | **`27.94 T/s`** | **`29.41 T/s`** | `3,315 MiB` | **`3,860 MiB`** | **`5.25 GiB`** | **`58 °C`** | — |
| | `llama.cpp b13548` (tuned) | `11.92 s` | **`682 ms`** | **`43.6 T/s`** | `24.47 T/s` | `24.26 T/s` | `3,691 MiB` | `7,101 MiB` | `2.56 GiB` | `68 °C` | — |
| | `Ollama v0.40.14` | `10.14 s` | `1,052 ms` | `28.5 T/s` | `12.47 T/s` | `12.37 T/s` | **`2,426 MiB`** | `6,754 MiB` | `3.13 GiB` | `64 °C` | — |
| **Diverse 6-Prompt** | **`ferrous-llm`** | `7.66 s` | `528 ms` | `64.6 T/s` | **`33.64 T/s`** | **`33.93 T/s`** | `3,315 MiB` | **`3,870 MiB`** | **`5.24 GiB`** | `65 °C` | — |
| | `llama.cpp b13548` (tuned)* | `13.70 s` | **`392 ms`** | **`79.0 T/s`** | `31.13 T/s`* | `30.90 T/s`* | `3,691 MiB` | `7,097 MiB` | `2.58 GiB` | `72 °C` | — |
| | `Ollama v0.40.14` | **`7.06 s`** | `629 ms` | `49.0 T/s` | `12.10 T/s` | `11.95 T/s` | **`2,512 MiB`** | `7,172 MiB` | `1.06 GiB` | **`64 °C`** | — |
| **4-Turn Chat**† | **`ferrous-llm`** | **`7.60 s`** | **`688 ms`** | — | **`36.01 T/s`** | **`36.33 T/s`** | `3,315 MiB` | **`3,861 MiB`** | **`5.66 GiB`** | `69 °C` | **PASS**† |
| | `llama.cpp b13548` (tuned)* | `14.48 s` | `910 ms` | — | `34.82 T/s`* | `34.89 T/s`* | `3,732 MiB` | `7,039 MiB` | `2.51 GiB` | `73 °C` | **PASS**† |
| | `Ollama v0.40.14` | — | `1,151 ms` | — | `13.55 T/s` | `13.46 T/s` | **`2,511 MiB`** | `6,824 MiB` | `1.57 GiB` | **`63 °C`** | **PASS**† |

*\*Variance transparency: In a back-to-back earlier run on the same hardware, `llama.cpp b13548` reached `35.30 T/s` (Diverse-6) and `38.24 T/s` (MT-4) vs `ferrous-llm`'s `34.05` / `35.73 T/s`, and finished the 12-task quality suite faster (`94.5s` vs `116.9s` wall time). Verdict on `LFM2.5-8B`: **statistical tie on decode (~±7%)**; `llama.cpp b13548` wins prompt eval/TTFT (`79` vs `65 T/s`), while `ferrous-llm` wins cold load (`7.7s` vs `11.9–14.5s`), uses **`1.83×` less RAM** (`3.87` vs `7.10 GiB`), and `376 MiB` less VRAM than `llama.cpp`.*  
*†Note on `LFM2.5` MT-4 recall: Because `LFM2.5-8B` is a native thinking model and Turn 4 was capped at `192` tokens, all 3 engines recalled `Kestrel-7`, `9142`, and `250` identically inside their `<think>` chain before closing `</think>`.*

### 4.2 `Qwen3-30B-A3B-Q2_K` (`10.49 GiB`, Matched `think=OFF` AND `think=ON`)
| Mode & Workload | Engine | Total Load | TTFT | Prompt Eval | Overall Decode | Steady Decode (6+) | Peak VRAM | Peak RAM | Min Free OS RAM | Peak GPU Temp | Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`think=OFF` Cold Start** *(128 tok)* | **`ferrous-llm`** | `15.72 s` | **`1,613 ms`** | **`20.5 T/s`** | **`23.79 T/s`** | **`25.72 T/s`** | `3,415 MiB` | **`8,016 MiB`** | `1.55 GiB` | `67 °C` | — |
| | `llama.cpp b13548` (tuned) | **`13.03 s`** | `6,644 ms` | `5.0 T/s` | `15.53 T/s` | `18.38 T/s` | `3,501 MiB` | `8,032 MiB` | `1.40 GiB` | `66 °C` | — |
| | `Ollama v0.40.14` | `15.35 s` | `9,800 ms` | `3.4 T/s` | `10.68 T/s` | `10.68 T/s` | **`2,585 MiB`** | `8,156 MiB` | **`2.38 GiB`** | **`63 °C`** | — |
| **`think=OFF` Diverse 6-Prompt** *(128 tok)* | **`ferrous-llm`** | `15.89 s` | **`1,019 ms`** | **`33.6 T/s`** | **`25.42 T/s`** | **`25.88 T/s`** | `3,415 MiB` | **`8,028 MiB`** | **`1.46 GiB`** | `71 °C` | — |
| | `llama.cpp b13548` (tuned) | `8.84 s` | `4,927 ms` | `24.3 T/s` | `20.62 T/s` | `21.46 T/s` | `3,505 MiB` | `10,277 MiB` | `0.57 GiB` | `71 °C` | — |
| | `Ollama v0.40.14` | **`8.80 s`** | `1,801 ms` | `30.3 T/s` | `13.35 T/s` | `13.32 T/s` | **`2,585 MiB`** | `10,243 MiB` | `0.64 GiB` | **`65 °C`** | — |
| **`think=OFF` 4-Turn Chat** *(128 tok)* | **`ferrous-llm`** | `20.78 s` | **`1,255 ms`** | — | **`23.68 T/s`** | **`23.99 T/s`** | `3,415 MiB` | **`8,015 MiB`** | **`1.46 GiB`** | `69 °C` | **PASS** |
| | `llama.cpp b13548` (tuned) | **`5.08 s`** | `3,480 ms` | — | `21.32 T/s` | `21.99 T/s` | `3,503 MiB` | `9,487 MiB` | `1.11 GiB` | `68 °C` | **PASS** |
| | `Ollama v0.40.14` | — | `3,161 ms` | — | `14.21 T/s` | `14.07 T/s` | **`2,587 MiB`** | `9,740 MiB` | `0.74 GiB` | **`66 °C`** | **PASS** |
| **`think=ON` Diverse 6-Prompt** *(160 tok)* | **`ferrous-llm`** | `15.70 s` | **`836 ms`** | **`35.8 T/s`** | **`29.62 T/s`** | **`30.09 T/s`** | `3,415 MiB` | **`8,025 MiB`** | **`2.33 GiB`** | `73 °C` | — |
| | `llama.cpp b13548` (tuned) | **`9.89 s`** | `2,140 ms` | `26.2 T/s` | `27.25 T/s` | `27.86 T/s` | `3,505 MiB` | `9,592 MiB` | `0.25 GiB` | `70 °C` | — |
| | `Ollama v0.40.14` | `14.64 s` | `1,486 ms` | `30.0 T/s` | `13.03 T/s` | `13.09 T/s` | **`2,585 MiB`** | `9,532 MiB` | `0.25 GiB` | **`64 °C`** | — |

*Verdict on `Qwen3-30B-Q2_K`: **`ferrous-llm` wins decode and TTFT across every workload** (`1.53×` cold decode, `1.23×` diverse `think=OFF`, `1.09×` diverse `think=ON`, `2.56×–4.84×` faster TTFT) and uses **`1.44–2.20 GiB` lower RAM on multi-prompt & multi-turn runs** (Cold Start RAM tied at `8,016` vs `8,032 MiB`), keeping `1.46–2.33 GiB` free OS RAM vs `0.25–0.57 GiB` on `llama.cpp`. Conversely, **`llama.cpp b13548` wins load time decisively** via lazy `mmap` (`5.08–13.03 s` vs `ferrous-llm`'s `15.7–20.8 s` full sequential prewarm).*

### 4.3 `Qwen3-30B-A3B-Instruct-2507-Q6_K` (`23.37 GiB`, NVMe-Streaming, `max_tokens=96`)
| Workload | Engine | Total Load | TTFT | Prompt Eval | Overall Decode | Steady Decode (6+) | Peak VRAM | Peak RAM | Min Free OS RAM | Peak GPU Temp | Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Cold Start** | **`ferrous-llm`** | **`1.47 s`** | **`13,793 ms`** | **`2.10 T/s`** | **`6.61 T/s`** | **`7.35 T/s`** | `3,415 MiB` | **`8,006 MiB`** | **`1.52 GiB`** | **`60 °C`** | — |
| | `llama.cpp b13548` (tuned) | `7.02 s` | `17,621 ms` | `1.65 T/s` | `5.02 T/s` | `5.50 T/s` | `3,776 MiB` | `9,925 MiB` | `0.03 GiB` | `65 °C` | — |
| | `Ollama v0.40.14` (`use_mmap`) | `17.91 s` | `16,272 ms` | `1.78 T/s` | `3.16 T/s` | `3.25 T/s` | **`2,485 MiB`** | `9,681 MiB` | `0.15 GiB` | `62 °C` | — |
| **Diverse 6-Prompt** | `ferrous-llm` | **`1.54 s`** | **`8,021 ms`** | **`3.87 T/s`** | `4.71 T/s` | `4.94 T/s` | `3,415 MiB` | **`8,430 MiB`** | **`1.11 GiB`** | `64 °C` | — |
| | **`llama.cpp b13548` (tuned)** | `6.86 s` | `12,243 ms` | `2.42 T/s` | **`4.79 T/s`** | **`5.07 T/s`** | `3,743 MiB` | `10,582 MiB` | `0.00 GiB` | `64 °C` | — |
| | `Ollama v0.40.14` (`use_mmap`) | `17.43 s` | `11,621 ms` | `2.60 T/s` | `2.86 T/s` | `2.88 T/s` | **`2,485 MiB`** | `11,705 MiB` | `0.12 GiB` | **`63 °C`** | — |
| **4-Turn Chat** | **`ferrous-llm`** | **`1.45 s`** | `9,191 ms` | — | **`4.57 T/s`** | **`4.63 T/s`** | `3,415 MiB` | **`8,211 MiB`** | **`1.40 GiB`** | `64 °C` | **PASS** |
| | `llama.cpp b13548` (tuned) | `6.84 s` | **`8,630 ms`** | — | `3.59 T/s` | `3.93 T/s` | `3,739 MiB` | `9,920 MiB` | `0.18 GiB` | `64 °C` | **PASS** |
| | `Ollama v0.40.14` (`use_mmap`) | — | `19,398 ms` | — | `2.62 T/s` | `2.61 T/s` | **`2,485 MiB`** | `11,686 MiB` | `0.23 GiB` | **`63 °C`** | **PASS** |

*Verdict on `Qwen3-30B-Q6_K`: **Split decision!** Peak-tuned `llama.cpp b13548` jumped `3×` over old `b13363` (`1.59 → 4.79 T/s`) and **slightly edged `ferrous-llm` on Diverse-6 decode (`4.79` vs `4.71 T/s`, `+1.7%`) and MT-4 TTFT (`8,630` vs `9,191 ms`)** — by letting Windows `mmap` consume **100% of free OS RAM (`0.00 GiB` free!)**. Meanwhile, `ferrous-llm` still wins Cold Start (`6.61` vs `5.02 T/s`, `+32%`), Multi-Turn decode (`4.57` vs `3.59 T/s`, `+27%`), Load (`1.45–1.54 s` vs `6.84–7.02 s`, `4.6×`), Diverse TTFT (`8.0s` vs `12.2s`, `1.53×`), and keeps **`1.11–1.52 GiB` OS RAM free** via unbuffered Direct I/O.*

### 4.4 `Qwen4-35B-A3B-UD-Q6_K` (`47.45 GiB` / `50.95 GB`, `think=OFF`, `max_tokens=96`)
*Both engines read the exact same unified folder (`F:\bench_tools\qwen4_unified\`) on the same NVMe partition for strict I/O fairness. Ollama `v0.40.14` is N/A (`unknown pre-tokenizer type: 'qwen4'`).*

| Workload | Engine | Total Load | TTFT | Prompt Eval | Overall Decode | Steady Decode (6+) | Peak VRAM | Peak RAM | Min Free OS RAM | Peak GPU Temp | Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Cold Start** | `ferrous-llm` (`--spec none`) | **`3.16 s`** | `10,290 ms` | `4.28 T/s` | `6.04 T/s` | `6.17 T/s` | **`3,439 MiB`** | `8,765 MiB` | `1.64 GiB` | **`63 °C`** | — |
| | **`ferrous-llm` (`--spec mtp K=3`)** | `3.80 s` | `9,946 ms` | `4.42 T/s` | **`6.45 T/s`** | **`6.68 T/s`** | `3,483 MiB` | **`8,457 MiB`** | **`2.08 GiB`** | **`63 °C`** | — |
| | `llama.cpp b13548` (tuned) | `11.47 s` | **`8,949 ms`** | **`4.93 T/s`** | `2.61 T/s` | `2.64 T/s` | `3,548 MiB` | `10,443 MiB` | `0.31 GiB` | `64 °C` | — |
| **Diverse 6-Prompt** | **`ferrous-llm` (`--spec none`)** | `3.37 s` | **`6,915 ms`** | **`6.55 T/s`** | **`5.23 T/s`** | `5.28 T/s` | **`3,439 MiB`** | `9,367 MiB` | **`1.06 GiB`** | **`64 °C`** | — |
| | `ferrous-llm` (`--spec mtp K=3`) | **`2.92 s`** | `7,687 ms` | `5.82 T/s` | `5.21 T/s` | **`5.31 T/s`** | `3,485 MiB` | **`8,899 MiB`** | `0.94 GiB` | `65 °C` | — |
| | `llama.cpp b13548` (tuned) | `7.89 s` | `9,697 ms` | `4.78 T/s` | `5.08 T/s` | `5.19 T/s` | `3,548 MiB` | `11,310 MiB` | `0.14 GiB` | `65 °C` | — |
| **4-Turn Chat** | **`ferrous-llm` (`--spec none`)** | `5.92 s` | **`6,871 ms`** | — | **`5.40 T/s`** | **`5.50 T/s`** | **`3,439 MiB`** | `8,897 MiB` | `1.27 GiB` | **`64 °C`** | **PASS** |
| | `ferrous-llm` (`--spec mtp K=3`) | **`3.90 s`** | `7,039 ms` | — | `5.09 T/s` | `5.28 T/s` | `3,481 MiB` | **`7,594 MiB`** | **`2.47 GiB`** | **`64 °C`** | **PASS** |
| | `llama.cpp b13548` (tuned) | `8.13 s` | `12,119 ms` | — | `4.46 T/s` | `4.71 T/s` | `3,548 MiB` | `10,815 MiB` | `0.15 GiB` | **`64 °C`** | **PASS** |

*Verdict on `Qwen4-35B-UD-Q6_K`: **`ferrous-llm` wins Cold Start decode decisively (`2.31×` at 1-tok/step, `2.47×` with MTP; `3.6×` faster load), Multi-Turn (`+21%` faster decode, `1.76×` faster TTFT), Diverse TTFT (`1.40×` faster), RAM (`~1.9–3.2 GiB` lower, keeping `0.94–2.47 GiB` free OS RAM vs `0.14–0.31 GiB`), and native cross-drive `--ple` support**, while `llama.cpp b13548` won Cold Start TTFT (`8,949` vs `9,946–10,290 ms`) and Diverse-6 steady decode was very close (`5.23` vs `5.08 T/s`, `+3.0%`). Note honestly that on short 96-token diverse prose, `blk.40` MTP consumes `~54 MiB` VRAM for its head + `319.9 MiB` RAM for its dedicated expert cache, shrinking main Tier 0 VRAM expert slots by **`76 MiB`** (`224 → 148 MiB`, `91 → 60` slots, dropping VRAM hits `8.4% → 3.9%`), so `--spec none` slightly edges MTP on prose (`5.23` vs `5.21 T/s`), whereas MTP shines on coding/structured output (`373.2s` vs `466.8s` wall time = **`+25%` faster** across the 12-task quality suite).*

---

## 5. Exact Reproducible Commands

```powershell
# 1. Build & Verify All 13 Automated Math/Kernel/Tokenizer/Sampler Tests + PTX 8.0:
cargo build --release
cargo test --release -- --nocapture

# 2. FerrousLLM (Diverse 6-Prompt & 4-Turn Chat — identical flags on all models):
.\target\release\ferrous-llm.exe bench -m F:\llm_models\LFM2.5-8B-A1B-Q6_K.gguf --prompts-file prompts.txt --chat --max-tokens 128 --ctx 1024 --temp 0 --repeat-penalty 1.0 --threads 6
.\target\release\ferrous-llm.exe bench -m F:\llm_models\Qwen3-30B-A3B-Q2_K.gguf --prompts-file prompts.txt --chat --no-think --max-tokens 128 --ctx 1024 --temp 0 --repeat-penalty 1.0 --threads 6
.\target\release\ferrous-llm.exe bench -m F:\llm_models\Qwen3-30B-A3B-Q2_K.gguf --prompts-file prompts.txt --chat --max-tokens 160 --ctx 1024 --temp 0 --repeat-penalty 1.0 --threads 6
.\target\release\ferrous-llm.exe bench -m F:\llm_models\Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf --prompts-file prompts.txt --chat --max-tokens 96 --ctx 1024 --temp 0 --repeat-penalty 1.0 --threads 6
# Qwen4 (Table 4.4 pointed both engines at unified F:\bench_tools\qwen4_unified\ for I/O parity; cross-drive D:\ + F:\ works natively via --ple):
.\target\release\ferrous-llm.exe bench -m D:\llm_models\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --ple F:\llm_models\Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf --prompts-file prompts.txt --chat --no-think --spec none --max-tokens 96 --ctx 1024 --temp 0 --repeat-penalty 1.0 --threads 6
# (Replace --prompts-file with --multi-turn-file turns.txt for Workload C; add --spec mtp --spec-k 3 for MTP.)

# 3. Peak-Tuned llama.cpp b13548 Servers (queried via /tokenize + /completion stream=true, temperature=0, repeat_penalty=1.0):
llama-server.exe -m F:\llm_models\LFM2.5-8B-A1B-Q6_K.gguf -c 1024 -np 1 -ngl 99 -fa on -cmoe --moe-cache-mib 2850 --moe-cache-cpu-share 0.5 -t 6 -lm none
llama-server.exe -m F:\llm_models\Qwen3-30B-A3B-Q2_K.gguf -c 1024 -np 1 -ngl 99 -fa on -cmoe --moe-cache-mib 2300 --moe-cache-cpu-share 0.95 -t 6 -lm mmap
llama-server.exe -m F:\llm_models\Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf -c 1024 -np 1 -ngl 99 -fa on -cmoe --moe-cache-mib 2200 --moe-cache-cpu-share 0.99 -t 6 -lm mmap
llama-server.exe -m <unified_dir>\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf -c 1024 -np 1 -ngl 99 -fa on -cmoe --moe-cache-mib 450 --moe-cache-cpu-share 0.95 -lzm on -lm mmap -t 10

# 4. Fair Ollama v0.40.14 (OLLAMA_FLASH_ATTENTION=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_GPU_OVERHEAD=268435456|536870912):
# POST /api/generate with raw=true, stream=true, options={num_ctx:1024, temperature:0.0, repeat_penalty:1.0, num_thread:6, use_mmap:true}
```

Raw unedited logs and JSON artifacts for the V2 speed runs (`speed/`), 12-task quality runs (`quality/`), 47-config `llama.cpp` tuning sweep + Ollama diagnostics (`tuning/`), and tokenizer parity verification (`parity/`) are archived under [`benchmarks/raw_logs_v2/`](benchmarks/raw_logs_v2/). *(Section 1.2 live logit-parity checks and the single `LFM2.5` pre-fix variance note were captured directly in session telemetry logs prior to the final speed/quality suite archival.)*
