# FerrousLLM — Public 6-Part Roadmap

**Current Release:** [`v0.4.0`](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.4.0) (Windows & Linux x86-64, NVIDIA CUDA)  
**Core Invariants:** 100% pure Rust (**0 external Cargo crates**) • Custom CUDA PTX 8.0 (`sm_75`) + AVX-512 VNNI / AVX2 • Strict 4 GB VRAM / 16 GB RAM safety • Every claimed model, quant, and speed number physically verified on real GGUFs.

**Live Trackers:** [**FerrousLLM Roadmap Project Board**](https://github.com/users/rohitrppatil9188/projects/1) • [GitHub Milestones](https://github.com/rohitrppatil9188/ferrous-llm/milestones) • [Open Roadmap Issues](https://github.com/rohitrppatil9188/ferrous-llm/issues?q=is%3Aissue+is%3Aopen+label%3Aroadmap) • [Roadmap Discussion (#14)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/14)

---

## 6-Part Progress Overview

| Phase | Status | Version / Milestone | Summary of Shipped & Planned Work |
| :--- | :---: | :--- | :--- |
| **Part 1 — Accuracy Parity, Bug Audit & Fair V2 Benchmarks** | **DONE** | [`v0.3.1`](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.3.1) | Exact tokenizer parity vs `llama.cpp`, deterministic MoE routing, CPU/GPU `Q8_1` rounding parity, non-cumulative `repeat_penalty`, 48-task intelligence exam (`46/48` vs `43/48`, `12/12` live Python tests), and fair 47-config tuned `llama.cpp b13548` & fixed Ollama benchmarks ([BENCHMARKS_V2.md](BENCHMARKS_V2.md)). |
| **Part 2 — OpenAI-Compatible Local Server** | **PLANNED** | [Milestone #1](https://github.com/rohitrppatil9188/ferrous-llm/milestone/1) | Zero-crate `ferrous-llm serve` HTTP/1.1 server, `/v1/chat/completions` with SSE streaming, KV/GDN prefix reuse, bounded request queue, drop-in Open WebUI / OpenAI SDK / Continue compatibility ([#3](https://github.com/rohitrppatil9188/ferrous-llm/issues/3), [#4](https://github.com/rohitrppatil9188/ferrous-llm/issues/4), [#5](https://github.com/rohitrppatil9188/ferrous-llm/issues/5)). |
| **Part 3 — Low-VRAM I-Quants & Model Architecture Expansion** | **DONE** | [`v0.4.0`](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.4.0) | All **11 new quantizations** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL` + MoE CUDA kernels, `Q4_1`, `Q5_1` → **23 total**) and **5 new model families** (`gemma2`, `gemma3`, `phi3`/Phi-4, `qwen35`, `deepseek2` Absorbed & Unabsorbed MLA → **13 total architectures**), all real-GGUF verified vs `llama.cpp b13548` + `19/19` automated tests ([PROJECT_STATE.md](PROJECT_STATE.md)). |
| **Part 4 — Cross-Platform Support** | **IN PROGRESS** *(Linux PR Done!)* | [PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1) + [Milestone #2](https://github.com/rohitrppatil9188/ferrous-llm/milestone/2) | **Shipped:** Native Linux x86-64 support (`O_DIRECT` async NVMe reader + `nvcc` auto-discovery) contributed in [PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1) by `@delandtj` (`38.8–40.9 T/s` on 25 GB Qwen3-30B `Q6_K` on RTX 4070 Linux). **Remaining:** Windows+Linux CI ([#6](https://github.com/rohitrppatil9188/ferrous-llm/issues/6)), prebuilt Linux releases & `io_uring`/swap profiling ([#7](https://github.com/rohitrppatil9188/ferrous-llm/issues/7)), CPU-only fallback without CUDA ([#8](https://github.com/rohitrppatil9188/ferrous-llm/issues/8)), and Vulkan Compute (AMD & Intel GPUs) + macOS Metal backend ([#19](https://github.com/rohitrppatil9188/ferrous-llm/issues/19)). |
| **Part 5 — Pushing Performance & Memory Limits** | **PLANNED** | [Milestone #3](https://github.com/rohitrppatil9188/ferrous-llm/milestone/3) | Optimize dense I-quant CUDA kernels with 2-row warp-LUT fast paths (`3x+` target on `gemma-2-2b-IQ4_XS`) ([#9](https://github.com/rohitrppatil9188/ferrous-llm/issues/9)), prefill/TTFT & 3-tier MoE scheduling optimization ([#10](https://github.com/rohitrppatil9188/ferrous-llm/issues/10)), Gemma 4 (`gemma4`) architecture support ([#11](https://github.com/rohitrppatil9188/ferrous-llm/issues/11)), Qwen3.5-MoE (`qwen35moe`) sparse MoE support ([#17](https://github.com/rohitrppatil9188/ferrous-llm/issues/17)), and a dedicated Vision / Multimodal (`mmproj`) pipeline ([#18](https://github.com/rohitrppatil9188/ferrous-llm/issues/18)). |
| **Part 6 — Reproducible Benchmarks & v1.0 Launch** | **PLANNED** | [Milestone #4](https://github.com/rohitrppatil9188/ferrous-llm/milestone/4) | Cross-platform one-command benchmark & parity harness ([#12](https://github.com/rohitrppatil9188/ferrous-llm/issues/12)) and automated tag-triggered Windows/Linux GitHub Releases + v1.0 launch packaging ([#13](https://github.com/rohitrppatil9188/ferrous-llm/issues/13)). |

---

## Verified Completed Milestones

### Part 1 — Accuracy Parity & Fair V2 Benchmarks (`v0.3.1`, commit [`abc5fd5`](https://github.com/rohitrppatil9188/ferrous-llm/commit/abc5fd5))
- **Exact Tokenizer & Chat-Template Parity:** `80/80` exact matches on Part 1 models (`170/170` total across 10 real GGUFs in `v0.4.0`), plus official `<think>` ON/OFF handling.
- **Deterministic Math & Sampling:** Sorted `BTreeMap` MoE accumulation, `.round_ties_even()` CPU `Q8_1` parity with CUDA `__float2int_rn`, non-cumulative `repeat_penalty`.
- **Verifiable Intelligence & Fair Speed Proof:** `46/48` (`95.8%`, `12/12` live Python coding tests) vs `llama.cpp b13548` `43/48` (`89.6%`); honest cold-start, Diverse-6, and 4-turn benchmarks against 47-config tuned `llama.cpp` and `Ollama v0.40.14` ([BENCHMARKS_V2.md](BENCHMARKS_V2.md)).

### Part 3 — Low-VRAM I-Quants & Architecture Expansion (`v0.4.0`, commit [`58104b5`](https://github.com/rohitrppatil9188/ferrous-llm/commit/58104b5))
- **23 Total GGUF Quantizations (CPU Rust + CUDA PTX):** Added `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL` (with fused batched & indirect MoE CUDA kernels), `Q4_1`, and `Q5_1` (`12/12` real GGUFs Top-1 verified vs `llama.cpp b13548`).
- **13 Total Model Architectures:** Added real-GGUF verified support for `gemma2` (`16.05 T/s` `IQ4_XS`), `gemma3` (`142.63 T/s`), `phi3`/Phi-4 (`59.59 T/s`, `218/218` chars exact), `qwen35` (`172.49 T/s`, `211/211` chars exact), and `deepseek2` Absorbed (`Moonlight-16B`: `14.27 T/s`, `130/130` chat chars exact) + Unabsorbed MLA + YaRN (`DeepSeek-V2-Lite`: `11.46 T/s`).
- **Adversarial Hardening:** GGUF & split-GGUF bounds/overflow validation, early `mmproj` / unsupported-arch clean rejection, CUDA dimension launch guards, zero-UB borrow splitting, full CUDA `Drop` cleanup, and `19/19` passing automated tests.

### Part 4 (Shipped Foundation) — Native Linux x86-64 Port ([PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1), commit [`46b7cc8`](https://github.com/rohitrppatil9188/ferrous-llm/commit/46b7cc8))
- Contributed by **`@delandtj`** — added `src/direct_io_unix.rs` (`O_DIRECT` positional wave reader on a capped `std` thread pool with buffered fallback), `page_alloc`/`page_free` (`mmap`/`munmap`), and Linux `nvcc` discovery in `build.rs` with 0 external crates.
- Hardened in `v0.4.0` with release-mode `raw_cap`/alignment validation and `O_DIRECT`-scoped partial-sector break handling.

---

## Community & Contributing

- **Share your hardware benchmarks (Windows or Linux):** [Discussion #15](https://github.com/rohitrppatil9188/ferrous-llm/discussions/15) or open a [Hardware Benchmark Issue](https://github.com/rohitrppatil9188/ferrous-llm/issues/new?template=hardware_benchmark.md).
- **Vote on upcoming models & features:** [Discussion #16](https://github.com/rohitrppatil9188/ferrous-llm/discussions/16).
- **Want to contribute code?** Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick any issue tagged [`good first issue`](https://github.com/rohitrppatil9188/ferrous-llm/labels/good%20first%20issue) or [`help wanted`](https://github.com/rohitrppatil9188/ferrous-llm/labels/help%20wanted).
