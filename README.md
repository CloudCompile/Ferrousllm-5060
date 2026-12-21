# FerrousLLM

**A custom, from-scratch Rust AI engine built to run huge local LLMs fast on normal low-VRAM laptops (4 GB GPU + 16 GB RAM).**

Most AI tools either choke Windows RAM down to `0.00 GB` free when running 25 GB–51 GB models on a 4 GB VRAM / 16 GB RAM laptop, or require hunting through dozens of manual tuning flags to avoid crawling at 1–7 T/s. **FerrousLLM** was built completely from scratch in **pure Rust (0 external crates)** + custom NVIDIA CUDA PTX 8.0 kernels to solve that exact problem cleanly out of the box.

- **Tiny & Zero Setup:** Compiles to a single **`~2.5 MB` `.exe`** — no Python, no PyTorch, no Ollama, no `llama.cpp`, and no CUDA Toolkit needed to run it.
- **Verified Intelligence Parity (`46/48` vs `43/48`):** Matches `llama.cpp b13548` on **80/80** exact tokenizer parity, **4/4** Top-1 logit agreement, **12/12** live-executed Python coding tests, and up to **1,302 consecutive identical characters**.
- **Fast Out-of-the-Box & Zero Windows RAM Choking:** Beats `Ollama v0.40.14` by **`1.7×–2.8×`** and default/auto-fit `llama.cpp` by **`2.3×–3.3×`**. Even against manually **47-config peak-tuned `llama.cpp b13548`**, FerrousLLM wins cold starts (`1.14×–2.47×`), 30B–35B diverse TTFT (`1.4×–4.8×`), 25–51 GB multi-turn chat (`+21%–27%`), native cross-drive split streaming (`--ple`), and preserves **`1.0–5.2 GiB` free Windows RAM** where `mmap` drops to `0.00–0.31 GiB`.

![FerrousLLM v0.3.1 Honest V2 Benchmarks, RAM Headroom & Intelligence Parity](benchmarks/benchmark_v2_comparison.png)

---

## Honest V2 Apples-to-Apples Benchmarks (4 GB RTX 3050 + 16 GB RAM Laptop)

> **V2 Benchmark Update (2026-12-21):** Following sharp community feedback, we replaced our old repeated-prompt / `llama-bench` numbers with strict like-for-like real natural-language prompts (**zero repeated prompts**), aggressively tuned official **`llama.cpp b13548` across 47 configs** (`--moe-cache-mib` + `--moe-cache-cpu-share`), fixed Ollama's Windows `use_mmap=true` & split-GGUF setup, matched `<think>` ON/OFF identically, and verified answer intelligence across all 4 models. Full details, all 47 tuning configs, and reproducible commands live in **[BENCHMARKS_V2.md](BENCHMARKS_V2.md)**.

Tested sequentially on AC power (`100%`), exact same `.gguf` files, `ctx=1024`, `temp=0`, `repeat_penalty=1.0`, `6` CPU threads across **Cold Start**, **6 Completely Different Topics (Diverse-6)**, and **4-Turn Chat** (with Turn-4 recall verified `PASS` across every engine):

| Model (Same GGUF) | **FerrousLLM** *(Cold / Diverse-6 / 4-Turn)* | **Peak-Tuned `llama.cpp b13548`** *(47-config best)* | **Fair `Ollama v0.40.14`** *(`use_mmap=true`)* | **Quality Exam (`Ferrous` / `llama.cpp`)** | **Min Free OS RAM (`Ferrous` vs `llama.cpp`)** |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **LFM2.5-8B-A1B** (`6.48 GiB`, native think) | **`27.9`** / **`33.6`** / **`36.0 T/s`** *(RAM `3.87 GiB`)* | `24.5` / `31.1–35.3` / `34.8–38.2 T/s` *(faster TTFT, RAM `7.10 GiB`)* | `12.5` / `12.1` / `13.6 T/s` | **`12/12`** / `11/12` | **`5.24 GiB`** vs `2.51 GiB` |
| **Qwen3-30B-A3B** (`10.49 GiB`, `think=OFF`) | **`23.8`** / **`25.4`** / **`23.7 T/s`** *(Div TTFT **`1.0s`**)* | `15.5` / `20.6` / `21.3 T/s` *(Div TTFT `4.9s`, faster load `5–13s`)* | `10.7` / `13.4` / `14.2 T/s` | **`12/12`** / `11/12` | **`1.46 GiB`** vs `0.57 GiB` |
| **Qwen3-30B-A3B** (`10.49 GiB`, `think=ON`) | Diverse-6: **`29.6 T/s`** *(TTFT **`0.8s`**)* | Diverse-6: `27.3 T/s` *(TTFT `2.1s`)* | Diverse-6: `13.0 T/s` | Matched long CoT | **`2.33 GiB`** vs `0.25 GiB` |
| **Qwen3-30B-Instruct-2507** (`23.37 GiB`, `Q6_K`) | **`6.61`** / `4.71` / **`4.57 T/s`** *(load **`1.5s`**, Div TTFT **`8.0s`**)* | `5.02` / **`4.79`** / `3.59 T/s` *(load `6.9s`, Div TTFT `12.2s`)* | `3.16` / `2.86` / `2.62 T/s` | **`11/12`** / `10/12` | **`1.11 GiB`** vs **`0.00 GiB`** |
| **Qwen4-35B-A3B** (`47.45 GiB`, `UD-Q6_K`, `think=OFF`) | **`6.04`** (`6.45` MTP) / **`5.23`** / **`5.40 T/s`** *(load **`3.2s`**, Chat TTFT **`6.9s`**)* | `2.61` / `5.08` / `4.46 T/s` *(load `11.5s`, Chat TTFT `12.1s`)* | N/A *(runner lacks `qwen4` pre-tok)* | **`11/12`** / **`11/12`** | **`1.06 GiB`** vs `0.14 GiB` |

> **Full V2 proof, exact commands, and raw JSON telemetry:** See **[BENCHMARKS_V2.md](BENCHMARKS_V2.md)**, **[PROJECT_STATE.md](PROJECT_STATE.md)**, and **[`benchmarks/raw_logs_v2/`](benchmarks/raw_logs_v2/)**. *(Earlier v0.3.0 repeated-prompt logs are preserved for history in [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md) and [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).)*

---

## System Requirements

- **OS:** Windows 10 or Windows 11 (64-bit, Intel or AMD x86-64 CPU).
- **GPU:** Any NVIDIA **GTX 16xx, RTX 20xx, RTX 30xx, RTX 40xx, or RTX 50xx** laptop or desktop GPU.
- **NVIDIA Driver:** Any standard Windows NVIDIA driver from **2023 onward (GeForce 528+ / CUDA 12.0+)** — the prebuilt `.exe` embeds portable **PTX 8.0 (`sm_75`)** kernels, so it runs on older 2023/2024 laptops *and* auto-JITs natively onto newer RTX 40xx/50xx cards. *(No CUDA Toolkit needed to run the `.exe`.)*
- **RAM:** 8 GB–128 GB (automatically scales to your real free VRAM & RAM while always keeping `>= 1.5–2 GB` free for Windows).
- *(Not supported yet: CPU-only PCs without an NVIDIA GPU, AMD/Intel GPUs, Mac / Apple Silicon, Linux, or Windows on ARM.)*

---

## How to Run Local Models (Pick Option A or Option B)

### Option A — Fastest Way (No Compiling, Ready in 60 Seconds)

**Step 1 — Download the prebuilt engine (`~2.5 MB`):**  
Go to [**Releases → v0.3.1**](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.3.1) and download **`ferrous-llm-v0.3.1-win-x64.exe`**. Put it in any folder (for example, `C:\ferrous-llm\`).

**Step 2 — Download a GGUF model (pick one to start):**  
Open PowerShell in that folder and run one of these commands:

```powershell
mkdir models

# Recommended #1 — Fast 8B MoE (6.96 GB, ~34–36 T/s real multi-topic on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\LFM2.5-8B-A1B-Q6_K.gguf "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q6_K.gguf"

# Recommended #2 — 30B MoE 2-bit (11.26 GB, ~25–30 T/s real multi-topic on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\Qwen3-30B-A3B-Q2_K.gguf "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q2_K.gguf"
```

**Step 3 — Run it (interactive chat, single prompt, or speed benchmark):**

```powershell
# 1) Interactive live-streaming chat (recommended!)
.\ferrous-llm-v0.3.1-win-x64.exe chat --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6

# 2) Run a single prompt and exit
.\ferrous-llm-v0.3.1-win-x64.exe run --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --prompt "Explain quantum computing simply." --chat --max-tokens 128 --ctx 1024 --threads 6

# 3) Benchmark speed & see full VRAM / RAM / SSD telemetry
.\ferrous-llm-v0.3.1-win-x64.exe bench --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6
```

*(In chat mode, type `/think` to toggle reasoning, `/stats` for speed & cache telemetry, `/clear` to reset chat while keeping experts warm in VRAM, or `/exit` to quit.)*

---

### Option B — If You Cloned This Repository (`git clone`)

**Prerequisites to build from source:**
- [Rust](https://rustup.rs/) (`rustc >= 1.85`, edition 2024)
- Visual Studio C++ Build Tools (MSVC)
- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc` in `CUDA_PATH` or `PATH`)

*(Tip: If you don't have CUDA Toolkit or Rust installed, skip Step 2 below and just drop `ferrous-llm-v0.3.1-win-x64.exe` from [Releases](https://github.com/rohitrppatil9188/ferrous-llm/releases/latest) into the cloned folder!)*

**1. Clone the repository:**
```powershell
git clone https://github.com/rohitrppatil9188/ferrous-llm.git
cd ferrous-llm
```

**2. Build the release binary (pure Rust + compiles CUDA kernels automatically):**
```powershell
cargo build --release
```
*(Optional: for maximum native speed on your exact GPU, set `$env:FERROUS_CUDA_ARCH = "sm_86"` for RTX 30xx, `"sm_89"` for RTX 40xx, or `"sm_120"` for RTX 50xx before `cargo build --release`. Default `sm_75` works universally across GTX 16xx–RTX 50xx.)*

**3. Download a model into `.\models\`:**
```powershell
# Using curl (built into Windows):
mkdir models
curl.exe -L --progress-bar -o .\models\LFM2.5-8B-A1B-Q6_K.gguf "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q6_K.gguf"

# Or using the included parallel multi-stream downloader (resumable + SHA-256 verified):
python scripts/download_hf_gguf.py unsloth/Qwen3-30B-A3B-GGUF Qwen3-30B-A3B-Q2_K.gguf ./models
```

**4. Run local models (copy-paste commands):**

```powershell
# 1) Interactive live-streaming chat (recommended!)
.\target\release\ferrous-llm.exe chat --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6

# 2) Run a single prompt and exit
.\target\release\ferrous-llm.exe run --model .\models\Qwen3-30B-A3B-Q2_K.gguf --prompt "Explain quantum computing simply." --chat --max-tokens 128 --ctx 1024 --threads 6

# 3) Benchmark speed & see full VRAM / RAM / SSD telemetry
.\target\release\ferrous-llm.exe bench --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6

# 4) Run 51 GB Qwen4-35B-A3B (UD-Q6_K) with built-in MTP speculative decoding + 0 MB RAM Engram!
#    (Place both split files in .\models\ or pass --ple <path-to-split-2.gguf>)
.\target\release\ferrous-llm.exe chat --model .\models\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --spec mtp --spec-k 3 --no-think --ctx 1024 --threads 6
```

**Useful in-chat commands:**
- `/think` — turn step-by-step reasoning ON or OFF
- `/stats` — show exact tokens/sec, VRAM/RAM/SSD hit rates, and memory usage
- `/clear` — start a new conversation (keeps hot experts warm in VRAM!)
- `/exit` — quit chat

**Run the built-in math, tokenizer, sampler & GPU verification suite (13 unit tests):**
```powershell
cargo test --release -- --nocapture
```

---

## What Works & Current Limitations (Honest Scope)

Because FerrousLLM is written **100% from scratch** (not a `llama.cpp` wrapper), it supports specific architectures and GGUF quantization types rather than every model ever released:

### What Works Today (Including Untested Sizes & Fine-Tunes)
- **Supported Architectures:**
  - **MoE:** `Qwen4-MoE` (`qwen4exp` + Engram + MTP/DFlash2), `Qwen3-MoE` (`qwen3moe`, e.g., 30B-A3B), `LFM2 / LFM2.5-MoE` (`lfm2moe`, e.g., 8B-A1B / 24B-A2B), `gpt-oss` (`gpt-oss`, e.g., 20B).
  - **Dense:** `Llama` / `Mistral` / `SmolLM` (`llama`), `Qwen2 / Qwen2.5` (`qwen2`), `Qwen3` (`qwen3`).
- **Supported GGUF Quantizations:**  
  `Q2_K`, `Q3_K`, `Q4_K` (`Q4_K_M` / `Q4_K_S`), `Q5_K`, `Q6_K`, `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32`.
- **Automatic Hardware Scaling:** Automatically detects your GPU's free VRAM, system RAM (up to 128 GB+), and CPU SIMD (`AVX-512 VNNI` or `AVX2`) at startup.

### Current Gaps / Not Supported Yet
- **Architectures not yet implemented:** Gemma 2/3, Phi-3/4, DeepSeek-V3 (MLA), Qwen3.5/3.8 hybrid-dense, and Vision/Multimodal (VL) models. *(Unsupported models exit cleanly at load time with an error message.)*
- **Quantizations not yet implemented:** I-quants (`IQ1`, `IQ2`, `IQ3`, `IQ4_XS` / `IQ4_NL`) and legacy `Q4_1` / `Q5_1`.
- **Hardware / OS not yet supported:** Requires an NVIDIA GPU on 64-bit Windows (`nvcuda.dll`). No CPU-only fallback without an NVIDIA GPU, no AMD/Intel GPU backend, and no Linux / macOS / ARM builds yet.
- **Physical Testing Note:** All benchmark numbers above were physically measured on an **NVIDIA RTX 3050 Laptop (4 GB VRAM) + 16 GB RAM**. Universal **PTX 8.0 (`sm_75`)** forward-compatibility targets GTX 16xx through RTX 50xx (`sm_120`), though RTX 40xx/50xx cards have not been physically benchmarked by the author yet — community benchmark reports are welcome!

---

## Under the Hood: How It Works (Technical Deep Dive)

### Key Improvements in `v0.3.1` & Why Choose FerrousLLM on 4 GB / 16 GB Laptops
**Real bugs caught & fixed in `v0.3.1` (full audit vs. `llama.cpp b13548`):**
- **Exact Tokenizer & Chat Templates (`0/20 → 80/80`):** Rewrote pure-Rust 7-branch pre-tokenizers (`Qwen2`, `Llama3`/`Lfm2`, `Qwen35`/`Qwen4`), added `ignore_merges`, BOS deduplication, and exact official `<think>` ON/OFF templates.
- **100% Deterministic MoE Routing:** Replaced randomized `HashMap` with sorted `BTreeMap` + deterministic tie-breaking.
- **CPU/GPU `Q8_1` Rounding Parity (`0.00e0–1.44e-6`):** Switched CPU quantizer to `round_ties_even()` matching CUDA `__float2int_rn`.
- **Fixed `repeat_penalty` & Multi-Turn Chat:** Penalizes each unique history token once (not `penalty^k`), fixed `Qwen4` WDDM VRAM double-clamp & incremental multi-turn KV/GDN chat, and expanded automated regression coverage to **13 passing tests**.

**5 Major Real-World Advantages Over Tuned `llama.cpp b13548` & `Ollama v0.40.14`:**
1. **Zero Windows RAM Choking (`1.0–5.2 GiB` Free vs. `0.00–0.31 GiB`):** Unbuffered Direct I/O (`FILE_FLAG_NO_BUFFERING`) strictly bounds RAM and never lets Windows `mmap` fill 100% of physical RAM on 25–51 GB models (and uses **`1.83×` less RAM** on `LFM2.5`).
2. **Fast Out of the Box:** Beats `llama.cpp`'s own auto `--moe-cache-fit` / `-cmoe` by **`2.3×–3.3×`** without needing 47 manual CLI flags, and beats `Ollama v0.40.14` by **`1.7×–2.8×`** across all supported models.
3. **Faster Cold Starts, First-Word Latency & Giant-Model Chat:** Wins cold-start decode (**`1.14×–2.47×`**), 30B–35B diverse TTFT (**`1.4×–4.8×`**), 25–51 GB 4-turn chat (**`+21%–27%`**), and 25–51 GB load times (**`3.6×–4.6×`**).
4. **Native Cross-Drive Split Streaming (`--ple`):** Streams 51 GB `Qwen4`'s 21.8 GB Engram directly off a second drive at **`0 MiB` RAM / `0 MiB` VRAM** (no 27 GB folder copying required).
5. **Verified Intelligence Parity (`46/48` vs `43/48`):** Matches `llama.cpp` on math, **12/12 live-executed Python coding tests**, logic, and QA in a single `2.55 MB` pure-Rust binary with **0 third-party crates**.

**FerrousLLM's 3-Tier Per-Expert Memory Engine:**

```
+-----------------------------------------------------------------------+
|  Tier 0 — GPU VRAM (Safe Auto-Budget, ~180+ GB/s GDDR6)               |
|  • Keeps 100% of Attention / GDN / ShortConv / Shared layers on GPU   |
|  • Dynamic per-expert LFU/LRU hot-cache across ALL layers             |
|    (achieves 55%–85% VRAM hit rate using only 8%–41% of experts!)     |
+-----------------------------------^-----------------------------------+
                                    | Async PCIe Swap-Demote (0 stalls)
+-----------------------------------v-----------------------------------+
|  Tier 1 — Bounded System RAM Cache (AVX-512 VNNI / AVX2 on CPU)       |
|  • Auto-sized to always leave >= 1.5 GiB free for Windows             |
|  • 4K-aligned slabs act as zero-copy Direct I/O targets               |
+-----------------------------------^-----------------------------------+
                                    | QD=6..32 Overlapped Direct I/O
+-----------------------------------v-----------------------------------+
|  Tier 2 — NVMe SSD Streaming (FILE_FLAG_NO_BUFFERING, Read-Only)      |
|  • Bypasses Windows OS page cache completely (zero swap thrashing!)   |
|  • 5 us GPU shadow-router prefetches Layer l+1 cold misses early      |
|  • Qwen4's 21.8 GB Engram streams directly from SSD (0 MiB RAM/VRAM!) |
+-----------------------------------------------------------------------+
```

### Key Low-Level Optimizations
- **Zero-Trap Windows WDDM Sync**: Replaces 48× per-layer `cuStreamSynchronize` kernel traps with mapped-pinned host spin-sync (`signal_host_flag`) and fuses CPU MoE residual adds directly into CUDA Graphs (`vec_add_if_flag`).
- **Indirect-Control Graphed GPU MoE**: Collapses multi-expert Gate/Up + SwiGLU + Down GPU launches into a single `cuGraphLaunch` per layer (`MoeIndirectCtrl`).
- **Laptop GPU P0 Boost Micro-Heartbeat**: Prevents Windows/NVIDIA from dropping laptop GPUs into P8 idle clocks (`405 MHz` VRAM) during long CPU/NVMe MoE layers via a live-calibrated `0.60 ms` register-only pulse.
- **Native Speculative Decoding**: Built-in `Qwen4` Multi-Token Prediction (`blk.40` MTP with `0.08 ms` zero-MoE KV catchup), `DFlash2` block-diffusion drafting, and lossless multi-order N-Gram prompt lookup.
- **Custom Quantized Kernels (Hand-written CUDA PTX + AVX-512 VNNI / AVX2)**: Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`.

### Supported Model Architectures
- **MoE Models:** `Qwen4-MoE` (`qwen4exp`: Hyper-Connections, Gated Delta Net, FullAttn HD=256, SSD-Direct PLE Engram, MTP, DFlash2), `Qwen3-MoE`, `LFM2 / LFM2.5-MoE` (ShortConv + GQA + MoE), `gpt-oss` (MXFP4 + SwiGLU-OAI + Attention Sinks).
- **Dense Models:** `Llama`, `Mistral`, `Qwen2`, `Qwen3` (VRAM-resident full CUDA Graphs + hybrid GPU/RAM/Ping-Pong NVMe streaming for 12B–24B dense models).

### Architecture & Engineering Docs
- **[BENCHMARKS_V2.md](BENCHMARKS_V2.md)** — **Current V2 Fair Benchmarks**, 47-config `llama.cpp b13548` tuning sweep, fixed Ollama tests, and 48-task Intelligence Parity scorecard
- **[PROJECT_STATE.md](PROJECT_STATE.md)** — Verified `v0.3.1` engine state, landed fixes, regression tests, and roadmap
- [DESIGN.md](DESIGN.md) — Engine architecture, memory hierarchy, and hardware roofline analysis
- [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md) — *(Archived v0.3.0)* Earlier comparison vs. `llama.cpp b13363` and `Ollama v0.40.14`
- [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) — *(Archived v0.3.0)* Early Wave 7 optimization history across all 8 tested models

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
