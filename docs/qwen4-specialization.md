# Qwen4-35B-A3B specialization and experimental technique roadmap

Target: RTX 5060 8 GB GDDR7 (sm_120, 30 SMs), Ryzen 5 7500X3D, 16 GB DDR5-6000, Windows 11, 1 TB NVMe.

This document is the research pass behind the `--enable` switches in `src/techniques.rs`.
Every technique is listed with what it is, what it would buy on this exact box, what it
costs to build, and the risk. Switches marked **stub** parse and report but do not change
behaviour yet; they exist so each item can be implemented and A/B tested in isolation.

## 0. What the model actually is

`Qwen4-35B-A3B` is served by llama.cpp as `qwen4exp` (HF repo name `qwen4_moe`), merged in
ggml-org/llama.cpp PR #33626. Confirmed shape:

| Property | Value |
|---|---|
| Blocks | 41 (40 trunk + 1 MTP head) |
| Hidden | 2048, `hc_mult` 4 (hyper-connections, the same `dsv4_hc_mult` knob as DeepSeek V4) |
| Attention | 16 query heads, 2 KV heads, head_dim 256, rope_dim 64, base 1e7 |
| Mixer | per-layer hybrid: GDN (gated delta net) or full attention, `is_recurrent[]` |
| Experts | 256 routed, top-8, expert width 512, 1 shared expert width 512 |
| PLE / Engram | layer index 1, 16 heads × 128 wide, n-gram size 3 |
| MTP | single block: `eh_proj([enorm(emb); hnorm(h_s)])` per HC stream, one QSA block |
| Vision | 32-layer ViT, patch 14, hidden 1024, 16 heads |

Our `src/qwen4.rs` already implements all of this, which is why it is the right
specialization target rather than a from-scratch port. Everything below builds on it.

Sources: `ggml-org/llama.cpp src/models/qwen4exp.cpp`, PR #33626, `docs/internal/models/qwen4-35b-a3b`.

## 1. Where the time actually goes on an 8 GB card

Per decode token the model activates ~3B parameters. At UD-IQ2_S (2.4 bpw) that is roughly
0.7–0.9 GB of weight traffic per token, split three ways:

1. **VRAM tier** — hot experts (fast, 448 GB/s, but only ~6 GB available).
2. **RAM tier** — warm experts (DDR5-6000 dual channel, ~60–70 GB/s real).
3. **NVMe tier** — cold experts (3–7 GB/s, the killer).

The PLE/Engram table is the one part that is *sparsely* addressed: 16 heads of 128 wide,
looked up by n-gram, so only touched rows are read. Our `PleStore` already does row-granular
reads with a cache. That is why the on-disk size overstates the resident cost.

So the whole game on this box is **raising the tier-1/2 hit rate and hiding tier-3 latency**,
plus **cutting bytes per token**. Everything below is ranked against that.

## 2. KV cache techniques

### 2.1 Page-bounded sparse KV (Quest) — highest value, **requested**
- **What**: store per-dimension min/max of K for each page of ~32 tokens. At decode, bound a
  page's best possible score as `Σ_d max(q_d·kmax_d, q_d·kmin_d)`; the online softmax already
  tracks the running max, so pages whose bound cannot win are skipped before their bytes load.
- **Why it fits**: it is the *portable* form of DeepSeek V4.1's sparse-attention idea. V4.1
  uses a trained compressor and a trained hierarchical indexer, so it cannot be grafted onto a
  model that was not trained with it. Quest needs no retraining and no new parameters.
- **Gain**: paper reports up to 7.03× self-attention speedup; realistically 40–70% of KV reads
  skipped at 16–32k context with our page shape.
- **Cost**: metadata buffer per attention layer (2 × head_dim × f16 per page), written in
  `qk_norm_rope_kv_update_f16` alongside the existing store; page-skip loop in
  `gqa_attention_f16` / `gqa_prefill_tile_loop`.
- **Risk**: approximation. `ε = 0` is bound-only and exact; larger `ε` trades fidelity.
- **Needs**: a GPU and a needle-in-a-haystack test to pick `ε`.
- **Switch**: `--enable quest-kv[:epsilon]`

### 2.2 2-bit KV quantization (KIVI / Kitty) — **stub**
- **What**: quantize K per-channel and V per-token at 2 bits, which KIVI shows is the right
  asymmetry; Kitty (MLSys 2026) adds a dynamic channel-wise precision boost to recover the tail.
- **Gain**: 8× smaller KV than f16 vs our current 1.9× at q8_0. On this box that is the
  difference between 16k and 128k of usable context.
- **Cost**: two new `KvQuant` variants plus dot kernels; per-channel K scales need a transpose
  or a two-pass reduction.
- **Risk**: our `kv_dot_f32_cpu` / `kv_warp_load` paths both need the new layout.
- **Switch**: `--enable kv2`

### 2.3 Attention-sink eviction (H2O / SnapKV / StreamingLLM) — **stub**
- **What**: keep the first few "sink" tokens permanently and evict low-cumulative-attention
  entries beyond a budget.
- **Gain**: bounded KV regardless of context; good for long agent transcripts.
- **Risk**: real quality loss on recall tasks; must be opt-in per request.
- **Note**: our kernels already take `sinks` and `window_size`, so a windowed-evict variant is
  a modest change to the cache manager, not the kernel.
- **Switch**: `--enable evict:budget=N`

### 2.4 Cross-layer shared KV (DeepSeek V4.1 CSA2) — **rejected**
V4.1's decoder builds one global KV from encoder outputs and shares it across layers, with
trained compressors at rates m=2/m=1 and a hierarchical indexer deciding what to score.
Layer N reading layer M's cache is only correct because the model was trained that way.
Grafting it onto Qwen4 would not degrade quality — it would produce wrong output. Not
pursued; documented so it does not get re-litigated.

## 3. MoE streaming techniques

### 3.1 Routing-aware prefetch across layers — **ALREADY IMPLEMENTED**
- **Correction**: this was ranked first before reading the code. It is already built.
  `Qwen4Model::launch_shadow_prefetch_next` applies the *next layer's* router weights to the
  current hidden state (`shadow_router`, a real tensor scored by the same GEMV path), ranks the
  predicted experts, drops any that are already resident, allocates prefetch slots with
  `alloc_prefetch_slot_lfu`, submits one direct NVMe wave, and defers completion until the next
  layer consumes it. Mispredictions are discarded back to scratch with zero warm evictions.
- **This is exactly the published "prerouter" design** (arXiv 2609.18063): the head owned by
  layer N predicts layer N+1's routing so the SSD read overlaps the current forward pass.
- **Gate**: `shadow_prefetch_en = residency < 0.55`, i.e. it turns itself on precisely when the
  model is streaming rather than resident. Depth is `--enable preroute:N` (clamped to 6) or the
  `FERROUS_QWEN4_PFK` env var, defaulting to 2 on decode and 0 on multi-token verify where
  cold misses already saturate queue depth.
- **Same machinery exists in the generic MoE path** (`src/model.rs`), so it is not Qwen4-only.
- **What is left**: tuning. The default `pf_k=2` is a guess; deriving it from measured accuracy
  of the shadow router and NVMe queue depth is a real, measurable improvement.

### 3.2 Nested-precision experts (APRO-MoE) — **stub**
- **What**: keep an executable low-precision base of *every* expert resident in RAM/VRAM, and
  fetch only the refinement bytes for experts that matter. Reported 10–20× prefill and
  2.1–2.6× decode over plain SSD offloading, with ≤0.3 pt quality loss.
- **Why it fits**: the model is already MXFP4-native with IQ2/IQ3 options, so a Q2 base plus
  small residuals is a natural fit and would let the whole expert pool stay resident.
- **Cost**: new tensor layout at pack time, plus dequant-on-compose kernels.
- **Risk**: requires repacking GGUFs; largest engineering item here.
- **Switch**: `--enable nested:` (layout TBD)

### 3.3 Priority I/O coordinator (STBLarge) — **stub**
- **What**: a global scheduler over all expert reads that orders by layer deadline and fills
  SSD idle time with speculative prefetch; plus a "stall-time lookahead" for the next layer.
- **Overlap**: with 3.1 — same predictor, different consumer.
- **Switch**: `--enable io-priority`

## 4. Decoding techniques

### 4.1 Native MTP with adaptive verification depth — **built**
- **What we have**: `--spec mtp` drives the model's own MTP head (block 40). Upstream measured
  18.8 → 36.6 T/s and up to 51.2 T/s on a 4070 with 78% acceptance.
- **What to add**: dynamic `k`. Published guidance (STBLarge) is that the number of draft
  tokens verified should follow measured acceptance and cost, not a constant. EEVEE-style
  adaptive controllers give most of the win with no retraining.
- **Cost**: Rust only, in `spec.rs`. Track per-slot acceptance, modulate `spec_k` on a slow
  moving average.
- **Switch**: `--enable adaptive-spec`, any speculative mode (`--spec mtp`, `--spec ngram`,
  or `--spec draft` on the generic path). Implemented in `src/spec_adapt.rs`: an EMA of
  accepted/drafted with a 4-step cooldown, and it can only shorten the verify batch — never
  exceed `--spec-k`. Wired into both the generic loop in `spec.rs` and Qwen4's own
  `generate_incremental_mm`.

### 4.2 N-gram prompt lookup — **have it**
`--spec ngram` already runs. For agentic editing (long shared prefixes) it is the cheapest
speedup available and should be on by default for coding workloads.

### 4.3 Trained draft heads (EAGLE-3 / MEDUSA) — **rejected**
Benchmarks across 2026 consistently show a *native* MTP head beats post-trained EAGLE-3
("native MTP robustness"), and we have a native one. Training an EAGLE head would be worse
than free.

## 5. Blackwell kernel techniques

### 5.1 `cp.async` multi-stage pipelining — **stub**
- For the prefill GEMM path and the FA2 tile loop: stage K/V and expert weights through
  shared memory with 3–4 stage `cp.async` so the load of tile N+1 overlaps the MMA of tile N.
- Evidence: hand-written sm_120 kernels reach 106% of cuBLAS-TC on Blackwell with
  shared-memory tiling + vectorized loads + multi-stage `cp.async`, *without* TMA or warp
  specialization. That is the right target for us — the simpler recipe.
- **Switch**: `--enable cpasync` (build-time kernel selection)

### 5.2 TMA (Tensor Memory Accelerator) — **stub, low priority**
- Whole-tile async copies with one issuing thread. Gains over `cp.async` show up with large
  tiles and register reallocation; for our narrow GEMV shapes it is unlikely to pay.
- Only worth it if the prefill GEMM becomes compute-bound at long context.

### 5.3 Warp specialization + TMEM — **rejected for now**
FlashAttention-4 style; needs Blackwell MMA writing to Tensor Memory. Our attention is
decode-shaped (bandwidth-bound) where this changes little.

## 6. Recommended order

1. `preroute` tuning (3.1) — **the scheduler already exists**; what is missing is choosing `pf_k`
   from measured shadow-router accuracy instead of a constant. Rust only.
2. `adaptive-spec` (4.1) — Rust only, builds on a path that already works.
3. `quest-kv` (2.1) — kernel work, needs a needle test to tune `ε`.
4. `kv2` (2.2) — kernel work, unblocks long agent transcripts.
5. `cpasync` (5.1) — prefill only; matters once prompts exceed a few thousand tokens.
6. `nested` (3.2) — big repack project; only if tier hit rates disappoint.

Each of 1–5 is independently switchable and independently measurable, which is the point of
the flag scaffolding: we can A/B every one of them on the real card without forking the code.

## 7. Quantisation recipe generator

`scripts/qwen4_recipe.py` emits a per-tensor `llama-quantize --tensor-type-file` for
Qwen4-35B-A3B, and reports the byte budget split into the two pools that matter on an 8 GB
card:

- **resident** — attention, recurrent (GDN/SSM), router, shared expert, embed/head: kept at
  Q6_K/Q8_0 so the dense path does not degrade.
- **streamed** — routed experts and the PLE/Engram table: pushed to IQ3_XXS/IQ2_XXS, since
  this is ~93% of the weights and the only pool large enough to trade precision for speed.

```sh
python3 scripts/qwen4_recipe.py model-BF16.gguf --vram 6 --ram 9
python3 scripts/qwen4_recipe.py model-BF16.gguf --experts IQ2_XXS --dense Q5_K
python3 scripts/qwen4_recipe.py --self-test
```

On a synthetic Qwen4-shaped model (40 layers, 256 experts, hidden 2048, vocab 248320 — 34.6B
params) the default recipe lands at 1.47 GiB resident / 11.75 GiB streamed, and IQ2_XXS
experts drop the streamed pool to 8.00 GiB. Both are estimates from block sizes; the real
number comes from running quantize, which is why `--self-test` checks the accounting rather
than the sizes.

Tensor family assignment is by name pattern, so run it against the real BF16 GGUF before
trusting it — `per_layer_token_embd` and `ffn_*_exps` are inferred from the published
architecture, not from a file we have loaded.

