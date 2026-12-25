# Muse Glimmer 1.5 30B specialization

This engine targets **Muse Glimmer 1.5 30B** (Apache-2.0) on a small-VRAM desktop
(RTX 5060 8 GB, 16 GB DDR5) at a 128K context. The model is 13 KiB/token of KV cache,
so 128K context fits a 16 GB RAM budget while staying far cheaper than a 64 KiB/token
design.

## Model

| | |
|---|---|
| Parameters | 30B dense |
| Layers | 52 (39 sliding-window, 13 full-attention; pattern `S,S,S,F` repeating) |
| dim / ffn | 6656 / 19968 |
| Heads | 32 Q / 2 KV, head_dim 128 |
| Context | 1M trained, 128K configured here |
| Sliding window | 2048 |
| RoPE | base 500000 on sliding layers, **NoPE** on full-attention layers |
| Norms | pre-attn / pre-ffn RMS eps 1e-5, post-attn / post-ffn RMS eps 1e-8, QK-RMSNorm |
| Attention | `sigmoid(attn_gate @ attn_norm(x)) * SDPA_out` before `o_proj` |
| Output | `lm_head` -> `x * logit_scale (0.1961)` -> `20 * tanh(x/20)` |
| Vocab | 202048, untied embeddings |

Recommended GGUF: `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`
IQ4_XS 15.22 GB (top-1 95.67%, KL 0.01538). IQ3_XXS (11.14 GB) is a fast smoke-test
quant; it is not the quality target.

## Running

```
cargo build --release
./target/release/lumiserve-llm run \
  --model Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf \
  --prompt "The capital of France is" \
  --max-tokens 64 --ctx 131072
```

`src/main.rs` dispatches on the `muse-glimmer` general.architecture key before any
other path; the implementation lives in `src/museglimmer.rs`.

## Desktop launcher

Install once (Windows, needs Rust + the VS Build Tools linker once):

```
winget install Rustlang.Rustup        # then reopen the terminal
git clone -b feat/muse-glimmer https://github.com/CloudCompile/Ferrousllm-5060
cd Ferrousllm-5060 && cargo build --release
```

Run `target\release\lumiserve-llm.exe launcher` once — it prints its model folder and
opens the browser. Make a desktop shortcut to that command (Arguments: `launcher`)
and it behaves like an installed app.

```
lumiserve-llm launcher            # opens http://127.0.0.1:7860 in the default browser
```

The page is one screen: model library, prefilled prompt, Run button, and live
prefill / decode tok/s tiles plus the raw engine log. Models live in
`%USERPROFILE%\.ferrousllm\models` (or `~/.ferrousllm/models`) and are picked up
automatically.

The same page installs models: type a Hugging Face repo and file (defaults point at
`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` /
`Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf`), paste an HF token into the password
field for faster authenticated downloads (it is written to
`~/.ferrousllm/token` and reused), press Download and watch the progress bar. The
download shells out to `curl`, which ships with Windows 10+; the file lands as
`<name>.part` and is renamed when complete, so a half download never shows up as a
model.

## Graph layout (per layer, batch 1)

```
x = rms_norm(embedding, no weight, eps 1e-5)       # llama.cpp embd_norm
xn   = rms_norm(x, attn_norm)
gate = attn_gate @ xn                              # from the POST attn_norm state
q,k,v = attn_q/k/v @ xn
q,k   = rms_norm_heads(q,k, attn_q_norm/k_norm, eps 1e-5)
       = rope(q,k, base 500000, pos)               # sliding layers only
attn  = gqa_attention(q, k, v, window=2048|∞) * sigmoid(gate)
x    += rms_norm(attn_output @ attn, post_attn_norm, eps 1e-8)
h     = rms_norm(x, ffn_norm)
x    += rms_norm(ffn_down @ (silu(ffn_gate @ h) * (ffn_up @ h)), post_ffw_norm, eps 1e-8)
```

Everything except the embedding norm is the stock qwen35-style kernel set (gemv,
rms_norm, rms_norm_heads, rope, kv_update_f16, gqa_attention_f16 with out_gate,
swiglu_and_q8_1, vec_add, vec_scale, logit_softcap); no model-specific kernels.

## Two bugs worth remembering

1. **The embedding is RMS-normalised (weightless) before layer 0.** Skipping it does
   not change the attention inputs (every norm downstream is scale-invariant) but it
   does change the residual stream, which starts at RMS 0.068 instead of 1.0. Every
   layer then weights "what has been computed so far" ~15x too small, the state drifts
   and the logits flatten to noise. Cost: one `rms_norm_and_q8_1` pass with an
   all-ones weight buffer.
2. **The attention gate reads the post-`attn_norm` hidden state**, not the raw
   residual (`attn_inp = cur` after `build_norm` in llama.cpp).

## Verification

`FERROUS_MG_DUMP=1 FERROUS_MG_DUMP_POS=<pos> FERROUS_MG_DUMP_LAYERS=0,3,...`
writes every intermediate buffer of the selected layers to `/tmp/mg_dump/l<il>_<op>.bin`,
and `FERROUS_MG_TOKENS=1` logs the sampled ids plus the logits argmax.

Reference numbers for a greedy prompt (`The capital of France is`) on IQ3_XXS:
top-1 ` Paris` at raw logit 139.1 (runner-up 89.5), after scale 27.28, after softcap
17.55. Layer 0 matches a numpy dequant reference to cosine 0.99999 at positions 0
and 1.
