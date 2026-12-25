//! Muse Glimmer 1.5 30B (`muse-glimmer`) — dense, 52 layers.
//!
//! The long-context story here is the attention pattern: 3 sliding-window layers (2048)
//! then 1 full-attention layer, repeating. Only the 13 full layers keep a growing KV
//! cache and they are NoPE; the 39 sliding layers are rotation-positioned and bounded.
//! 2 KV heads against 32 query heads, head_dim 128.
//!
//! Per layer, in order (matches llama.cpp's muse-glimmer graph):
//!   attn_norm → qkv → qk-norm → rope(sliding only) → sdpa → *sigmoid(gate) → o_proj
//!   → attn_post_norm (eps 1e-8) → +residual → ffn_norm → silu-gate FFN
//!   → ffn_post_norm (eps 1e-8) → +residual
//! Final: output_norm → lm_head → *logit_scale → tanh softcap.

use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CuDevicePtr, CudaContext, GpuBuf};
use crate::gguf::{GgufFile, TensorInfo};
use crate::gpu_ops::GpuKernels;
use crate::model::LoadOptions;
use crate::profiler::{RunStats, dur_s};
use crate::quant::{GgmlType, dequantize_row};
use crate::tokenizer::Tokenizer;

const SLIDE_EVERY: usize = 4; // 3 sliding + 1 full, repeating

#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub n_layers: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub sliding_window: usize,
    pub logit_scale: f32,
    pub softcap: f32,
    pub is_sliding: Vec<bool>,
}

impl MuseGlimmerConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let p = "muse-glimmer";
        let need = |k: String| -> Result<u32, String> {
            g.get_u32(&k).ok_or_else(|| format!("muse-glimmer: missing GGUF key {k}"))
        };
        let n_layers = need(format!("{p}.block_count"))? as usize;
        let dim = need(format!("{p}.embedding_length"))? as usize;
        let ffn_dim = need(format!("{p}.feed_forward_length"))? as usize;
        let n_heads = need(format!("{p}.attention.head_count"))? as usize;
        let n_kv_heads = need(format!("{p}.attention.head_count_kv"))? as usize;
        let head_dim = g
            .get_u32(&format!("{p}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(dim / n_heads);
        let vocab_size = g
            .get_u32(&format!("{p}.vocab_size"))
            .map(|v| v as usize)
            .unwrap_or(0);

        // 3 sliding-window layers then one full-attention layer, repeating.
        let is_sliding: Vec<bool> = (0..n_layers).map(|i| (i + 1) % SLIDE_EVERY != 0).collect();

        Ok(Self {
            n_layers,
            dim,
            ffn_dim,
            vocab_size,
            context_length: g
                .get_u32(&format!("{p}.context_length"))
                .map(|v| v as usize)
                .unwrap_or(262_144),
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base: g
                .get_f32(&format!("{p}.rope.freq_base"))
                .unwrap_or(500_000.0),
            rope_base_swa: g
                .get_f32(&format!("{p}.rope.freq_base_swa"))
                .unwrap_or(500_000.0),
            rms_eps: g
                .get_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            post_norm_eps: 1e-8,
            sliding_window: g
                .get_u32(&format!("{p}.attention.sliding_window"))
                .map(|v| v as usize)
                .unwrap_or(2048),
            logit_scale: g.get_f32(&format!("{p}.logit_scale")).unwrap_or(1.0),
            softcap: g
                .get_f32(&format!("{p}.final_logit_softcapping"))
                .unwrap_or(0.0),
            is_sliding,
        })
    }
}

/// A dense projection that lives on the GPU in its GGUF quantised form.
struct Dense {
    buf: GpuBuf,
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

impl Dense {
    fn load(g: &GgufFile, name: &str, cuda: &CudaContext) -> Result<Self, String> {
        let info = g.tensor(name)?.clone();
        let cols = info.dims[0] as usize;
        let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
        let raw = g.tensor_bytes(&info);
        let buf = GpuBuf::from_bytes(cuda, raw)?;
        Ok(Self { buf, ty: info.ggml_type, rows, cols })
    }
    #[inline]
    fn needs_f32(&self) -> bool {
        !self.ty.uses_q8_1_gpu()
    }
}

struct Layer {
    attn_norm: GpuBuf,
    attn_post_norm: GpuBuf,
    ffn_norm: GpuBuf,
    ffn_post_norm: GpuBuf,
    q_norm: GpuBuf,
    k_norm: GpuBuf,
    wq: Dense,
    wk: Dense,
    wv: Dense,
    wo: Dense,
    w_gate: Dense,
    ffn_gate: Dense,
    ffn_up: Dense,
    ffn_down: Dense,
}

fn load_vec(g: &GgufFile, name: &str, cuda: &CudaContext) -> Result<GpuBuf, String> {
    let info = g.tensor(name)?.clone();
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let raw = g.tensor_bytes(&info);
    let mut vals = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                vals[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        other => {
            let ne0 = info.dims[0] as usize;
            let rows = n / ne0;
            let rb = other.row_bytes(ne0);
            for r in 0..rows {
                dequantize_row(other, &raw[r * rb..(r + 1) * rb], &mut vals[r * ne0..(r + 1) * ne0]);
            }
        }
    }
    GpuBuf::from_f32(cuda, &vals)
}

pub struct MuseGlimmerModel {
    pub cfg: MuseGlimmerConfig,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    gguf: GgufFile,
    tok_emb: TensorInfo,
    output_norm: GpuBuf,
    output: Dense,
    layers: Vec<Layer>,
    k_cache: Vec<GpuBuf>,
    v_cache: Vec<GpuBuf>,
    // scratch, all sized for B=1
    x: GpuBuf,
    x_norm: GpuBuf,
    x_q8: GpuBuf,
    x_q8_raw: GpuBuf,
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    gate: GpuBuf,
    attn_out: GpuBuf,
    attn_out_q8: GpuBuf,
    tmp: GpuBuf,
    ffn_gate: GpuBuf,
    ffn_up: GpuBuf,
    ffn_q8: GpuBuf,
    logits: GpuBuf,
    ones: GpuBuf,
    cpu_logits: Vec<f32>,
    cpu_x: Vec<f32>,
    pub kv_pos: usize,
    pub max_seq: usize,
    dump_pos: usize,
    dump_layers: Vec<usize>,
}

impl MuseGlimmerModel {
    pub fn load(
        path: &str,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open_all_splits(path)?;
        let mut cfg = MuseGlimmerConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let max_seq = opts.max_ctx.min(cfg.context_length).max(128);
        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        for i in 0..cfg.n_layers {
            let pre = format!("blk.{i}");
            // Full-attention layers are the only ones that keep a growing cache.
            if !cfg.is_sliding[i] {
                k_cache.push(GpuBuf::alloc(&cuda, max_seq * kv_dim * 2)?);
                v_cache.push(GpuBuf::alloc(&cuda, max_seq * kv_dim * 2)?);
            } else {
                k_cache.push(GpuBuf::alloc(&cuda, max_seq * kv_dim * 2)?);
                v_cache.push(GpuBuf::alloc(&cuda, max_seq * kv_dim * 2)?);
            }
            layers.push(Layer {
                attn_norm: load_vec(&gguf, &format!("{pre}.attn_norm.weight"), &cuda)?,
                attn_post_norm: load_vec(&gguf, &format!("{pre}.post_attention_norm.weight"), &cuda)?,
                ffn_norm: load_vec(&gguf, &format!("{pre}.ffn_norm.weight"), &cuda)?,
                ffn_post_norm: load_vec(&gguf, &format!("{pre}.post_ffw_norm.weight"), &cuda)?,
                q_norm: load_vec(&gguf, &format!("{pre}.attn_q_norm.weight"), &cuda)?,
                k_norm: load_vec(&gguf, &format!("{pre}.attn_k_norm.weight"), &cuda)?,
                wq: Dense::load(&gguf, &format!("{pre}.attn_q.weight"), &cuda)?,
                wk: Dense::load(&gguf, &format!("{pre}.attn_k.weight"), &cuda)?,
                wv: Dense::load(&gguf, &format!("{pre}.attn_v.weight"), &cuda)?,
                wo: Dense::load(&gguf, &format!("{pre}.attn_output.weight"), &cuda)?,
                w_gate: Dense::load(&gguf, &format!("{pre}.attn_gate.weight"), &cuda)?,
                ffn_gate: Dense::load(&gguf, &format!("{pre}.ffn_gate.weight"), &cuda)?,
                ffn_up: Dense::load(&gguf, &format!("{pre}.ffn_up.weight"), &cuda)?,
                ffn_down: Dense::load(&gguf, &format!("{pre}.ffn_down.weight"), &cuda)?,
            });
        }

        let tok_emb = gguf.tensor("token_embd.weight")?.clone();
        let output_norm = load_vec(&gguf, "output_norm.weight", &cuda)?;
        let output = Dense::load(&gguf, "output.weight", &cuda)?;
        if cfg.vocab_size == 0 || cfg.vocab_size != output.rows {
            cfg.vocab_size = output.rows;
        }

        let q8 = |n: usize| (n / 32) * 40;
        let x = GpuBuf::alloc(&cuda, dim * 4)?;
        let x_norm = GpuBuf::alloc(&cuda, dim * 4)?;
        let x_q8 = GpuBuf::alloc(&cuda, q8(dim))?;
        let x_q8_raw = GpuBuf::alloc(&cuda, q8(dim))?;
        let q = GpuBuf::alloc(&cuda, q_dim * 4)?;
        let k = GpuBuf::alloc(&cuda, kv_dim * 4)?;
        let v = GpuBuf::alloc(&cuda, kv_dim * 4)?;
        let gate = GpuBuf::alloc(&cuda, q_dim * 4)?;
        let attn_out = GpuBuf::alloc(&cuda, q_dim * 4)?;
        let attn_out_q8 = GpuBuf::alloc(&cuda, q8(q_dim))?;
        let tmp = GpuBuf::alloc(&cuda, dim * 4)?;
        let ffn_gate = GpuBuf::alloc(&cuda, cfg.ffn_dim * 4)?;
        let ffn_up = GpuBuf::alloc(&cuda, cfg.ffn_dim * 4)?;
        let ffn_q8 = GpuBuf::alloc(&cuda, q8(cfg.ffn_dim))?;
        let logits = GpuBuf::alloc(&cuda, cfg.vocab_size * 4)?;
        let ones = GpuBuf::alloc(&cuda, dim * 4)?;
        let ones_bytes = vec![1.0f32; dim];
        cuda.h2d(
            ones.ptr,
            unsafe { std::slice::from_raw_parts(ones_bytes.as_ptr() as *const u8, dim * 4) },
        )?;

        eprintln!(
            "[muse-glimmer] loaded {} layers, dim {}, ffn {}, {} heads / {} kv, sliding {} ({} sliding / {} full), ctx {} in {:.1}s",
            cfg.n_layers, cfg.dim, cfg.ffn_dim, cfg.n_heads, cfg.n_kv_heads,
            cfg.sliding_window,
            cfg.is_sliding.iter().filter(|&&s| s).count(),
            cfg.is_sliding.iter().filter(|&&s| !s).count(),
            max_seq, dur_s(t0.elapsed()) as f64
        );

        Ok(Self {
            cfg,
            tokenizer,
            cuda,
            kernels,
            gguf,
            tok_emb,
            output_norm,
            output,
            layers,
            k_cache,
            v_cache,
            x,
            x_norm,
            x_q8,
            x_q8_raw,
            q,
            k,
            v,
            gate,
            attn_out,
            attn_out_q8,
            tmp,
            ffn_gate,
            ffn_up,
            ffn_q8,
            logits,
            ones,
            cpu_logits: vec![0.0; 0],
            cpu_x: vec![0.0; 0],
            kv_pos: 0,
            max_seq,
            dump_pos: std::env::var("FERROUS_MG_DUMP_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            dump_layers: std::env::var("FERROUS_MG_DUMP_LAYERS")
                .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
                .unwrap_or_else(|_| vec![0]),
        })
    }

    #[inline]
    fn dbg_sync(&self, stream: crate::cuda::CuStream, op: &str) -> Result<(), String> {
        if std::env::var_os("FERROUS_MG_DEBUG").is_none() {
            return Ok(());
        }
        eprintln!("[mg-dbg] {op}");
        self.cuda.sync_stream(stream).map_err(|e| format!("muse-glimmer {op}: {e}"))
    }

    fn dump(&self, il: usize, tag: &str, ptr: CuDevicePtr, n: usize) {
        if std::env::var_os("FERROUS_MG_DUMP").is_none() {
            return;
        }
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        let mut v = vec![0.0f32; n];
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
        if self.cuda.d2h(bytes, ptr).is_ok() {
            let _ = std::fs::create_dir_all("/tmp/mg_dump");
            let _ = std::fs::write(format!("/tmp/mg_dump/l{il}_{tag}.bin"), bytes);
        }
    }

    #[inline]
    fn mm(&self, w: &Dense, x: CuDevicePtr, x_q8: CuDevicePtr, y: CuDevicePtr) -> Result<(), String> {
        self.kernels.gemv(
            &self.cuda,
            w.ty,
            w.buf.ptr,
            x,
            x_q8,
            y,
            0,
            w.rows as i32,
            w.cols as i32,
            1,
            false,
            self.cuda.compute_stream,
        )
    }

    /// One token through the stack. Batch 1 by construction: the sliding-window layers
    /// make the prefill kernel's window bookkeeping awkward and correctness matters more
    /// than prefill throughput here.
    pub fn forward_token(&mut self, token: u32, stats: &mut RunStats) -> Result<(), String> {
        let stream = self.cuda.compute_stream;
        let dim = self.cfg.dim;
        let n_heads = self.cfg.n_heads as i32;
        let n_kv_heads = self.cfg.n_kv_heads as i32;
        let head_dim = self.cfg.head_dim as i32;
        let q_dim = (self.cfg.n_heads * self.cfg.head_dim) as i32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as i32;
        let start_pos = self.kv_pos as i32;
        let eps = self.cfg.rms_eps;

        // Embedding row (any quant) → x
        let row_bytes = self.tok_emb.ggml_type.row_bytes(dim);
        let off = (token as usize).min(self.cfg.vocab_size - 1) * row_bytes;
        let raw = &self.gguf.tensor_bytes(&self.tok_emb)[off..off + row_bytes];
        let mut row = vec![0.0f32; dim];
        dequantize_row(self.tok_emb.ggml_type, raw, &mut row);
        let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, dim * 4) };
        self.cuda.h2d(self.x.ptr, bytes)?;

        if self.kv_pos == self.dump_pos {
            self.dump(999, "x_emb", self.x.ptr, dim);
        }

        // The graph RMS-normalises the token embedding before layer 0 (weightless).
        self.kernels.rms_norm_and_q8_1(
            &self.cuda, self.x.ptr, self.ones.ptr, self.x.ptr, self.x_q8.ptr,
            dim as i32, eps, 1, stream,
        )?;
        if self.kv_pos == self.dump_pos {
            self.dump(999, "x_emb_norm", self.x.ptr, dim);
        }

        for il in 0..self.cfg.n_layers {
            let l = &self.layers[il];

            // pre-attention norm
            self.kernels.rms_norm_and_q8_1(
                &self.cuda, self.x.ptr, l.attn_norm.ptr,
                self.x_norm.ptr, self.x_q8.ptr, dim as i32, eps, 1, stream,
            )?;
            self.dbg_sync(stream, "attn_norm")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "x_norm", self.x_norm.ptr, dim); }

            // gate is wqkv_gate @ attn_inp, i.e. the post-attn_norm hidden state
            self.mm(&l.w_gate, self.x_norm.ptr, self.x_q8.ptr, self.gate.ptr)?;
            self.dbg_sync(stream, "gate")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "gate", self.gate.ptr, self.cfg.n_heads * self.cfg.head_dim); }

            self.mm(&l.wq, self.x_norm.ptr, self.x_q8.ptr, self.q.ptr)?;
            self.dbg_sync(stream, "wq")?;
            self.mm(&l.wk, self.x_norm.ptr, self.x_q8.ptr, self.k.ptr)?;
            self.dbg_sync(stream, "wk")?;
            self.mm(&l.wv, self.x_norm.ptr, self.x_q8.ptr, self.v.ptr)?;
            self.dbg_sync(stream, "wv")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) {
                self.dump(il, "q", self.q.ptr, self.cfg.n_heads * self.cfg.head_dim);
                self.dump(il, "k", self.k.ptr, self.cfg.n_kv_heads * self.cfg.head_dim);
                self.dump(il, "v", self.v.ptr, self.cfg.n_kv_heads * self.cfg.head_dim);
            }

            // QK-RMSNorm per head (absorbed qk_scale is baked into the GGUF weights)
            self.kernels.rms_norm_heads(&self.cuda, self.q.ptr, l.q_norm.ptr, n_heads, head_dim, eps, 1, stream)?;
            self.dbg_sync(stream, "qknorm_q")?;
            self.kernels.rms_norm_heads(&self.cuda, self.k.ptr, l.k_norm.ptr, n_kv_heads, head_dim, eps, 1, stream)?;
            self.dbg_sync(stream, "qknorm_k")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) {
                self.dump(il, "q_normed", self.q.ptr, self.cfg.n_heads * self.cfg.head_dim);
                self.dump(il, "k_normed", self.k.ptr, self.cfg.n_kv_heads * self.cfg.head_dim);
            }

            // Sliding layers are RoPE; the full-attention layers are NoPE.
            if self.cfg.is_sliding[il] {
                self.kernels.rope(
                    &self.cuda, self.q.ptr, self.k.ptr, n_heads, n_kv_heads, head_dim,
                    start_pos, 0, 1, self.cfg.rope_base_swa, 1.0, 0.0, 1.0, 32.0, 1.0, 1_048_576, 0, stream,
                )?;
            }

            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) {
                self.dump(il, "q_rope", self.q.ptr, self.cfg.n_heads * self.cfg.head_dim);
                self.dump(il, "k_rope", self.k.ptr, self.cfg.n_kv_heads * self.cfg.head_dim);
            }

            self.kernels.kv_update_f16(
                &self.cuda, self.k.ptr, self.v.ptr,
                self.k_cache[il].ptr, self.v_cache[il].ptr,
                n_kv_heads, head_dim, start_pos, 0, self.max_seq as i32, 1, 0, 0, stream,
            )?;
            self.dbg_sync(stream, "kv_update")?;

            let window = if self.cfg.is_sliding[il] { self.cfg.sliding_window as i32 } else { 0 };
            let scale = 1.0 / (head_dim as f32).sqrt();
            let fuse_q8 = !l.wo.needs_f32();
            self.kernels.gqa_attention_f16(
                &self.cuda, self.q.ptr, self.k_cache[il].ptr, self.v_cache[il].ptr,
                0, self.gate.ptr,
                self.attn_out.ptr,
                if fuse_q8 { self.attn_out_q8.ptr } else { 0 },
                n_heads, n_kv_heads, head_dim, start_pos, 0, window, scale, 1, 0, 0, stream,
            )?;
            self.dbg_sync(stream, "attention")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "attn_out", self.attn_out.ptr, self.cfg.n_heads * self.cfg.head_dim); }
            if !fuse_q8 {
                self.kernels.quantize_q8_1(&self.cuda, self.attn_out.ptr, self.attn_out_q8.ptr, q_dim, 1, stream)?;
            }

            // o_proj writes straight into x (add), then post-norm + residual.
            // x currently holds the layer input, so keep a copy for the residual add.
            self.mm(&l.wo, self.attn_out.ptr, self.attn_out_q8.ptr, self.tmp.ptr)?;
            self.dbg_sync(stream, "wo")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "wo", self.tmp.ptr, dim); }
            self.kernels.rms_norm(&self.cuda, self.tmp.ptr, l.attn_post_norm.ptr, self.tmp.ptr, dim as i32, self.cfg.post_norm_eps, 1, stream)?;
            self.dbg_sync(stream, "attn_post_norm")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "attn_post", self.tmp.ptr, dim); }
            self.kernels.vec_add(&self.cuda, self.x.ptr, self.tmp.ptr, dim as i32, stream)?;
            self.dbg_sync(stream, "attn_residual")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "x_res", self.x.ptr, dim); }

            // FFN
            self.kernels.rms_norm_and_q8_1(
                &self.cuda, self.x.ptr, l.ffn_norm.ptr,
                self.x_norm.ptr, self.x_q8.ptr, dim as i32, eps, 1, stream,
            )?;
            self.mm(&l.ffn_gate, self.x_norm.ptr, self.x_q8.ptr, self.ffn_gate.ptr)?;
            self.dbg_sync(stream, "ffn_gate")?;
            self.mm(&l.ffn_up, self.x_norm.ptr, self.x_q8.ptr, self.ffn_up.ptr)?;
            self.dbg_sync(stream, "ffn_up")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) {
                self.dump(il, "ffn_gate_out", self.ffn_gate.ptr, self.cfg.ffn_dim);
                self.dump(il, "ffn_up_out", self.ffn_up.ptr, self.cfg.ffn_dim);
            }
            self.kernels.swiglu_and_q8_1(
                &self.cuda, self.ffn_gate.ptr, self.ffn_up.ptr, self.ffn_q8.ptr,
                self.cfg.ffn_dim as i32, 1, stream,
            )?;
            self.mm(&l.ffn_down, self.ffn_gate.ptr, self.ffn_q8.ptr, self.tmp.ptr)?;
            self.dbg_sync(stream, "ffn_down")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "ffn_down", self.tmp.ptr, dim); }
            self.kernels.rms_norm(&self.cuda, self.tmp.ptr, l.ffn_post_norm.ptr, self.tmp.ptr, dim as i32, self.cfg.post_norm_eps, 1, stream)?;
            self.dbg_sync(stream, "ffn_post_norm")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "ffn_post", self.tmp.ptr, dim); }
            self.kernels.vec_add(&self.cuda, self.x.ptr, self.tmp.ptr, dim as i32, stream)?;
            self.dbg_sync(stream, "ffn_residual")?;
            if self.kv_pos == self.dump_pos && self.dump_layers.contains(&il) { self.dump(il, "x_res2", self.x.ptr, dim); }

            let _ = kv_dim;
        }

        // final norm + head
        self.kernels.rms_norm_and_q8_1(
            &self.cuda, self.x.ptr, self.output_norm.ptr,
            self.x_norm.ptr, self.x_q8.ptr, dim as i32, eps, 1, stream,
        )?;
        self.dbg_sync(stream, "output_norm")?;
        if self.kv_pos == self.dump_pos {
            self.dump(999, "out_norm", self.x_norm.ptr, dim);
        }
        self.mm(&self.output, self.x_norm.ptr, self.x_q8.ptr, self.logits.ptr)?;
        self.dbg_sync(stream, "lm_head")?;
        if self.kv_pos == self.dump_pos {
            self.dump(999, "logits_raw", self.logits.ptr, self.cfg.vocab_size);
        }
        let v = self.cfg.vocab_size as i32;
        if (self.cfg.logit_scale - 1.0).abs() > 1e-6 {
            self.kernels.vec_scale(&self.cuda, self.logits.ptr, self.cfg.logit_scale, v, stream)?;
        }
        if self.kv_pos == self.dump_pos && std::env::var_os("FERROUS_MG_DUMP").is_some() {
            self.dump(999, "logits_scaled", self.logits.ptr, v as usize);
        }
        if self.cfg.softcap > 0.0 {
            self.kernels.logit_softcap(&self.cuda, self.logits.ptr, self.cfg.softcap, v, stream)?;
        }
        if self.kv_pos == self.dump_pos && std::env::var_os("FERROUS_MG_DUMP").is_some() {
            self.dump(999, "logits_final", self.logits.ptr, v as usize);
        }

        self.kv_pos += 1;
        Ok(())
    }

    pub fn logits_row_mut(&mut self) -> &mut [f32] {
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        let n = self.cfg.vocab_size;
        if self.cpu_logits.len() != n {
            self.cpu_logits = vec![0.0f32; n];
        }
        let bytes = unsafe { std::slice::from_raw_parts_mut(self.cpu_logits.as_mut_ptr() as *mut u8, n * 4) };
        let _ = self.cuda.d2h(bytes, self.logits.ptr);
        &mut self.cpu_logits
    }

    pub fn reset_cache(&mut self) {
        self.kv_pos = 0;
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &mut crate::sampler::Sampler,
        mut on_token: impl FnMut(u32, &Tokenizer),
    ) -> Result<(Vec<u32>, RunStats), String> {
        let mut stats = RunStats::default();
        let t_prefill = Instant::now();
        for &t in prompt {
            self.forward_token(t, &mut stats)?;
        }
        self.cuda.sync_stream(self.cuda.compute_stream)?;
        stats.prompt_tokens = prompt.len();
        stats.prompt_time_s = dur_s(t_prefill.elapsed());

        let mut out = Vec::with_capacity(max_new);
        let mut hist: Vec<u32> = prompt.to_vec();
        let t_decode = Instant::now();
        for _ in 0..max_new {
            let t_step = Instant::now();
            let tok = {
                if std::env::var_os("FERROUS_MG_TOKENS").is_some() {
                    let n = self.cfg.vocab_size;
                    let mut v = vec![0.0f32; n];
                    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
                    let _ = self.cuda.sync_stream(self.cuda.compute_stream);
                    let _ = self.cuda.d2h(b, self.logits.ptr);
                    let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                    for (i, &x) in v.iter().enumerate() {
                        if x > bv {
                            bv = x;
                            bi = i;
                        }
                    }
                    eprintln!("[mg-direct] idx={} val={:.3}", bi, bv);
                }
                let lg = self.logits_row_mut();
                if std::env::var_os("FERROUS_MG_TOKENS").is_some() {
                    let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                    for (i, &v) in lg.iter().enumerate() {
                        if v > bv {
                            bv = v;
                            bi = i;
                        }
                    }
                    eprintln!("[mg-argmax] idx={} val={:.3} len={} nan={}", bi, bv, lg.len(),
                        lg.iter().filter(|v| !v.is_finite()).count());
                }
                sampler.sample(lg, &hist)
            };
            out.push(tok);
            hist.push(tok);
            on_token(tok, &self.tokenizer);
            stats.decode_tokens += 1;
            if stats.first5_tokens == 0 && stats.decode_tokens == 5 {
                stats.first5_tokens = 5;
            }
            if self.tokenizer.is_stop(tok) {
                break;
            }
            self.forward_token(tok, &mut stats)?;
            self.cuda.sync_stream(self.cuda.compute_stream)?;
            let _ = t_step.elapsed();
        }
        stats.decode_time_s = dur_s(t_decode.elapsed());
        let _ = self.cpu_x.len();
        Ok((out, stats))
    }

    pub fn free(&mut self) {
        let cuda = &self.cuda;
        for l in self.layers.iter_mut() {
            l.attn_norm.free_with(cuda);
            l.attn_post_norm.free_with(cuda);
            l.ffn_norm.free_with(cuda);
            l.ffn_post_norm.free_with(cuda);
            l.q_norm.free_with(cuda);
            l.k_norm.free_with(cuda);
            l.wq.buf.free_with(cuda);
            l.wk.buf.free_with(cuda);
            l.wv.buf.free_with(cuda);
            l.wo.buf.free_with(cuda);
            l.w_gate.buf.free_with(cuda);
            l.ffn_gate.buf.free_with(cuda);
            l.ffn_up.buf.free_with(cuda);
            l.ffn_down.buf.free_with(cuda);
        }
        for b in self.k_cache.iter_mut().chain(self.v_cache.iter_mut()) {
            b.free_with(cuda);
        }
    }
}
