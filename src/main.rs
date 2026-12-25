#![allow(dead_code)]
mod cuda;
mod deepseek;
mod dflash2;
mod disk_cache;
mod gguf;
mod gpu_ops;
mod grammar;
mod hwprofile;
mod iq_tables;
mod launcher;
mod model;
mod nemochonk;
mod profiler;
mod quant;
mod museglimmer;
mod qwen35;
mod qwen4;
mod quest;
mod sampler;
mod server;
mod spec;
mod spec_adapt;
mod techniques;
mod tiered;
mod tokenizer;
mod vision;

#[cfg(test)]
mod tests;

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use cuda::CudaContext;
use gguf::GgufFile;
use gpu_ops::GpuKernels;
use model::{LlmModel, LoadOptions};
use profiler::{HW_NVME_QD8_GBS, HW_RAM_BW_GBS, HW_VRAM_BW_GBS, RunStats};
use sampler::{Sampler, SamplerConfig};
use spec::{SpecMode, generate, generate_incremental};
use tokenizer::Tokenizer;

/// Incremental UTF-8 live token streamer (zero garbled multi-byte emojis/punctuation!)
struct StreamPrinter {
    pending: Vec<u8>,
}

impl StreamPrinter {
    fn new() -> Self {
        Self { pending: Vec::new() }
    }

    fn push_token(&mut self, tok: u32, tokenizer: &Tokenizer) {
        if tokenizer.is_stop(tok) {
            return;
        }
        let bytes = tokenizer.decode_token_bytes(tok);
        if bytes.is_empty() {
            return;
        }
        self.pending.extend_from_slice(&bytes);
        let mut stdout = io::stdout();
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let _ = stdout.write_all(s.as_bytes());
                let _ = stdout.flush();
                self.pending.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let _ = stdout.write_all(&self.pending[..valid]);
                    let _ = stdout.flush();
                    self.pending.drain(..valid);
                }
                if e.error_len().is_some() {
                    // Invalid byte sequence: flush lossily so stream never stalls
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    let _ = stdout.write_all(s.as_bytes());
                    let _ = stdout.flush();
                    self.pending.clear();
                }
            }
        }
    }

    fn finish(&mut self) {
        let mut stdout = io::stdout();
        if !self.pending.is_empty() {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            let _ = stdout.write_all(s.as_bytes());
            self.pending.clear();
        }
        let _ = writeln!(stdout);
        let _ = stdout.flush();
    }
}

fn print_usage() {
    eprintln!(
        r#"lumiserve-llm - Pure Rust + CUDA PTX + AVX2/AVX-512 Sparse MoE Inference Engine & OpenAI Server

USAGE:
  lumiserve-llm serve   --model <file.gguf> [OPTIONS]   # OpenAI-compatible HTTP/SSE server (Lumiverse / SillyTavern)
  lumiserve-llm chat    --model <file.gguf> [OPTIONS]   # Interactive live-streaming chat
  lumiserve-llm run     --model <file.gguf> [OPTIONS]
  lumiserve-llm bench   --model <file.gguf> [OPTIONS]
  lumiserve-llm profile --model <file.gguf> [OPTIONS]
  lumiserve-llm info    --model <file.gguf>

OPTIONS:
  --model <PATH>        Path to GGUF v2/v3 model file
  --prompt <TEXT>       Input prompt text
  --chat                Wrap prompt in architecture chat template
  --host <ADDR>         Bind address for `serve` (default: 127.0.0.1)
  --port <N>            TCP port for `serve` (default: 8080)
  --alias, -a <NAME>    Override served model ID/name for `serve` (default: derived from filename)
  --reasoning-format <M> Reasoning extraction for `serve`: auto | none (default: auto)
  --max-tokens <N>      Tokens to generate (default: 128, chat: 512, serve: 2048)
  --ctx <N>             Max context / KV cache length (default: 2048)
  --kv-quant <TYPE>     KV cache quantization for both K and V: f16 | q8_0 | q5_0 | q4_1 | q4_0
                        (default: f16; q8_0 automatically on cards with <= 10 GB VRAM)
  --cache-type-k <TYPE> Override K cache quant (-ctk): f16 | q8_0 | q5_0 | q4_1 | q4_0
  --cache-type-v <TYPE> Override V cache quant (-ctv): f16 | q8_0 | q5_0 | q4_1 | q4_0
  --temp <F>            Sampling temperature (0.0 = greedy, default: 0.0)
  --top-k <N>           Top-K sampling (0 = disabled, default: 40)
  --top-p <F>           Top-P nucleus sampling (default: 0.9)
  --min-p <F>           Min-P sampling (default: 0.0 = disabled)
  --repeat-penalty <F>  Repetition penalty (default: 1.0)
  --presence-penalty <F> Presence penalty (default: 0.0)
  --frequency-penalty <F> Frequency penalty (default: 0.0)
  --dry-multiplier <F>  DRY repetition penalty multiplier (default: 0.0)
  --dry-base <F>        DRY exponential base (default: 1.75)
  --dry-allowed-length <N> DRY allowed match length (default: 2)
  --dry-penalty-last-n <N> DRY lookback window (default: 64)
  --xtc-probability <F> XTC exclusion probability (default: 0.0)
  --xtc-threshold <F>   XTC probability threshold (default: 0.10)
  --seed <N>            PRNG seed (default: 42)
  --enable <LIST>       Comma-separated experimental techniques (docs/qwen4-specialization.md)
  --hw-info             Print the detected device profile and the derived memory plan, then exit
  --vram-mb <N>         Explicit VRAM budget in MiB (0 = auto, scaled to the card)
  --ram-mb <N>          Explicit RAM expert cache budget in MiB (0 = auto)
  --threads <N>         CPU worker threads for RAM experts (0 = auto)
  --spec <MODE>         Speculative decoding: none | ngram | ngram-mod | ngram+mtp | draft | mtp | dflash2
  --draft-model <PATH>  Small GGUF draft model for `--spec draft` or `--spec dflash2`
  --mtp-model <PATH>    Sidecar MTP GGUF (auto-detected `mtp*.gguf` if omitted)
  --spec-ngram-match <N> Lookup length for ngram-mod / ngram+mtp (default: 12)
  --spec-ngram-min <N>  Min draft tokens for ngram-mod (default: 2)
  --spec-ngram-max <N>  Max draft tokens for ngram-mod (default: 16)
  --ple <PATH>          Optional Split-2 PLE Engram GGUF for Qwen4-35B-A3B (auto-detected if omitted)
  --mmproj <PATH>       Optional vision projector GGUF (`mmproj*.gguf`, auto-detected if in model folder)
  --no-mmproj           Disable automatic `mmproj*.gguf` discovery
  --image <PATH>        Attach an image file for `run`/`bench`/`profile` (repeatable)
  --image-max-tokens <N> Max visual tokens per image (default: 576 = 768x768)
  --spec-k <N>          Draft lookahead tokens K (default: 4)
  --runs <N>            Number of timed runs for `bench` (default: 2)
  --think / --no-think  Enable or suppress <think> reasoning block (when supported)
  --reasoning-budget <N> Max tokens inside thinking block before closing (unset = unlimited)
  --reasoning-budget-message <TEXT> Optional message emitted when reasoning budget hits
  --no-reasoning-preserve Strip prior assistant reasoning blocks from multi-turn prompts
  --cache-disk <DIR>    Persist prompt/KV/GDP state checkpoints to SSD directory
  --cache-disk-max-size <MIB> Max --cache-disk directory size in MiB (default: 8192)
  --cache-disk-min-tokens <N> Min prompt tokens to store in --cache-disk (default: 1024)
  --ctx-checkpoints <N> Max in-RAM periodic hybrid state checkpoints (default: 0)
  --checkpoint-min-step <N> Min tokens between state checkpoints (default: 4096)
  --no-preload          Disable startup MoE cache pre-warming (for cold-start A/B tests)
  --cpu-only            Force tiered CPU/NVMe path for dense layers (testing)
"#
    );
}

struct CliArgs {
    cmd: String,
    model: String,
    prompt: String,
    system: Option<String>,
    tokens_csv: Option<String>,
    prompts_file: Option<String>,
    multi_turn_file: Option<String>,
    no_bos: bool,
    enable: Vec<String>,
    max_batch: usize,
    chat: bool,
    max_tokens: usize,
    ctx: usize,
    ctx_explicit: bool,
    hw_info: bool,
    kv_explicit: bool,
    kv_type_k: quant::KvQuant,
    kv_type_v: quant::KvQuant,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    dry_multiplier: f32,
    dry_base: f32,
    dry_allowed_length: usize,
    dry_penalty_last_n: usize,
    xtc_probability: f32,
    xtc_threshold: f32,
    seed: u64,
    vram_mb: usize,
    ram_mb: usize,
    threads: usize,
    spec: String,
    spec_ngram_match: usize,
    spec_ngram_min: usize,
    spec_ngram_max: usize,
    draft_model: Option<String>,
    mtp_model: Option<String>,
    ple_path: Option<String>,
    mmproj: Option<String>,
    no_mmproj: bool,
    images: Vec<String>,
    image_max_tokens: usize,
    spec_k: usize,
    runs: usize,
    cpu_only: bool,
    think: Option<bool>,
    reasoning_preserve: bool,
    reasoning_budget: Option<usize>,
    reasoning_budget_message: Option<String>,
    cache_disk: Option<String>,
    cache_disk_max_mib: usize,
    cache_disk_min_tokens: usize,
    ctx_checkpoints: usize,
    checkpoint_min_step: usize,
    preload: bool,
    host: String,
    port: u16,
    alias: Option<String>,
    api_key: Option<String>,
    reasoning_format: server::ReasoningFormat,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("Missing subcommand".into());
    }
    let cmd = args[1].clone();
    if cmd == "-h" || cmd == "--help" {
        print_usage();
        std::process::exit(0);
    }

    let is_chat_cmd = cmd == "chat";
    let is_serve_cmd = cmd == "serve";
    let mut cli = CliArgs {
        cmd,
        model: String::new(),
        prompt: "Explain in 3 concise sentences how Mixture-of-Experts language models achieve fast inference.".to_string(),
        system: None,
        tokens_csv: None,
        prompts_file: None,
        multi_turn_file: None,
        no_bos: false,
        enable: Vec::new(),
        max_batch: 0,
        chat: is_chat_cmd,
        max_tokens: if is_serve_cmd { 2048 } else if is_chat_cmd { 512 } else { 128 },
        ctx: 2048,
        ctx_explicit: false,
        hw_info: false,
        kv_explicit: false,
        kv_type_k: quant::KvQuant::F16,
        kv_type_v: quant::KvQuant::F16,
        temp: if is_chat_cmd || is_serve_cmd { 0.7 } else { 0.0 },
        top_k: 40,
        top_p: if is_serve_cmd { 0.95 } else { 0.9 },
        min_p: 0.0,
        repeat_penalty: if is_chat_cmd { 1.08 } else { 1.0 },
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 2,
        dry_penalty_last_n: 64,
        xtc_probability: 0.0,
        xtc_threshold: 0.10,
        seed: 42,
        vram_mb: 0,
        ram_mb: 0,
        threads: 0,
        spec: "none".to_string(),
        spec_ngram_match: 12,
        spec_ngram_min: 2,
        spec_ngram_max: 16,
        draft_model: None,
        mtp_model: None,
        ple_path: None,
        mmproj: None,
        no_mmproj: false,
        images: Vec::new(),
        image_max_tokens: 576,
        spec_k: 4,
        runs: 2,
        cpu_only: false,
        think: None,
        reasoning_preserve: true,
        reasoning_budget: None,
        reasoning_budget_message: None,
        cache_disk: None,
        cache_disk_max_mib: 8192,
        cache_disk_min_tokens: 1024,
        ctx_checkpoints: 0,
        checkpoint_min_step: 4096,
        preload: true,
        host: "127.0.0.1".to_string(),
        port: 8080,
        alias: None,
        api_key: None,
        reasoning_format: server::ReasoningFormat::Auto,
    };

    let mut temp_explicit = false;
    let mut rep_explicit = false;
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<String, String> {
            args.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag {
            "--model" | "-m" => { cli.model = next(i)?; i += 2; }
            "--prompt" | "-p" => { cli.prompt = next(i)?; i += 2; }
            "--system" | "-sys" => { cli.system = Some(next(i)?); i += 2; }
            "--tokens" => { cli.tokens_csv = Some(next(i)?); i += 2; }
            "--prompts-file" => { cli.prompts_file = Some(next(i)?); i += 2; }
            "--multi-turn-file" => { cli.multi_turn_file = Some(next(i)?); i += 2; }
            "--no-bos" => { cli.no_bos = true; i += 1; }
            "--max-batch" => { cli.max_batch = next(i)?.parse().map_err(|_| "bad --max-batch")?; i += 2; }
            "--chat" => { cli.chat = true; i += 1; }
            "--max-tokens" | "-n" => { cli.max_tokens = next(i)?.parse().map_err(|_| "bad --max-tokens")?; i += 2; }
            "--ctx" | "-c" => { cli.ctx = next(i)?.parse().map_err(|_| "bad --ctx")?; cli.ctx_explicit = true; i += 2; }
            "--kv-quant" => {
                let q = quant::KvQuant::from_str(&next(i)?)?;
                cli.kv_type_k = q;
                cli.kv_type_v = q;
                cli.kv_explicit = true;
                i += 2;
            }
            "--cache-type-k" | "-ctk" => { cli.kv_type_k = quant::KvQuant::from_str(&next(i)?)?; cli.kv_explicit = true; i += 2; }
            "--cache-type-v" | "-ctv" => { cli.kv_type_v = quant::KvQuant::from_str(&next(i)?)?; cli.kv_explicit = true; i += 2; }
            "--temp" => { cli.temp = next(i)?.parse().map_err(|_| "bad --temp")?; temp_explicit = true; i += 2; }
            "--top-k" => { cli.top_k = next(i)?.parse().map_err(|_| "bad --top-k")?; i += 2; }
            "--top-p" => { cli.top_p = next(i)?.parse().map_err(|_| "bad --top-p")?; i += 2; }
            "--min-p" => { cli.min_p = next(i)?.parse().map_err(|_| "bad --min-p")?; i += 2; }
            "--repeat-penalty" => { cli.repeat_penalty = next(i)?.parse().map_err(|_| "bad --repeat-penalty")?; rep_explicit = true; i += 2; }
            "--presence-penalty" => { cli.presence_penalty = next(i)?.parse().map_err(|_| "bad --presence-penalty")?; i += 2; }
            "--frequency-penalty" => { cli.frequency_penalty = next(i)?.parse().map_err(|_| "bad --frequency-penalty")?; i += 2; }
            "--dry-multiplier" => { cli.dry_multiplier = next(i)?.parse().map_err(|_| "bad --dry-multiplier")?; i += 2; }
            "--dry-base" => { cli.dry_base = next(i)?.parse().map_err(|_| "bad --dry-base")?; i += 2; }
            "--dry-allowed-length" => { cli.dry_allowed_length = next(i)?.parse().map_err(|_| "bad --dry-allowed-length")?; i += 2; }
            "--dry-penalty-last-n" => { cli.dry_penalty_last_n = next(i)?.parse().map_err(|_| "bad --dry-penalty-last-n")?; i += 2; }
            "--xtc-probability" => { cli.xtc_probability = next(i)?.parse().map_err(|_| "bad --xtc-probability")?; i += 2; }
            "--xtc-threshold" => { cli.xtc_threshold = next(i)?.parse().map_err(|_| "bad --xtc-threshold")?; i += 2; }
            "--seed" => { cli.seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--enable" => { cli.enable.push(next(i)?); i += 2; }
            "--hw-info" => { cli.hw_info = true; i += 1; }
            "--vram-mb" => { cli.vram_mb = next(i)?.parse().map_err(|_| "bad --vram-mb")?; i += 2; }
            "--ram-mb" => { cli.ram_mb = next(i)?.parse().map_err(|_| "bad --ram-mb")?; i += 2; }
            "--threads" | "-t" => { cli.threads = next(i)?.parse().map_err(|_| "bad --threads")?; i += 2; }
            "--spec" => { cli.spec = next(i)?; i += 2; }
            "--spec-ngram-match" => { cli.spec_ngram_match = next(i)?.parse().map_err(|_| "bad --spec-ngram-match")?; i += 2; }
            "--spec-ngram-min" => { cli.spec_ngram_min = next(i)?.parse().map_err(|_| "bad --spec-ngram-min")?; i += 2; }
            "--spec-ngram-max" => { cli.spec_ngram_max = next(i)?.parse().map_err(|_| "bad --spec-ngram-max")?; i += 2; }
            "--draft-model" | "--draft" => { cli.draft_model = Some(next(i)?); i += 2; }
            "--mtp-model" => { cli.mtp_model = Some(next(i)?); i += 2; }
            "--ple" => { cli.ple_path = Some(next(i)?); i += 2; }
            "--mmproj" => { cli.mmproj = Some(next(i)?); i += 2; }
            "--no-mmproj" => { cli.no_mmproj = true; i += 1; }
            "--image" | "-i" => { cli.images.push(next(i)?); i += 2; }
            "--image-max-tokens" => { cli.image_max_tokens = next(i)?.parse().map_err(|_| "bad --image-max-tokens")?; i += 2; }
            "--spec-k" => { cli.spec_k = next(i)?.parse().map_err(|_| "bad --spec-k")?; i += 2; }
            "--runs" => { cli.runs = next(i)?.parse().map_err(|_| "bad --runs")?; i += 2; }
            "--cpu-only" => { cli.cpu_only = true; i += 1; }
            "--think" => { cli.think = Some(true); i += 1; }
            "--no-think" => { cli.think = Some(false); i += 1; }
            "--no-reasoning-preserve" => { cli.reasoning_preserve = false; i += 1; }
            "--reasoning-preserve" => { cli.reasoning_preserve = true; i += 1; }
            "--reasoning-budget" => {
                let v: i64 = next(i)?.parse().map_err(|_| "bad --reasoning-budget")?;
                cli.reasoning_budget = if v >= 0 { Some(v as usize) } else { None };
                i += 2;
            }
            "--reasoning-budget-message" => { cli.reasoning_budget_message = Some(next(i)?); i += 2; }
            "--cache-disk" | "-cdisk" => { cli.cache_disk = Some(next(i)?); i += 2; }
            "--cache-disk-max-size" => { cli.cache_disk_max_mib = next(i)?.parse().map_err(|_| "bad --cache-disk-max-size")?; i += 2; }
            "--cache-disk-min-tokens" => { cli.cache_disk_min_tokens = next(i)?.parse().map_err(|_| "bad --cache-disk-min-tokens")?; i += 2; }
            "--ctx-checkpoints" | "-ctxcp" => { cli.ctx_checkpoints = next(i)?.parse().map_err(|_| "bad --ctx-checkpoints")?; i += 2; }
            "--checkpoint-min-step" | "-cms" => { cli.checkpoint_min_step = next(i)?.parse().map_err(|_| "bad --checkpoint-min-step")?; i += 2; }
            "--no-preload" => { cli.preload = false; i += 1; }
            "--host" => { cli.host = next(i)?; i += 2; }
            "--port" => { cli.port = next(i)?.parse().map_err(|_| "bad --port")?; i += 2; }
            "--alias" | "-a" => { cli.alias = Some(next(i)?); i += 2; }
            "--api-key" => { cli.api_key = Some(next(i)?); i += 2; }
            "--reasoning-format" => {
                let v = next(i)?;
                cli.reasoning_format = match v.to_ascii_lowercase().as_str() {
                    "auto" | "deepseek" | "mistral" => server::ReasoningFormat::Auto,
                    "none" | "off" => server::ReasoningFormat::None,
                    other => return Err(format!("Unknown --reasoning-format '{other}' (expected auto|none)")),
                };
                i += 2;
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if cli.model.is_empty() && !cli.hw_info {
        return Err("Missing required --model <file.gguf>".into());
    }
    // Speculative decoding (MTP / DFlash2 / N-Gram) verifies greedy argmax drafts on GPU (16 B D2H vs 4 MB logits!).
    // In `chat` mode, default to fast greedy sampling when `--spec` is active unless user explicitly passed `--temp`.
    if is_chat_cmd && cli.spec != "none" && !temp_explicit {
        cli.temp = 0.0;
        if !rep_explicit {
            cli.repeat_penalty = 1.0;
        }
    }
    Ok(cli)
}

fn derive_model_id(model_path: &str) -> String {
    let stem = std::path::Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lumiserve-model");
    // Strip split suffix like "-00001-of-00002" for cleaner UI display
    if let Some(pos) = stem.rfind("-of-") {
        let prefix = &stem[..pos];
        if let Some(dash) = prefix.rfind('-') {
            if prefix[dash + 1..].chars().all(|c| c.is_ascii_digit())
                && stem[pos + 4..].chars().all(|c| c.is_ascii_digit())
            {
                return prefix[..dash].to_string();
            }
        }
    }
    stem.to_string()
}

fn auto_find_mtp(model_path: &std::path::Path, explicit: Option<&str>) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        return Some(std::path::PathBuf::from(p));
    }
    let dir = model_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    for ent in entries.flatten() {
        let p = ent.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            let low = name.to_ascii_lowercase();
            if low.starts_with("mtp") && low.ends_with(".gguf") {
                return Some(p);
            }
        }
    }
    None
}

/// Qwen4-35B-A3B is trained for far more context than the generic 2 KiB default, and its
/// built-in MTP head is the cheapest speedup available. Nudge the defaults towards the
/// model instead of making every run rediscover them, without overriding explicit flags.
fn apply_qwen4_profile(cli: &mut CliArgs, arch: &str, tech: &techniques::Techniques) {
    if arch != "qwen4exp" {
        return;
    }
    if !cli.ctx_explicit {
        cli.ctx = 16_384;
        eprintln!("[qwen4] --ctx defaulted to 16384 for this model (pass --ctx to override)");
    }
    if cli.spec == "none" {
        eprintln!("[qwen4] tip: --spec mtp uses the model's built-in MTP head; --spec ngram helps on long shared prefixes");
    } else if tech.adaptive_spec {
        eprintln!("[qwen4] adaptive-spec: verification depth now follows measured acceptance, capped at --spec-k");
    }
}

/// Qwen3.8-27B and its abliterated builds are dense hybrids — 64 layers of Gated DeltaNet
/// plus full attention on the `qwen35` path, no expert pool. That path has its own loader
/// and no speculative decoding, so say so rather than let --spec silently do nothing.
fn apply_qwen35_profile(cli: &mut CliArgs, arch: &str) {
    if arch != "qwen35" {
        return;
    }
    if !cli.ctx_explicit {
        cli.ctx = 16_384;
        eprintln!("[qwen35] --ctx defaulted to 16384 for this dense hybrid (pass --ctx to override)");
    }
    if cli.spec != "none" {
        eprintln!("[qwen35] --spec {} is not wired into this loader yet; running plain decode", cli.spec);
    }
}

fn print_hw_info(hw: &hwprofile::HwProfile) {
    println!("device       : {}", hw.device);
    println!("compute      : {} ({} SMs, {} MB L2)", hw.arch_name(), hw.sm_count, hw.l2_mb);
    println!("blackwell    : {}", hw.is_blackwell());
    println!("vram         : {} MB free / {} MB total", hw.vram_free_mb, hw.vram_total_mb);
    println!(
        "vram reserve : {} MB -> expert-cache budget {} MB",
        hw.vram_headroom_mb(),
        hw.vram_budget_mb()
    );
    println!("system ram   : {} MB avail / {} MB total", hw.ram_avail_mb, hw.ram_total_mb);
    println!(
        "ram reserve  : {} MB -> expert-cache budget {} MB",
        hw.ram_reserve_mb(),
        hw.ram_cache_mb()
    );
    println!("kv default   : {:?}", hw.default_kv_quant());
}

/// Fill unset memory knobs from the detected device, so a 16 GB RAM / 8 GB VRAM
/// desktop lands on a plan that survives a live compositor instead of one sized to
/// the brim. Anything passed on the command line wins.
fn apply_hw_profile(cli: &mut CliArgs, hw: &hwprofile::HwProfile, kv_explicit: bool) {
    if cli.vram_mb == 0 {
        cli.vram_mb = hw.vram_budget_mb();
    }
    if cli.ram_mb == 0 {
        cli.ram_mb = hw.ram_cache_mb();
    }
    if !kv_explicit {
        let q = hw.default_kv_quant();
        if q != cli.kv_type_k {
            eprintln!("[hw] kv cache -> {q:?} (pass --kv-quant f16 to keep full precision)");
        }
        cli.kv_type_k = q;
        cli.kv_type_v = q;
    }
}

fn build_sampler_cfg(cli: &CliArgs) -> SamplerConfig {
    SamplerConfig {
        temperature: cli.temp,
        top_k: cli.top_k,
        top_p: cli.top_p,
        min_p: cli.min_p,
        repeat_penalty: cli.repeat_penalty,
        repeat_last_n: 64,
        presence_penalty: cli.presence_penalty,
        frequency_penalty: cli.frequency_penalty,
        dry_multiplier: cli.dry_multiplier,
        dry_base: cli.dry_base,
        dry_allowed_length: cli.dry_allowed_length,
        dry_penalty_last_n: cli.dry_penalty_last_n,
        xtc_probability: cli.xtc_probability,
        xtc_threshold: cli.xtc_threshold,
        seed: cli.seed,
    }
}

fn build_server_config(cli: &CliArgs, sampler_cfg: SamplerConfig, spec_mode: SpecMode) -> Result<server::ServerConfig, String> {
    let cache_disk = if let Some(ref dir) = cli.cache_disk {
        Some(disk_cache::DiskPromptCache::open(dir, cli.cache_disk_max_mib, cli.cache_disk_min_tokens)?)
    } else {
        None
    };
    Ok(server::ServerConfig {
        host: cli.host.clone(),
        port: cli.port,
        model_id: cli.alias.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| derive_model_id(&cli.model)),
        api_key: cli.api_key.clone().filter(|s| !s.is_empty()),
        model_path: cli.model.clone(),
        default_max_tokens: cli.max_tokens,
        default_sampler: sampler_cfg,
        default_think: cli.think,
        spec_mode,
        reasoning_format: cli.reasoning_format,
        reasoning_preserve: cli.reasoning_preserve,
        reasoning_budget: cli.reasoning_budget,
        reasoning_budget_message: cli.reasoning_budget_message.clone(),
        cache_disk,
        ctx_checkpoints: cli.ctx_checkpoints,
        checkpoint_min_step: cli.checkpoint_min_step,
    })
}

fn cmd_info(model_path: &str) -> Result<(), String> {
    let g = GgufFile::open_all_splits(model_path)?;
    let total_tensor_bytes: usize = g.tensors.values().map(|t| t.nbytes).sum();
    let mut by_type = std::collections::BTreeMap::<&str, (usize, usize)>::new();
    for t in g.tensors.values() {
        let e = by_type.entry(t.ggml_type.name()).or_default();
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("GGUF File    : {} ({} shard{})", model_path, g.shard_paths.len(), if g.shard_paths.len() == 1 { "" } else { "s" });
    println!("Version      : v{} | Arch: {} | Tensors: {} | Shard0: {:.2} GB", g.version, g.arch(), g.tensors.len(), g.mmap.len() as f64 / 1e9);
    println!("Tensor Data  : {:.2} GB (alignment={})", total_tensor_bytes as f64 / 1e9, g.alignment);
    println!("Quant Types  :");
    for (k, (cnt, bytes)) in by_type {
        println!("  {:8}: {:4} tensors ({:7.2} MiB)", k, cnt, bytes as f64 / 1048576.0);
    }
    println!("Hardware Ceilings (measured):");
    println!("  Tier 0 VRAM : {:.2} GB/s | Tier 1 RAM : {:.2} GB/s | Tier 2 NVMe QD=8 : {:.2} GB/s", HW_VRAM_BW_GBS, HW_RAM_BW_GBS, HW_NVME_QD8_GBS);
    Ok(())
}

fn parse_tokens_csv(csv: &str) -> Result<Vec<u32>, String> {
    csv.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().map_err(|_| format!("Invalid token id: {s}")))
        .collect()
}

fn load_prompt_lines(path: &str) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Failed to read {path}: {e}"))?;
    let lines: Vec<String> = raw
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.replace("\\n", "\n"))
        .collect();
    if lines.is_empty() {
        return Err(format!("No prompts found in {path}"));
    }
    Ok(lines)
}

fn print_top_logits(logits: &[f32], tokenizer: &Tokenizer, top_n: usize) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += ((v - max_v) as f64).exp();
        }
    }
    let log_z = max_v as f64 + sum_exp.ln();
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_n + 1);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < top_n || v > top.last().unwrap().1 {
            top.push((i as u32, v));
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > top_n {
                top.truncate(top_n);
            }
        }
    }
    for (rank, (id, logit)) in top.into_iter().enumerate() {
        let logp = logit as f64 - log_z;
        let prob = logp.exp();
        let raw_tok = tokenizer.vocab.get(id as usize).map(|s| s.as_str()).unwrap_or("");
        let decoded = String::from_utf8_lossy(&tokenizer.decode_token_bytes(id)).into_owned();
        println!(
            "#{:<2} id={:<6} logit={:9.4} logprob={:9.5} prob={:.6} piece={:?} decoded={:?}",
            rank + 1, id, logit, logp, prob, raw_tok, decoded
        );
    }
}

fn cmd_tokenize(cli: &CliArgs) -> Result<(), String> {
    let g = GgufFile::open(&cli.model)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let formatted = if cli.chat {
        tok.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
    } else {
        cli.prompt.clone()
    };
    let add_bos_ov = if cli.no_bos { Some(false) } else { None };
    let ids = tok.encode(&formatted, add_bos_ov);
    let id_str: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
    println!("[{}]", id_str.join(", "));
    Ok(())
}

fn run_main() -> Result<(), String> {
    // Double-clicking the exe passes no arguments: open the launcher page.
    if std::env::args().len() < 2 {
        return launcher::run("", 7860);
    }
    let mut cli = parse_args()?;
    let tech = techniques::Techniques::parse(&cli.enable)?;
    if cli.cmd == "info" {
        return cmd_info(&cli.model);
    }
    if cli.cmd == "tokenize" {
        return cmd_tokenize(&cli);
    }
    if cli.cmd == "launcher" {
        return launcher::run(&cli.model, 7860);
    }
    tech.report();
    tech.apply();

    let cuda = Arc::new(CudaContext::new(0)?);
    let hw = hwprofile::HwProfile::detect(&cuda);
    eprintln!("[hw] {}", hw.describe());
    if cli.hw_info {
        print_hw_info(&hw);
        return Ok(());
    }
    let kv_explicit = cli.kv_explicit;
    apply_hw_profile(&mut cli, &hw, kv_explicit);
    let kernels = Arc::new(GpuKernels::load(&cuda)?);

    let spec_mode = match cli.spec.as_str() {
        "none" => SpecMode::None,
        "ngram" => SpecMode::Ngram { n: 3, k: cli.spec_k },
        "ngram-mod" => SpecMode::NgramMod {
            n_match: cli.spec_ngram_match,
            n_min: cli.spec_ngram_min,
            n_max: cli.spec_ngram_max,
        },
        "ngram+mtp" | "ngram-mtp" => SpecMode::NgramThenMtp {
            n_match: cli.spec_ngram_match,
            k_ngram: cli.spec_ngram_max,
            k_mtp: cli.spec_k,
        },
        "mtp" => SpecMode::Mtp { k: cli.spec_k },
        "dflash2" => {
            if cli.draft_model.is_none() {
                return Err("--spec dflash2 requires --draft-model <dflash2.gguf>".into());
            }
            SpecMode::DFlash2 { k: cli.spec_k }
        }
        "draft" => {
            if cli.draft_model.is_none() {
                return Err("--spec draft requires --draft-model <path>".into());
            }
            SpecMode::Draft { k: cli.spec_k }
        }
        other => return Err(format!("Unknown --spec mode: {other} (expected none|ngram|ngram-mod|ngram+mtp|draft|mtp|dflash2)")),
    };
    let mtp_path = auto_find_mtp(std::path::Path::new(&cli.model), cli.mtp_model.as_deref());
    if let Some(ref mp) = cli.mtp_model {
        if !std::path::Path::new(mp).exists() {
            return Err(format!("--mtp-model file not found: {mp}"));
        }
    }

    // Resolve optional vision projector (`--mmproj` explicit or auto-discovered `mmproj*.gguf` in model dir)
    if let Some(ref mp) = cli.mmproj {
        if !std::path::Path::new(mp).exists() {
            return Err(format!("--mmproj file not found: {mp}"));
        }
    }
    let mmproj_path = vision::auto_find_mmproj(
        std::path::Path::new(&cli.model),
        cli.mmproj.as_deref(),
        cli.no_mmproj,
    );

    // Detect mmproj/vision projectors and dedicated architectures (`deepseek2`, `qwen35`, `qwen4exp`) early!
    let peek_arch = {
        let g = GgufFile::open(&cli.model)?;
        let arch_str = g.arch().to_string();
        if g.get_str("general.type") == Some("mmproj") || arch_str == "clip" {
            return Err(format!(
                "Unsupported GGUF: '{}' is a vision/multimodal projector (general.architecture = '{}', general.type = '{}'). \
                 Multimodal vision projectors (mmproj/CLIP/SigLIP) require a separate vision encoder pipeline and are planned for a dedicated milestone; \
                 please load the companion text language model GGUF instead.",
                g.path.file_name().unwrap_or_default().to_string_lossy(),
                arch_str,
                g.get_str("general.type").unwrap_or("unknown")
            ));
        }
        arch_str
    };

    apply_qwen4_profile(&mut cli, &peek_arch, &tech);
    apply_qwen35_profile(&mut cli, &peek_arch);

    // Detect DeepSeek-V2 / V3 / R1 / Moonlight (`deepseek2`) MLA + MoE architecture early!
    if peek_arch == "deepseek2" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { 8 },
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
            kv_type_k: cli.kv_type_k,
            kv_type_v: cli.kv_type_v,
        };
        let mut ds = deepseek::DeepSeekModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;
        let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
            parse_tokens_csv(csv)?
        } else {
            let formatted = if cli.chat {
                ds.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
            } else {
                cli.prompt.clone()
            };
            ds.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
        };
        let sampler_cfg = build_sampler_cfg(&cli);
        match cli.cmd.as_str() {
            "logits" => {
                if prompt_tokens.is_empty() {
                    return Err("Empty prompt for logits subcommand".into());
                }
                ds.reset_cache()?;
                let mut stats = RunStats::default();
                let max_b = if cli.max_batch > 0 { cli.max_batch } else { 8 };
                let mut idx = 0usize;
                while idx < prompt_tokens.len() {
                    let end = (idx + max_b).min(prompt_tokens.len());
                    ds.forward_tokens(&prompt_tokens[idx..end], &mut stats)?;
                    idx = end;
                }
                let logits: Vec<f32> = ds.logits_row_mut().to_vec();
                print_top_logits(&logits, &ds.tokenizer, 10);
                return Ok(());
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = ds.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = ds.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                println!("{}", ds.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            ds.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = ds.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = ds.generate(&toks_in, cli.max_tokens, &mut sampler, |_, _| {})?;
                        let dec = ds.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut sum_tps = 0.0f64;
                let mut best_tps = 0.0f64;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = ds.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms | decode: {:.2} T/s | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, tps,
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 { sample_out = ds.tokenizer.decode(&toks); }
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm DeepSeek MLA Interactive Chat (live streaming) ===");
                eprintln!("Commands: /stats | /clear | /exit\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if msg == "/clear" || msg == "/reset" {
                        ds.reset_cache()?;
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared.\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats { st.print_summary(true); } else { eprintln!("[chat] No turns run yet."); }
                        continue;
                    }
                    let mut reset_kv = !has_turn || ds.kv_pos + 64 >= ds.max_seq;
                    let txt = if reset_kv {
                        ds.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                    } else {
                        ds.tokenizer.format_chat_followup_ex(msg, cli.think)
                    };
                    let mut toks = ds.tokenizer.encode(&txt, if reset_kv { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !ds.tokenizer.is_stop(last_h) && ds.kv_pos < history.len() {
                                history.pop();
                                toks.insert(0, last_h);
                            } else if ds.tokenizer.is_stop(last_h) && toks.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && ds.kv_pos + toks.len() + 16 >= ds.max_seq {
                        reset_kv = true;
                        let fresh = ds.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                        toks = ds.tokenizer.encode(&fresh, None);
                    }
                    let avail_gen = ds.max_seq.saturating_sub((if reset_kv { 0 } else { ds.kv_pos }) + toks.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = ds.generate_incremental(&toks, &mut history, reset_kv, max_gen, &mut sampler, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    has_turn = true;
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% | ctx {}/{}]\n",
                        stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        ds.kv_pos, ds.max_seq,
                    );
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Muse Glimmer 1.5 (dense, 3 sliding-window + 1 full attention per block).
    if peek_arch == "muse-glimmer" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: 1,
            decode_batch: 1,
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
            kv_type_k: cli.kv_type_k,
            kv_type_v: cli.kv_type_v,
        };
        let mut mg = museglimmer::MuseGlimmerModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;
        let formatted = if cli.chat {
            mg.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
        } else {
            cli.prompt.clone()
        };
        let prompt_tokens = mg.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
        let mut sampler = Sampler::new(build_sampler_cfg(&cli));
        let mut printer = StreamPrinter::new();
        let (_toks, stats) = mg.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |tok, tkr| {
            if std::env::var_os("FERROUS_MG_TOKENS").is_some() {
                eprintln!("[mg-tok] {} {:?} stop={}", tok, tkr.decode_token_bytes(tok), tkr.is_stop(tok));
            }
            printer.push_token(tok, tkr);
        })?;
        printer.finish();
        stats.print_summary(false);
        return Ok(());
    }

    // Detect Qwen3.5 / Qwen3.8 Hybrid-Dense (`qwen35`) architecture early and dispatch to Qwen35Model!
    if peek_arch == "qwen35" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { 16 },
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
            kv_type_k: cli.kv_type_k,
            kv_type_v: cli.kv_type_v,
        };
        let mut q35 = qwen35::Qwen35Model::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;
        let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
            parse_tokens_csv(csv)?
        } else {
            let formatted = if cli.chat {
                q35.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
            } else {
                cli.prompt.clone()
            };
            q35.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
        };
        let sampler_cfg = build_sampler_cfg(&cli);
        match cli.cmd.as_str() {
            "serve" => {
                let scfg = build_server_config(&cli, sampler_cfg, spec_mode)?;
                return server::run_server(server::ServeEngine::Qwen35(Box::new(q35)), scfg);
            }
            "logits" => {
                if prompt_tokens.is_empty() {
                    return Err("Empty prompt for logits subcommand".into());
                }
                q35.reset_cache()?;
                let mut stats = RunStats::default();
                let max_b = if cli.max_batch > 0 { cli.max_batch } else { 16 };
                let mut idx = 0usize;
                while idx < prompt_tokens.len() {
                    let end = (idx + max_b).min(prompt_tokens.len());
                    q35.forward_tokens(&prompt_tokens[idx..end], &mut stats)?;
                    idx = end;
                }
                let logits: Vec<f32> = q35.logits_row_mut().to_vec();
                print_top_logits(&logits, &q35.tokenizer, 10);
                return Ok(());
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = q35.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = q35.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                println!("{}", q35.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            q35.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = q35.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = q35.generate(&toks_in, cli.max_tokens, &mut sampler, |_, _| {})?;
                        let dec = q35.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                if let Some(ref mf) = cli.multi_turn_file {
                    let turns = load_prompt_lines(mf)?;
                    let mut history: Vec<u32> = Vec::new();
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    for (t_idx, msg) in turns.iter().enumerate() {
                        let mut reset_kv = t_idx == 0 || q35.kv_pos + 64 >= q35.max_seq;
                        let formatted = if reset_kv {
                            q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                        } else {
                            q35.tokenizer.format_chat_followup_ex(msg, cli.think)
                        };
                        let mut toks_in = q35.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                        if !reset_kv {
                            if let Some(&last_h) = history.last() {
                                if !q35.tokenizer.is_stop(last_h) && q35.kv_pos < history.len() {
                                    history.pop();
                                    toks_in.insert(0, last_h);
                                } else if q35.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                    history.pop();
                                }
                            }
                        }
                        if !reset_kv && q35.kv_pos + toks_in.len() + 16 >= q35.max_seq {
                            reset_kv = true;
                            let fresh = q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                            toks_in = q35.tokenizer.encode(&fresh, if !cli.no_bos { None } else { Some(false) });
                        }
                        let avail_gen = q35.max_seq.saturating_sub((if reset_kv { 0 } else { q35.kv_pos }) + toks_in.len() + 2);
                        let max_gen = cli.max_tokens.min(avail_gen.max(1));
                        let (toks_out, stats) = q35.generate_incremental(&toks_in, &mut history, reset_kv, max_gen, &mut sampler, |_, _| {})?;
                        let dec = q35.tokenizer.decode(&toks_out);
                        eprintln!(
                            "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms | dec={:.2} T/s",
                            t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), q35.kv_pos, q35.max_seq,
                            stats.ttft_ms, stats.decode_tps(),
                        );
                        println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, dec, t_idx + 1);
                    }
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut sum_tps = 0.0f64;
                let mut best_tps = 0.0f64;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = q35.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!("[bench run {}/{}] TTFT: {:.0} ms | decode: {:.2} T/s", r + 1, runs, stats.ttft_ms, tps);
                    if r == runs - 1 { sample_out = q35.tokenizer.decode(&toks); }
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut think_opt = cli.think;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm Qwen3.5/3.8 Interactive Chat (live streaming) ===");
                eprintln!("Commands: /think (toggle reasoning) | /stats | /clear | /exit\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if msg == "/think" {
                        let cur = think_opt.unwrap_or(true);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    if msg == "/clear" || msg == "/reset" {
                        q35.reset_cache()?;
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared.\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats { st.print_summary(true); } else { eprintln!("[chat] No turns run yet."); }
                        continue;
                    }
                    let mut reset_kv = !has_turn || q35.kv_pos + 64 >= q35.max_seq;
                    let txt = if reset_kv {
                        q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), think_opt)
                    } else {
                        q35.tokenizer.format_chat_followup_ex(msg, think_opt)
                    };
                    let mut toks = q35.tokenizer.encode(&txt, if reset_kv { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !q35.tokenizer.is_stop(last_h) && q35.kv_pos < history.len() {
                                history.pop();
                                toks.insert(0, last_h);
                            } else if q35.tokenizer.is_stop(last_h) && toks.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && q35.kv_pos + toks.len() + 16 >= q35.max_seq {
                        reset_kv = true;
                        let fresh = q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), think_opt);
                        toks = q35.tokenizer.encode(&fresh, None);
                    }
                    let avail_gen = q35.max_seq.saturating_sub((if reset_kv { 0 } else { q35.kv_pos }) + toks.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = q35.generate_incremental(&toks, &mut history, reset_kv, max_gen, &mut sampler, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    has_turn = true;
                    eprintln!("[{:.2} T/s | {} tok | TTFT {:.0} ms | ctx {}/{}]\n", stats.decode_tps(), gen_toks.len(), stats.ttft_ms, q35.kv_pos, q35.max_seq);
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Detect Qwen4 (`qwen4exp`) architecture early and dispatch to dedicated Qwen4Model engine!
    if peek_arch == "qwen4exp" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { (cli.spec_k + 2).max(8) },
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
            kv_type_k: cli.kv_type_k,
            kv_type_v: cli.kv_type_v,
        };
        let mut q4 = qwen4::Qwen4Model::load(
            &cli.model,
            cli.ple_path.as_deref(),
            if matches!(spec_mode, SpecMode::DFlash2 { .. }) { cli.draft_model.as_deref() } else { None },
            mmproj_path.as_deref(),
            cli.image_max_tokens,
            matches!(spec_mode, SpecMode::Mtp { .. }),
            Arc::clone(&cuda),
            Arc::clone(&kernels),
            &t_opts,
        )?;
        let prompt_with_imgs = if cli.images.is_empty() {
            cli.prompt.clone()
        } else {
            let mut s = String::new();
            for _ in &cli.images {
                s.push_str(vision::IMAGE_SENTINEL);
            }
            s.push_str(&cli.prompt);
            s
        };
        let formatted = if cli.chat || !cli.images.is_empty() {
            q4.tokenizer.format_chat_ex(&prompt_with_imgs, None, cli.think)
        } else {
            prompt_with_imgs
        };
        let mm_prompt = if !cli.images.is_empty() {
            let max_ctx = q4.max_seq;
            let vis = q4
                .vision
                .as_mut()
                .ok_or_else(|| "Images passed via --image, but no mmproj GGUF was found/loaded".to_string())?;
            vision::build_multimodal_prompt(&formatted, &cli.images, &q4.tokenizer, vis, max_ctx)?
        } else {
            vision::MultimodalPrompt::text_only(q4.tokenizer.encode(&formatted, None))
        };
        let sampler_cfg = build_sampler_cfg(&cli);
        match cli.cmd.as_str() {
            "serve" => {
                let scfg = build_server_config(&cli, sampler_cfg, spec_mode)?;
                return server::run_server(server::ServeEngine::Qwen4(Box::new(q4)), scfg);
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = q4.generate_mm(&mm_prompt, cli.max_tokens, &mut sampler, spec_mode, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = q4.generate_mm(&mm_prompt, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                println!("{}", q4.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            q4.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = q4.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = q4.generate(&toks_in, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                        let dec = q4.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                if let Some(ref mf) = cli.multi_turn_file {
                    let turns = load_prompt_lines(mf)?;
                    let mut history: Vec<u32> = Vec::new();
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    for (t_idx, msg) in turns.iter().enumerate() {
                        let mut reset_kv = t_idx == 0;
                        let mut formatted = if reset_kv {
                            q4.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                        } else {
                            q4.tokenizer.format_chat_followup_ex(msg, cli.think)
                        };
                        let mut toks_in = q4.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                        if !reset_kv {
                            if let Some(&last_h) = history.last() {
                                if !q4.tokenizer.is_stop(last_h) && q4.kv_pos < history.len() {
                                    history.pop();
                                    toks_in.insert(0, last_h);
                                } else if q4.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                    history.pop();
                                }
                            }
                        }
                        if !reset_kv && q4.kv_pos + toks_in.len() + 16 >= q4.max_seq {
                            reset_kv = true;
                            formatted = q4.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                            toks_in = q4.tokenizer.encode(&formatted, if !cli.no_bos { None } else { Some(false) });
                        }
                        let avail_gen = q4.max_seq.saturating_sub((if reset_kv { 0 } else { q4.kv_pos }) + toks_in.len() + 2);
                        let max_gen = cli.max_tokens.min(avail_gen.max(1));
                        if reset_kv {
                            q4.reset_cache()?;
                        }
                        let (toks_out, _reused, stats) =
                            q4.generate_incremental(&toks_in, max_gen, &mut sampler, spec_mode, |_, _, _| true, |_, _| true)?;
                        let dec = q4.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), q4.kv_pos, q4.max_seq,
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, dec, t_idx + 1);
                    }
                    let n = turns.len() as f64;
                    eprintln!(
                        "Multi-Turn Summary ({} turns): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        turns.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut best_tps = 0.0f64;
                let mut sum_tps = 0.0f64;
                let mut last_stats = None;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = q4.generate_mm(&mm_prompt, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, stats.prompt_tps(), tps, stats.first5_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 {
                        sample_out = q4.tokenizer.decode(&toks);
                    }
                    last_stats = Some(stats);
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                if let Some(st) = last_stats {
                    st.print_summary(true);
                    eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                }
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut think_opt = cli.think;
                let mut pending_imgs: Vec<String> = cli.images.clone();
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== lumiserve-llm Qwen4 Interactive Chat (live streaming) ===");
                eprintln!("Commands: /image <path> (attach image) | /think (toggle reasoning) | /stats | /clear | /exit\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if let Some(img_path) = msg.strip_prefix("/image ").map(str::trim) {
                        if !img_path.is_empty() {
                            let cleaned = img_path.trim_matches('"');
                            pending_imgs.push(cleaned.to_string());
                            eprintln!("[chat] Attached image ({} queued): {cleaned}", pending_imgs.len());
                        }
                        continue;
                    }
                    if msg == "/think" {
                        let cur = think_opt.unwrap_or(true);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    if msg == "/clear" || msg == "/reset" {
                        q4.reset_cache()?;
                        pending_imgs.clear();
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    let turn_imgs = std::mem::take(&mut pending_imgs);
                    let mut turn_msg = String::new();
                    for _ in &turn_imgs {
                        turn_msg.push_str(vision::IMAGE_SENTINEL);
                    }
                    turn_msg.push_str(msg);
                    let txt = q4.tokenizer.format_chat_ex(&turn_msg, None, think_opt);
                    let turn_mm = if !turn_imgs.is_empty() {
                        let max_ctx = q4.max_seq;
                        let Some(ref mut vis) = q4.vision else {
                            eprintln!("[chat] Error: no mmproj loaded for vision!");
                            continue;
                        };
                        match vision::build_multimodal_prompt(&txt, &turn_imgs, &q4.tokenizer, vis, max_ctx) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("[chat] Image error: {e}");
                                continue;
                            }
                        }
                    } else {
                        vision::MultimodalPrompt::text_only(q4.tokenizer.encode(&txt, None))
                    };
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = q4.generate_mm(&turn_mm, cli.max_tokens, &mut sampler, spec_mode, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    if stats.spec_steps > 0 {
                        let acc_pct = 100.0 * stats.spec_accepted as f64 / stats.spec_drafted.max(1) as f64;
                        let tps_step = (stats.spec_steps + stats.spec_accepted) as f64 / stats.spec_steps as f64;
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | Spec {:.0}% ({:.2} tok/step) | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms, acc_pct, tps_step,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    } else {
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    }
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    if peek_arch == "nemochonk" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: (cli.spec_k + 2).max(if cli.cmd == "serve" { 512 } else { 256 }),
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
            kv_type_k: cli.kv_type_k,
            kv_type_v: cli.kv_type_v,
        };
        let mut nc = nemochonk::NemoChonkModel::load(
            &cli.model,
            mmproj_path.as_deref(),
            if matches!(spec_mode, SpecMode::Mtp { .. } | SpecMode::NgramThenMtp { .. }) { mtp_path.as_deref() } else { None },
            cli.image_max_tokens,
            matches!(spec_mode, SpecMode::Mtp { .. } | SpecMode::NgramThenMtp { .. }),
            Arc::clone(&cuda),
            Arc::clone(&kernels),
            &t_opts,
        )?;
        let prompt_with_imgs = if cli.images.is_empty() {
            cli.prompt.clone()
        } else {
            let mut s = String::new();
            for _ in &cli.images {
                s.push_str(vision::IMAGE_SENTINEL);
            }
            s.push_str(&cli.prompt);
            s
        };
        let formatted = if cli.chat || !cli.images.is_empty() {
            nc.tokenizer.format_chat_ex(&prompt_with_imgs, None, cli.think)
        } else {
            prompt_with_imgs
        };
        let mm_prompt = if !cli.images.is_empty() {
            let max_ctx = nc.max_seq;
            let vis = nc
                .vision
                .as_mut()
                .ok_or_else(|| "Images passed via --image, but no Pixtral mmproj GGUF was found/loaded for NemoChonk".to_string())?;
            vision::build_multimodal_prompt(&formatted, &cli.images, &nc.tokenizer, vis, max_ctx)?
        } else {
            vision::MultimodalPrompt::text_only(nc.tokenizer.encode(&formatted, None))
        };
        let sampler_cfg = build_sampler_cfg(&cli);
        match cli.cmd.as_str() {
            "serve" => {
                let scfg = build_server_config(&cli, sampler_cfg, spec_mode)?;
                return server::run_server(server::ServeEngine::NemoChonk(Box::new(nc)), scfg);
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = nc.generate_mm(&mm_prompt, cli.max_tokens, &mut sampler, spec_mode, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = nc.generate_mm(&mm_prompt, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                println!("{}", nc.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                let runs = cli.runs.max(1);
                let mut best_tps = 0.0f64;
                let mut sum_tps = 0.0f64;
                let mut last_stats = None;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = nc.generate_mm(&mm_prompt, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, stats.prompt_tps(), tps, stats.first5_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 {
                        sample_out = nc.tokenizer.decode(&toks);
                    }
                    last_stats = Some(stats);
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                if let Some(st) = last_stats {
                    st.print_summary(true);
                    eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                }
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut think_opt = cli.think;
                let mut pending_imgs: Vec<String> = cli.images.clone();
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== lumiserve-llm NemoChonk Interactive Chat (live streaming) ===");
                eprintln!("Commands: /image <path> (attach image) | /think (toggle reasoning) | /stats | /clear | /exit\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if let Some(img_path) = msg.strip_prefix("/image ").map(str::trim) {
                        if !img_path.is_empty() {
                            let cleaned = img_path.trim_matches('"');
                            pending_imgs.push(cleaned.to_string());
                            eprintln!("[chat] Attached image ({} queued): {cleaned}", pending_imgs.len());
                        }
                        continue;
                    }
                    if msg == "/think" {
                        let cur = think_opt.unwrap_or(false);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Reasoning effort: {}", if !cur { "HIGH" } else { "LOW" });
                        continue;
                    }
                    if msg == "/clear" || msg == "/reset" {
                        nc.reset_cache()?;
                        pending_imgs.clear();
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    let turn_imgs = std::mem::take(&mut pending_imgs);
                    let mut turn_msg = String::new();
                    for _ in &turn_imgs {
                        turn_msg.push_str(vision::IMAGE_SENTINEL);
                    }
                    turn_msg.push_str(msg);
                    let txt = nc.tokenizer.format_chat_ex(&turn_msg, None, think_opt);
                    let turn_mm = if !turn_imgs.is_empty() {
                        let max_ctx = nc.max_seq;
                        let Some(ref mut vis) = nc.vision else {
                            eprintln!("[chat] Error: no Pixtral mmproj loaded for NemoChonk!");
                            continue;
                        };
                        match vision::build_multimodal_prompt(&txt, &turn_imgs, &nc.tokenizer, vis, max_ctx) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("[chat] Image error: {e}");
                                continue;
                            }
                        }
                    } else {
                        vision::MultimodalPrompt::text_only(nc.tokenizer.encode(&txt, None))
                    };
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = nc.generate_mm(&turn_mm, cli.max_tokens, &mut sampler, spec_mode, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    if stats.spec_steps > 0 {
                        let acc_pct = 100.0 * stats.spec_accepted as f64 / stats.spec_drafted.max(1) as f64;
                        let tps_step = (stats.spec_steps + stats.spec_accepted) as f64 / stats.spec_steps as f64;
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | Spec {:.0}% ({:.2} tok/step) | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms, acc_pct, tps_step,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    } else {
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    }
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Load draft model FIRST if requested so target's VRAM expert cache cleanly budgets remaining VRAM!
    let mut draft_model = if let Some(ref dp) = cli.draft_model {
        let d_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: 0,
            ram_cache_mb: 512,
            cpu_threads: cli.threads,
            max_batch: 16,
            decode_batch: 1,
            force_cpu_only: false,
            preload: false,
            kv_type_k: cli.kv_type_k,
            kv_type_v: cli.kv_type_v,
        };
        eprintln!("[spec] Loading draft model: {dp}");
        Some(LlmModel::load(dp, Arc::clone(&cuda), Arc::clone(&kernels), &d_opts)?)
    } else {
        None
    };

    let t_opts = LoadOptions {
        max_ctx: cli.ctx,
        vram_budget_mb: cli.vram_mb,
        ram_cache_mb: cli.ram_mb,
        cpu_threads: cli.threads,
        max_batch: if cli.max_batch > 0 { cli.max_batch } else { (cli.spec_k + 2).max(16) },
        decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
        force_cpu_only: cli.cpu_only,
        preload: cli.preload,
        kv_type_k: cli.kv_type_k,
        kv_type_v: cli.kv_type_v,
    };
    let mut model = LlmModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;

    let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
        parse_tokens_csv(csv)?
    } else {
        let formatted = if cli.chat {
            model.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
        } else {
            cli.prompt.clone()
        };
        model.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
    };

    let sampler_cfg = build_sampler_cfg(&cli);

    match cli.cmd.as_str() {
        "serve" => {
            let scfg = build_server_config(&cli, sampler_cfg, spec_mode)?;
            server::run_server(
                server::ServeEngine::Generic {
                    model: Box::new(model),
                    draft: draft_model.map(Box::new),
                    committed_tokens: Vec::new(),
                },
                scfg,
            )
        }
        "chat" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let mut history: Vec<u32> = Vec::new();
            let mut has_turn = false;
            let mut last_stats: Option<RunStats> = None;
            let mut think_opt = cli.think;
            let stdin = io::stdin();

            eprintln!("\n=== lumiserve-llm Interactive Chat (live token streaming) ===");
            eprintln!("Commands: /clear (reset) | /think (toggle thinking) | /stats (full breakdown) | /exit (quit)\n");

            loop {
                print!("You> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                let n = stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))?;
                if n == 0 {
                    break;
                }
                let user_msg = line.trim();
                if user_msg.is_empty() {
                    continue;
                }
                match user_msg {
                    "/exit" | "/quit" | "exit" | "quit" => break,
                    "/clear" | "/reset" => {
                        model.reset_cache()?;
                        if let Some(d) = draft_model.as_mut() {
                            d.reset_cache()?;
                        }
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    "/think" => {
                        let default_on = model.tokenizer.has_think_template
                            || matches!(model.tokenizer.arch.as_str(), "lfm2moe" | "lfm2");
                        let cur = think_opt.unwrap_or(default_on);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking mode: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    "/stats" => {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    _ => {}
                }

                // Auto-reset KV cache if nearing context limit (preserving hot VRAM/RAM experts!)
                let mut reset_kv = !has_turn;
                if has_turn && model.kv.pos + 64 >= model.kv.max_seq {
                    eprintln!("[chat] Context limit reached ({} tok) — resetting conversation KV (experts stay warm!).", model.kv.max_seq);
                    reset_kv = true;
                }

                let turn_text = if reset_kv {
                    model.tokenizer.format_chat_ex(user_msg, cli.system.as_deref(), think_opt)
                } else {
                    model.tokenizer.format_chat_followup_ex(user_msg, think_opt)
                };
                let mut turn_tokens = model.tokenizer.encode(&turn_text, if reset_kv { None } else { Some(false) });
                // If previous turn hit max_tokens without emitting stop, feed its final un-cached token first
                // (popping it from `history` so `generate_incremental` does not duplicate it!).
                if !reset_kv {
                    if let Some(&last_h) = history.last() {
                        if !model.tokenizer.is_stop(last_h) && model.kv.pos < history.len() {
                            history.pop();
                            turn_tokens.insert(0, last_h);
                        } else if model.tokenizer.is_stop(last_h) && turn_tokens.first() == Some(&last_h) {
                            history.pop();
                        }
                    }
                }
                if !reset_kv && model.kv.pos + turn_tokens.len() + 16 >= model.kv.max_seq {
                    reset_kv = true;
                    let fresh_text = model.tokenizer.format_chat_ex(user_msg, cli.system.as_deref(), think_opt);
                    turn_tokens = model.tokenizer.encode(&fresh_text, None);
                }

                let avail_gen = model.kv.max_seq.saturating_sub((if reset_kv { 0 } else { model.kv.pos }) + turn_tokens.len() + 2);
                let max_gen = cli.max_tokens.min(avail_gen.max(1));

                print!("\nAI> ");
                let _ = io::stdout().flush();
                let mut printer = StreamPrinter::new();
                let (gen_toks, stats) = generate_incremental(
                    &mut model,
                    draft_model.as_mut(),
                    &turn_tokens,
                    &mut history,
                    reset_kv,
                    max_gen,
                    &mut sampler,
                    spec_mode,
                    |tok, tkr| printer.push_token(tok, tkr),
                )?;
                printer.finish();
                has_turn = true;

                let tot_exp = stats.tier0_vram_hits + stats.tier1_ram_hits + stats.tier2_nvme_misses;
                if tot_exp > 0 {
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% | ctx {}/{}]\n",
                        stats.decode_tps(),
                        gen_toks.len(),
                        stats.ttft_ms,
                        stats.vram_hit_rate(),
                        100.0 * stats.tier1_ram_hits as f64 / tot_exp as f64,
                        100.0 * stats.tier2_nvme_misses as f64 / tot_exp as f64,
                        model.kv.pos,
                        model.kv.max_seq,
                    );
                } else {
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | ctx {}/{}]\n",
                        stats.decode_tps(),
                        gen_toks.len(),
                        stats.ttft_ms,
                        model.kv.pos,
                        model.kv.max_seq,
                    );
                }
                last_stats = Some(stats);
            }
            Ok(())
        }
        "run" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let mut printer = StreamPrinter::new();
            let (_gen_toks, stats) = generate(
                &mut model,
                draft_model.as_mut(),
                &prompt_tokens,
                cli.max_tokens,
                &mut sampler,
                spec_mode,
                |tok, tkr| printer.push_token(tok, tkr),
            )?;
            printer.finish();
            stats.print_summary(false);
            Ok(())
        }
        "profile" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let (gen_toks, stats) = generate(
                &mut model,
                draft_model.as_mut(),
                &prompt_tokens,
                cli.max_tokens,
                &mut sampler,
                spec_mode,
                |_, _| {},
            )?;
            println!("{}", model.tokenizer.decode(&gen_toks));
            stats.print_summary(true);
            Ok(())
        }
        "bench" => {
            if let Some(ref pf) = cli.prompts_file {
                let prompts = load_prompt_lines(pf)?;
                let mut sum_tps = 0.0f64;
                let mut sum_steady = 0.0f64;
                let mut sum_ttft = 0.0f64;
                let mut peak_vram = 0usize;
                let mut peak_ram = 0usize;
                for (idx, p) in prompts.iter().enumerate() {
                    let formatted = if cli.chat {
                        model.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                    } else {
                        p.clone()
                    };
                    let toks_in = model.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks_out, stats) = generate(
                        &mut model,
                        draft_model.as_mut(),
                        &toks_in,
                        cli.max_tokens,
                        &mut sampler,
                        spec_mode,
                        |_, _| {},
                    )?;
                    let dec = model.tokenizer.decode(&toks_out);
                    sum_tps += stats.decode_tps();
                    sum_steady += stats.steady_tps();
                    sum_ttft += stats.ttft_ms;
                    peak_vram = peak_vram.max(stats.peak_vram_bytes);
                    peak_ram = peak_ram.max(stats.peak_ram_bytes);
                    eprintln!(
                        "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                        idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                        stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                    );
                    println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                }
                let n = prompts.len() as f64;
                eprintln!(
                    "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                    prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                    peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                );
                return Ok(());
            }
            if let Some(ref mf) = cli.multi_turn_file {
                let turns = load_prompt_lines(mf)?;
                let mut history: Vec<u32> = Vec::new();
                let mut sum_tps = 0.0f64;
                let mut sum_steady = 0.0f64;
                let mut sum_ttft = 0.0f64;
                let mut peak_vram = 0usize;
                let mut peak_ram = 0usize;
                let mut sampler = Sampler::new(sampler_cfg.clone());
                for (t_idx, msg) in turns.iter().enumerate() {
                    let mut reset_kv = t_idx == 0;
                    let mut formatted = if reset_kv {
                        model.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                    } else {
                        model.tokenizer.format_chat_followup_ex(msg, cli.think)
                    };
                    let mut toks_in = model.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !model.tokenizer.is_stop(last_h) && model.kv.pos < history.len() {
                                history.pop();
                                toks_in.insert(0, last_h);
                            } else if model.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && model.kv.pos + toks_in.len() + 16 >= model.kv.max_seq {
                        reset_kv = true;
                        formatted = model.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                        toks_in = model.tokenizer.encode(&formatted, if !cli.no_bos { None } else { Some(false) });
                    }
                    let avail_gen = model.kv.max_seq.saturating_sub((if reset_kv { 0 } else { model.kv.pos }) + toks_in.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    let (toks_out, stats) = generate_incremental(
                        &mut model,
                        draft_model.as_mut(),
                        &toks_in,
                        &mut history,
                        reset_kv,
                        max_gen,
                        &mut sampler,
                        spec_mode,
                        |_, _| {},
                    )?;
                    let dec = model.tokenizer.decode(&toks_out);
                    sum_tps += stats.decode_tps();
                    sum_steady += stats.steady_tps();
                    sum_ttft += stats.ttft_ms;
                    peak_vram = peak_vram.max(stats.peak_vram_bytes);
                    peak_ram = peak_ram.max(stats.peak_ram_bytes);
                    eprintln!(
                        "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                        t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), model.kv.pos, model.kv.max_seq,
                        stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                    );
                    println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, dec, t_idx + 1);
                }
                let n = turns.len() as f64;
                eprintln!(
                    "Multi-Turn Summary ({} turns): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                    turns.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                    peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                );
                return Ok(());
            }
            let runs = cli.runs.max(1);
            let mut best_tps = 0.0f64;
            let mut sum_tps = 0.0f64;
            let mut last_stats = None;
            let mut sample_out = String::new();
            for r in 0..runs {
                let mut sampler = Sampler::new(sampler_cfg.clone());
                let (gen_toks, stats) = generate(
                    &mut model,
                    draft_model.as_mut(),
                    &prompt_tokens,
                    cli.max_tokens,
                    &mut sampler,
                    spec_mode,
                    |_, _| {},
                )?;
                let tps = stats.decode_tps();
                if tps > best_tps {
                    best_tps = tps;
                }
                sum_tps += tps;
                eprintln!(
                    "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                    r + 1,
                    runs,
                    stats.ttft_ms,
                    stats.prompt_tps(),
                    tps,
                    stats.first5_tps(),
                    stats.steady_tps(),
                    stats.vram_hit_rate(),
                    stats.ram_hit_rate(),
                    stats.nvme_miss_rate(),
                );
                if r == runs - 1 {
                    sample_out = model.tokenizer.decode(&gen_toks);
                }
                last_stats = Some(stats);
            }
            println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
            if let Some(st) = last_stats {
                st.print_summary(true);
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
            }
            Ok(())
        }
        other => Err(format!("Unknown subcommand: {other}")),
    }
}

fn main() {
    if let Err(e) = run_main() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
