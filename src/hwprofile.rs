//! Device-aware memory planning.
//!
//! The engine was originally tuned around a 4 GB card on a bare desktop. The
//! deployment target here is an RTX 5060 (8 GB GDDR7, sm_120) in a Windows 11
//! desktop with 16 GB of DDR5, where the compositor and whatever the browser has
//! resident take VRAM *after* the expert cache is sized. The old fixed 180/220 MiB
//! guards assume a quiet machine, so the cache could be sized to the brim and then
//! lose slots to WDDM step-down at runtime.
//!
//! Everything here is derived from what the driver reports and is overridable from
//! the CLI (`--vram-mb`, `--ram-mb`, `--kv-quant`), so a bare machine can still run
//! the old aggressive plan.

use crate::cuda::CudaContext;
use crate::profiler::get_system_ram_bytes;
use crate::quant::KvQuant;

const MB: usize = 1024 * 1024;

/// Cards at or below this much VRAM default to a quantized KV cache: q8_0 is
/// near-lossless and roughly halves KV footprint, which on 8 GB buys real context.
const SMALL_VRAM_MB: usize = 10 * 1024;

pub struct HwProfile {
    pub device: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub l2_mb: usize,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub ram_total_mb: usize,
    pub ram_avail_mb: usize,
}

impl HwProfile {
    pub fn detect(cuda: &CudaContext) -> Self {
        let (ram_avail, ram_total) = get_system_ram_bytes();
        let free_vram = cuda.mem_info().map(|(free, _)| free).unwrap_or(cuda.total_vram);
        Self {
            device: cuda.device_name.clone(),
            cc_major: cuda.cc_major,
            cc_minor: cuda.cc_minor,
            sm_count: cuda.sm_count,
            l2_mb: cuda.l2_bytes / MB,
            vram_total_mb: cuda.total_vram / MB,
            vram_free_mb: free_vram / MB,
            ram_total_mb: (ram_total as usize) / MB,
            ram_avail_mb: (ram_avail as usize) / MB,
        }
    }

    pub fn arch_name(&self) -> String {
        format!("sm_{}{}", self.cc_major, self.cc_minor)
    }

    pub fn is_blackwell(&self) -> bool {
        self.cc_major >= 12
    }

    /// VRAM deliberately kept out of the expert caches.
    ///
    /// On Windows the DWM compositor and any open app grow their allocations while
    /// the model is resident, so the reserve scales with the card instead of sitting
    /// at a flat 180 MiB. A `--vram-mb` override bypasses this entirely.
    pub fn vram_headroom_mb(&self) -> usize {
        let pct = self.vram_total_mb / 25; // 4 %
        if cfg!(windows) {
            (320 + pct).clamp(320, 896)
        } else {
            (160 + pct / 2).clamp(160, 512)
        }
    }

    pub fn vram_budget_mb(&self) -> usize {
        self.vram_free_mb.saturating_sub(self.vram_headroom_mb())
    }

    /// System RAM kept for the OS and desktop.
    pub fn ram_reserve_mb(&self) -> usize {
        let pct = self.ram_total_mb * 24 / 100;
        if cfg!(windows) {
            pct.max(3072).min(self.ram_total_mb * 45 / 100)
        } else {
            pct.max(1536).min(self.ram_total_mb * 40 / 100)
        }
    }

    pub fn ram_cache_mb(&self) -> usize {
        self.ram_avail_mb.saturating_sub(self.ram_reserve_mb())
    }

    /// KV cache quantization used when the user did not pick one.
    pub fn default_kv_quant(&self) -> KvQuant {
        if self.vram_total_mb <= SMALL_VRAM_MB {
            KvQuant::Q8_0
        } else {
            KvQuant::F16
        }
    }

    pub fn describe(&self) -> String {
        format!(
            "{} | {} | {} SM | L2 {} MB | VRAM {} MB free of {} MB | RAM {} MB avail of {} MB",
            self.device,
            self.arch_name(),
            self.sm_count,
            self.l2_mb,
            self.vram_free_mb,
            self.vram_total_mb,
            self.ram_avail_mb,
            self.ram_total_mb
        )
    }
}
