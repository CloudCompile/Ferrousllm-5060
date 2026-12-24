//! Experimental technique switches.
//!
//! Every technique in `docs/qwen4-specialization.md` is parsed here so it can be
//! requested, validated and logged from the command line. Items that are not built
//! yet report themselves as stubs and change nothing — the point is that each one
//! becomes a small, independently measurable change rather than a fork, and a
//! benchmark run can record exactly which experiment it was running.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Set by `--enable adaptive-spec`; read by the speculative controller in `spec`.
pub static ADAPTIVE_SPEC: AtomicBool = AtomicBool::new(false);
/// Set by `--enable preroute:N`; read by the shadow-router prefetch in `qwen4`.
/// `UNSET` means the flag was not given, so the built-in decode/verify defaults apply;
/// any other value — including 0, which disables prefetch — is taken literally.
pub const PRE_ROUTE_UNSET: usize = usize::MAX;
pub static PREROUTE_LOOKAHEAD: AtomicUsize = AtomicUsize::new(PRE_ROUTE_UNSET);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Technique {
    /// Page-bounded sparse KV (Quest): skip KV pages whose score bound cannot win.
    QuestKv,
    /// KIVI-style 2-bit KV cache (per-channel K, per-token V).
    Kv2,
    /// Attention-sink eviction with a bounded KV budget.
    Evict,
    /// Predict the next layer's experts and prefetch them while this layer computes.
    Preroute,
    /// Global priority order over expert reads, filling SSD idle time.
    IoPriority,
    /// Adaptive speculative verification depth driven by measured acceptance.
    AdaptiveSpec,
    /// Multi-stage `cp.async` pipelining in the prefill and attention kernels.
    CpAsync,
    /// Nested-precision experts: low-precision base resident, refinement from SSD.
    Nested,
}

impl Technique {
    pub fn name(self) -> &'static str {
        match self {
            Technique::QuestKv => "quest-kv",
            Technique::Kv2 => "kv2",
            Technique::Evict => "evict",
            Technique::Preroute => "preroute",
            Technique::IoPriority => "io-priority",
            Technique::AdaptiveSpec => "adaptive-spec",
            Technique::CpAsync => "cpasync",
            Technique::Nested => "nested",
        }
    }

    /// `None` means the technique is wired up and takes effect.
    pub fn stub_reason(self) -> Option<&'static str> {
        Some(match self {
            Technique::QuestKv => "page min/max metadata + page-skip loop not built yet",
            Technique::Kv2 => "2-bit KV layout and dot kernels not built yet",
            Technique::Evict => "eviction policy not built yet",
            Technique::Preroute => return None,
            Technique::IoPriority => "I/O coordinator not built yet",
            Technique::AdaptiveSpec => return None,
            Technique::CpAsync => "multi-stage cp.async kernels not built yet",
            Technique::Nested => "nested-precision packing not built yet",
        })
    }

}

impl fmt::Display for Technique {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone)]
pub struct Requested {
    pub technique: Technique,
    pub arg: Option<String>,
}

#[derive(Debug, Default, Clone)]
pub struct Techniques {
    pub requested: Vec<Requested>,
    pub quest_epsilon: Option<f32>,
    pub evict_budget: Option<usize>,
    pub preroute_lookahead: Option<usize>,
    pub kv2: bool,
    pub io_priority: bool,
    pub adaptive_spec: bool,
    pub cpasync: bool,
    pub nested: bool,
}

impl Techniques {
    /// Parse `--enable a,b:c,d`. Accepts repeated flags and comma-separated lists.
    pub fn parse(specs: &[String]) -> Result<Self, String> {
        let mut t = Techniques::default();
        for raw in specs {
            for item in raw.split(',') {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                let (name, arg) = match item.split_once(':') {
                    Some((n, a)) => (n.trim(), Some(a.trim().to_string())),
                    None => (item, None),
                };
                let bad = |what: &str| format!("{name}: {what} (got '{item}')");
                match name {
                    "quest-kv" => {
                        let eps = match &arg {
                            Some(a) => a.parse::<f32>().map_err(|_| bad("expected an epsilon"))?,
                            None => 0.0,
                        };
                        if !(0.0..=1.0).contains(&eps) {
                            return Err(bad("epsilon must be within 0.0..=1.0"));
                        }
                        t.quest_epsilon = Some(eps);
                        t.requested.push(Requested { technique: Technique::QuestKv, arg });
                    }
                    "evict" => {
                        let budget = arg
                            .as_ref()
                            .ok_or_else(|| bad("needs a token budget, e.g. evict:8192"))?
                            .parse::<usize>()
                            .map_err(|_| bad("expected a token budget"))?;
                        t.evict_budget = Some(budget);
                        t.requested.push(Requested { technique: Technique::Evict, arg });
                    }
                    "preroute" => {
                        let lookahead = match &arg {
                            Some(a) => a.parse::<usize>().map_err(|_| bad("expected a layer lookahead"))?,
                            None => 1,
                        };
                        t.preroute_lookahead = Some(lookahead);
                        t.requested.push(Requested { technique: Technique::Preroute, arg });
                    }
                    "kv2" | "io-priority" | "adaptive-spec" | "cpasync" | "nested" => {
                        match name {
                            "kv2" => t.kv2 = true,
                            "io-priority" => t.io_priority = true,
                            "adaptive-spec" => t.adaptive_spec = true,
                            "cpasync" => t.cpasync = true,
                            _ => t.nested = true,
                        }
                        let technique = match name {
                            "kv2" => Technique::Kv2,
                            "io-priority" => Technique::IoPriority,
                            "adaptive-spec" => Technique::AdaptiveSpec,
                            "cpasync" => Technique::CpAsync,
                            _ => Technique::Nested,
                        };
                        t.requested.push(Requested { technique, arg });
                    }
                    other => {
                        return Err(format!(
                            "unknown technique '{other}' — see docs/qwen4-specialization.md for the list"
                        ))
                    }
                }
            }
        }
        Ok(t)
    }

    /// Human-readable form of the parsed argument, for the log line.
    fn describe(&self, technique: Technique) -> String {
        match technique {
            Technique::QuestKv => match self.quest_epsilon {
                Some(e) => format!("epsilon={e}"),
                None => String::new(),
            },
            Technique::Evict => match self.evict_budget {
                Some(b) => format!("budget={b}"),
                None => String::new(),
            },
            Technique::Preroute => match self.preroute_lookahead {
                Some(l) => format!("lookahead={l}"),
                None => String::new(),
            },
            _ => String::new(),
        }
    }

    /// Push the parsed switches into the atomics the hot paths read. Call once, before
    /// the first token — the controllers poll them, they are not read per token.
    pub fn apply(&self) {
        ADAPTIVE_SPEC.store(self.adaptive_spec, Ordering::Relaxed);
        PREROUTE_LOOKAHEAD.store(
            self.preroute_lookahead.unwrap_or(PRE_ROUTE_UNSET),
            Ordering::Relaxed,
        );
    }

    /// Log what was asked for and what actually happens today.
    pub fn report(&self) {
        for r in &self.requested {
            let described = self.describe(r.technique);
            let detail = if described.is_empty() {
                r.arg.as_ref().map(|a| format!(" ({a})")).unwrap_or_default()
            } else {
                format!(" ({described})")
            };
            match r.technique.stub_reason() {
                Some(why) => eprintln!(
                    "[tech] {}{detail}: stub, no effect — {why}",
                    r.technique.name()
                ),
                None => eprintln!("[tech] {}{detail}: active", r.technique.name()),
            }
            if r.technique == Technique::Preroute {
                eprintln!(
                    "[tech]   shadow-router prefetch is built in; depth defaults to 2 on decode, 0 on multi-token verify"
                );
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_publishes_only_the_built_techniques() {
        let t = Techniques::parse(&["adaptive-spec,preroute:3".to_string()]).unwrap();
        t.apply();
        assert!(ADAPTIVE_SPEC.load(Ordering::Relaxed));
        assert_eq!(PREROUTE_LOOKAHEAD.load(Ordering::Relaxed), 3);
        assert_eq!(Technique::AdaptiveSpec.stub_reason(), None);
        assert_eq!(Technique::Preroute.stub_reason(), None);

        let off = Techniques::parse(&["kv2".to_string()]).unwrap();
        off.apply();
        assert!(!ADAPTIVE_SPEC.load(Ordering::Relaxed));
        assert_eq!(PREROUTE_LOOKAHEAD.load(Ordering::Relaxed), PRE_ROUTE_UNSET);
        assert!(Technique::Kv2.stub_reason().is_some());
    }

    #[test]
    fn preroute_zero_is_distinct_from_unset() {
        let t = Techniques::parse(&["preroute:0".to_string()]).unwrap();
        t.apply();
        assert_eq!(PREROUTE_LOOKAHEAD.load(Ordering::Relaxed), 0);
        let off = Techniques::parse(&[String::new()]).unwrap();
        off.apply();
        assert_eq!(PREROUTE_LOOKAHEAD.load(Ordering::Relaxed), PRE_ROUTE_UNSET);
    }

    #[test]
    fn preroute_lookahead_defaults_to_one_and_rejects_junk() {
        let t = Techniques::parse(&["preroute".to_string()]).unwrap();
        assert_eq!(t.preroute_lookahead, Some(1));
        assert!(Techniques::parse(&["preroute:x".to_string()]).is_err());
        assert!(Techniques::parse(&["nope".to_string()]).is_err());
    }
}

/// Architectures that are understood but not implemented, so a clear error beats a
/// cryptic one when someone points the binary at a GGUF it cannot run.
pub fn known_unimplemented_arch(arch: &str) -> Option<&'static str> {
    Some(match arch {
        "qwen35moe" => {
            "Qwen3.5-MoE (256 experts, top-8). Shape matches the qwen4exp engine; needs the \
             hybrid engine generalised so hyper-connections and the PLE branch become optional."
        }
        "deepseek4" => {
            "DeepSeek V4.x: CSA2 compressed sparse attention, CED encoder/decoder KV, \
             hierarchical indexer, Engram and NextN heads. A from-scratch port, not a mapping."
        }
        "gemma4" => "Gemma 4 is not implemented; the dense path covers gemma2/gemma3 only.",
        "glm4moe" | "glm4" => "GLM 4.x uses its own attention and rope layout; not implemented.",
        _ => return None,
    })
}
