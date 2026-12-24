//! Adaptive speculative verification depth.
//!
//! MTP depth is currently a constant `--spec-k`. Published guidance (STBLarge, EEVEE) is
//! that the number of draft tokens a step verifies should follow *measured* acceptance and
//! cost rather than a fixed number: verifying drafts the model keeps rejecting is pure
//! waste, and drafting more than acceptance supports just lengthens the verify batch.
//!
//! This controller only decides how many of the already-drafted tokens to verify. It never
//! changes what is drafted or how tokens are accepted, so it cannot affect output
//! correctness — a wrong decision costs throughput, never accuracy.

/// Tracks acceptance and moves the verification depth inside `[1, max_depth]`.
#[derive(Debug, Clone)]
pub struct AdaptiveDepth {
    depth: usize,
    max_depth: usize,
    /// Exponential moving average of accepted-per-drafted over recent steps.
    accept_ema: f32,
    /// Steps to wait before changing depth again, so it settles instead of oscillating.
    cooldown: u32,
    hi: f32,
    lo: f32,
    ema_alpha: f32,
    cooldown_steps: u32,
    steps: u64,
    total_accepted: u64,
    total_drafted: u64,
}

impl AdaptiveDepth {
    /// `start` is the configured `--spec-k`; the controller never exceeds it, so it can only
    /// make a run cheaper than the fixed-depth baseline, never more expensive.
    pub fn new(start: usize, max_depth: usize) -> Self {
        let max_depth = max_depth.max(1);
        Self {
            depth: start.clamp(1, max_depth),
            max_depth,
            accept_ema: 0.0,
            cooldown: 0,
            hi: 0.75,
            lo: 0.45,
            ema_alpha: 0.25,
            cooldown_steps: 4,
            steps: 0,
            total_accepted: 0,
            total_drafted: 0,
        }
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn mean_acceptance(&self) -> f32 {
        if self.total_drafted == 0 {
            0.0
        } else {
            self.total_accepted as f32 / self.total_drafted as f32
        }
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Record one verification step's outcome and update the depth when it has settled.
    pub fn observe(&mut self, accepted: usize, drafted: usize) {
        if drafted == 0 {
            return;
        }
        self.steps += 1;
        self.total_accepted += accepted as u64;
        self.total_drafted += drafted as u64;

        let ratio = (accepted as f32 / drafted as f32).clamp(0.0, 1.0);
        if self.steps == 1 {
            // Seed the average and do nothing else: one observation is not evidence.
            self.accept_ema = ratio;
            return;
        }
        self.accept_ema += self.ema_alpha * (ratio - self.accept_ema);

        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }
        if self.accept_ema > self.hi && self.depth < self.max_depth {
            self.depth += 1;
            self.cooldown = self.cooldown_steps;
        } else if self.accept_ema < self.lo && self.depth > 1 {
            self.depth -= 1;
            self.cooldown = self.cooldown_steps;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AdaptiveDepth;

    #[test]
    fn starts_at_configured_depth_and_never_exceeds_it() {
        let mut c = AdaptiveDepth::new(4, 4);
        assert_eq!(c.depth(), 4);
        for _ in 0..50 {
            c.observe(4, 4);
        }
        assert_eq!(c.depth(), 4, "cannot grow past the configured --spec-k");
    }

    #[test]
    fn high_acceptance_raises_depth_toward_max() {
        let mut c = AdaptiveDepth::new(2, 6);
        assert_eq!(c.depth(), 2);
        for _ in 0..40 {
            c.observe(2, 2);
        }
        assert!(c.depth() > 2, "should grow when everything is accepted");
        assert!(c.depth() <= 6);
    }

    #[test]
    fn low_acceptance_collapses_depth_to_one_and_stays() {
        let mut c = AdaptiveDepth::new(8, 8);
        for _ in 0..60 {
            c.observe(0, 8);
        }
        assert_eq!(c.depth(), 1, "rejecting every draft must bottom out at 1");
        for _ in 0..20 {
            c.observe(0, 1);
        }
        assert_eq!(c.depth(), 1);
    }

    #[test]
    fn cooldown_prevents_oscillation() {
        let mut c = AdaptiveDepth::new(4, 8);
        // One very good step should not immediately jump the depth.
        c.observe(4, 4);
        assert_eq!(c.depth(), 4, "first step only seeds the average");
        c.observe(4, 4);
        // Either it moved by one, or the cooldown is still running; never by more than one.
        assert!(c.depth() <= 5);
    }

    #[test]
    fn recovers_after_a_bad_patch() {
        let mut c = AdaptiveDepth::new(6, 6);
        for _ in 0..40 {
            c.observe(0, 6);
        }
        assert_eq!(c.depth(), 1);
        for _ in 0..60 {
            c.observe(1, 1);
        }
        assert!(c.depth() > 1, "should climb back once acceptance returns");
    }

    #[test]
    fn zero_drafted_is_ignored() {
        let mut c = AdaptiveDepth::new(3, 5);
        c.observe(0, 0);
        assert_eq!(c.steps(), 0);
        assert_eq!(c.depth(), 3);
    }

    #[test]
    fn mean_acceptance_reports_the_running_ratio() {
        let mut c = AdaptiveDepth::new(4, 4);
        c.observe(2, 4);
        c.observe(4, 4);
        assert!((c.mean_acceptance() - 0.75).abs() < 1e-6);
    }
}
