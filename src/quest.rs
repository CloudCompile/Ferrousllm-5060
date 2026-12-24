//! Quest-style page-bounded sparse KV.
//!
//! For each page of `PAGE_TOKENS` cached keys, keep the per-dimension minimum and maximum.
//! At decode, the best score any key in that page can reach is bounded by
//!
//! ```text
//! bound(q, page) = Σ_d max(q_d · kmin_d, q_d · kmax_d)
//! ```
//!
//! which is exact for the extremal key and never lower than any real score in the page. The
//! online softmax already tracks the running maximum, so a page whose bound cannot beat it
//! can be skipped without loading a single one of its bytes.
//!
//! This module is the arithmetic only. The kernel side (writing metadata next to the existing
//! KV store, and skipping pages inside the attention loop) needs a GPU to validate, but the
//! bound itself is a pure function and is tested here.

#![allow(dead_code)] // kernel wiring lands separately; the arithmetic is tested now.

/// Tokens per page. Small enough that a bound stays tight, large enough that the metadata
/// (2 × head_dim × f16 per page) is negligible.
pub const PAGE_TOKENS: usize = 32;

/// Per-page per-dimension envelope of the cached keys.
#[derive(Debug, Clone, PartialEq)]
pub struct PageMeta {
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub tokens: usize,
}

impl PageMeta {
    pub fn new(head_dim: usize) -> Self {
        Self {
            min: vec![f32::INFINITY; head_dim],
            max: vec![f32::NEG_INFINITY; head_dim],
            tokens: 0,
        }
    }

    /// Fold one cached key into the envelope.
    pub fn push(&mut self, key: &[f32]) {
        debug_assert_eq!(key.len(), self.min.len());
        for (d, &k) in key.iter().enumerate() {
            if k < self.min[d] {
                self.min[d] = k;
            }
            if k > self.max[d] {
                self.max[d] = k;
            }
        }
        self.tokens += 1;
    }

    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    /// Upper bound on `q · k` over every key in the page.
    pub fn upper_bound(&self, q: &[f32]) -> f32 {
        debug_assert_eq!(q.len(), self.min.len());
        let mut acc = 0.0f32;
        for (d, &qd) in q.iter().enumerate() {
            let hi = qd * self.max[d];
            let lo = qd * self.min[d];
            acc += if hi > lo { hi } else { lo };
        }
        acc
    }
}

/// A page's index alongside its bound, for ranking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageScore {
    pub page: usize,
    pub bound: f32,
}

/// Rank pages by bound, descending. `keep` is the sparsity budget; 0 keeps every page.
///
/// The caller compares the returned bounds against the running softmax maximum: anything at
/// or below it contributes nothing that can survive the max, so the page need not be read.
pub fn rank_pages(q: &[f32], metas: &[PageMeta], keep: usize) -> Vec<PageScore> {
    let mut scored: Vec<PageScore> = metas
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.is_empty())
        .map(|(page, m)| PageScore { page, bound: m.upper_bound(q) })
        .collect();
    scored.sort_unstable_by(|a, b| b.bound.total_cmp(&a.bound));
    if keep > 0 && scored.len() > keep {
        scored.truncate(keep);
    }
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / 8_388_608.0) - 1.0
    }

    #[test]
    fn bound_is_never_below_the_true_max_score() {
        let mut seed = 0x5EED_1234_ABCD_0001u64;
        let dim = 16usize;
        for _ in 0..500 {
            let mut meta = PageMeta::new(dim);
            let mut keys: Vec<Vec<f32>> = Vec::new();
            for _ in 0..PAGE_TOKENS {
                let k: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 3.0).collect();
                meta.push(&k);
                keys.push(k);
            }
            let q: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 2.0).collect();
            let bound = meta.upper_bound(&q);
            let exact = keys
                .iter()
                .map(|k| k.iter().zip(&q).map(|(kd, qd)| kd * qd).sum::<f32>())
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                bound >= exact - 1e-3,
                "bound {bound} fell below exact {exact}"
            );
        }
    }

    #[test]
    fn bound_is_exact_when_every_key_is_identical() {
        let dim = 8usize;
        let mut meta = PageMeta::new(dim);
        let key = vec![0.5f32, -1.0, 0.25, 2.0, -0.5, 0.0, 1.5, -2.0];
        for _ in 0..PAGE_TOKENS {
            meta.push(&key);
        }
        let q = vec![1.0f32, 1.0, -2.0, 0.5, 3.0, -1.0, 1.0, 0.25];
        let exact: f32 = key.iter().zip(&q).map(|(k, q)| k * q).sum();
        assert!((meta.upper_bound(&q) - exact).abs() < 1e-5);
    }

    #[test]
    fn negative_query_dims_use_the_minimum() {
        let mut meta = PageMeta::new(2);
        meta.push(&[1.0, 5.0]);
        meta.push(&[4.0, 2.0]);
        // q = [-1, 0]: the best key has the *smallest* first dimension.
        assert_eq!(meta.upper_bound(&[-1.0, 0.0]), -1.0);
    }

    #[test]
    fn single_key_page_bound_matches_its_score() {
        let mut meta = PageMeta::new(4);
        meta.push(&[0.3f32, -0.7, 1.1, 0.0]);
        let q = [2.0f32, 1.0, -1.0, 5.0];
        let exact: f32 = [0.3f32, -0.7, 1.1, 0.0]
            .iter()
            .zip(&q)
            .map(|(k, q)| k * q)
            .sum();
        assert!((meta.upper_bound(&q) - exact).abs() < 1e-6);
    }

    #[test]
    fn rank_pages_orders_by_bound_and_respects_the_budget() {
        let dim = 2usize;
        let mk = |v: f32| {
            let mut m = PageMeta::new(dim);
            m.push(&[v, v]);
            m
        };
        let metas = vec![mk(1.0), mk(5.0), mk(3.0), mk(4.0)];
        let q = [1.0f32, 1.0];
        let ranked = rank_pages(&q, &metas, 2);
        assert_eq!(ranked.len(), 2, "budget must truncate");
        assert_eq!(ranked[0].page, 1);
        assert_eq!(ranked[1].page, 3);
        assert!(ranked[0].bound >= ranked[1].bound);
    }

    #[test]
    fn keep_zero_returns_every_non_empty_page() {
        let mk = |v: f32| {
            let mut m = PageMeta::new(1);
            m.push(&[v]);
            m
        };
        let metas = vec![mk(1.0), PageMeta::new(1), mk(2.0)];
        let ranked = rank_pages(&[1.0], &metas, 0);
        assert_eq!(ranked.len(), 2, "empty pages are dropped");
    }

    #[test]
    fn empty_page_has_no_usable_bound() {
        let m = PageMeta::new(4);
        assert!(m.is_empty());
        // Nothing was folded in, so min/max are still the sentinels.
        assert!(!m.upper_bound(&[1.0; 4]).is_finite());
    }

    #[test]
    fn push_tracks_the_envelope() {
        let mut m = PageMeta::new(2);
        m.push(&[1.0, -2.0]);
        m.push(&[-3.0, 4.0]);
        assert_eq!(m.min, vec![-3.0, -2.0]);
        assert_eq!(m.max, vec![1.0, 4.0]);
        assert_eq!(m.tokens, 2);
    }
}
