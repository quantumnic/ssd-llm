//! Speculative Decoding — accelerate inference using a small draft model
//!
//! Algorithm (Leviathan et al., 2023; Chen et al., 2023):
//! 1. Draft model generates K candidate tokens autoregressively (cheap)
//! 2. Target model verifies all K tokens in a single batched forward pass
//!    (one walk over its layers, so its weights are read from SSD once per
//!    round instead of once per token)
//! 3. Accept tokens left-to-right until first rejection
//! 4. On rejection, resample from adjusted distribution: max(0, p_target - p_draft)
//! 5. Accepted tokens = "free" — they cost only the draft model's compute
//!
//! For ssd-llm this is especially powerful: the draft model (e.g. 1B) fits in RAM
//! while the target model (e.g. 70B) streams from SSD. Speculative decoding reduces
//! the number of expensive SSD-streaming forward passes.

/// Adaptive draft length controller
/// Adjusts K based on rolling acceptance rate to optimize throughput.
/// High acceptance → increase K (more tokens per speculation round)
/// Low acceptance → decrease K (avoid wasted draft compute)
pub struct AdaptiveDrafter {
    /// Current draft length
    current_k: usize,
    /// Minimum draft length
    min_k: usize,
    /// Maximum draft length
    max_k: usize,
    /// Exponential moving average of acceptance rate
    ema_acceptance: f64,
    /// EMA smoothing factor (higher = more responsive)
    alpha: f64,
    /// Number of rounds observed
    rounds: usize,
}

impl AdaptiveDrafter {
    pub fn new(initial_k: usize, min_k: usize, max_k: usize) -> Self {
        Self {
            current_k: initial_k,
            min_k: min_k.max(1),
            max_k,
            ema_acceptance: 0.5, // start neutral
            alpha: 0.3,
            rounds: 0,
        }
    }

    /// Report the result of a speculation round
    pub fn update(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let rate = accepted as f64 / proposed as f64;
        self.ema_acceptance = self.alpha * rate + (1.0 - self.alpha) * self.ema_acceptance;
        self.rounds += 1;

        // Adjust K based on acceptance rate
        // High acceptance (>70%) → try more tokens
        // Low acceptance (<40%) → draft fewer tokens
        if self.rounds >= 2 {
            if self.ema_acceptance > 0.7 && self.current_k < self.max_k {
                self.current_k += 1;
            } else if self.ema_acceptance < 0.4 && self.current_k > self.min_k {
                self.current_k -= 1;
            }
        }
    }

    /// Get current draft length
    pub fn k(&self) -> usize {
        self.current_k
    }

    /// Get current EMA acceptance rate
    pub fn acceptance_rate(&self) -> f64 {
        self.ema_acceptance
    }
}

use crate::inference::engine::{Engine, Output};
use anyhow::{bail, Result};
use std::time::Instant;
use tracing::{debug, info};

/// Configuration for speculative decoding
pub struct SpeculativeConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    /// Number of tokens to draft per speculation step (K), or initial K if adaptive
    pub draft_ahead: usize,
    /// Enable adaptive draft length (adjusts K based on acceptance rate)
    pub adaptive: bool,
}

/// Result of speculative decoding
pub struct SpeculativeResult {
    pub text: String,
    pub token_count: usize,
    pub tokens_per_sec: f64,
    pub prompt_tokens: usize,
    pub kv_cache_bytes: usize,
    /// Total draft tokens proposed
    pub draft_tokens_total: usize,
    /// Total draft tokens accepted
    pub draft_tokens_accepted: usize,
    /// Acceptance rate as fraction
    pub acceptance_rate: f64,
    /// Number of target model forward passes (= speculation rounds + resamples)
    pub target_forward_passes: usize,
}

/// Compute probability distribution from logits with temperature
fn logits_to_probs(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return vec![];
    }
    let scaled: Vec<f32> = if temperature < 1e-6 {
        logits.to_vec()
    } else {
        logits.iter().map(|&l| l / temperature).collect()
    };
    let max_val = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = scaled.iter().map(|&v| (v - max_val).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
    probs
}

/// Sample from a probability distribution
fn sample_from_probs(probs: &[f32], rng: &mut XorShift64) -> u32 {
    let r = rng.next_f32();
    let mut cumulative = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += p;
        if r <= cumulative {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Simple RNG for speculative decoding acceptance checks
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        Self {
            state: seed ^ 0x517cc1b727220a95,
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
}

/// Run speculative decoding: `draft` proposes tokens, `target` verifies each
/// round of proposals in one batched pass.
///
/// The output distribution equals sampling from `target` at the configured
/// temperature (top-k/top-p are not applied in this mode). At temperature 0
/// the result is exactly the target model's greedy output.
pub fn generate_speculative(
    target: &Engine,
    draft: &Engine,
    prompt: &str,
    config: &SpeculativeConfig,
) -> Result<SpeculativeResult> {
    if target.params().n_vocab != draft.params().n_vocab {
        bail!(
            "draft model vocabulary ({} tokens) does not match the target's ({})",
            draft.params().n_vocab,
            target.params().n_vocab
        );
    }
    let tok = target.tokenizer();
    let prompt_tokens = tok.encode(prompt);
    if prompt_tokens.is_empty() {
        bail!("prompt is empty after tokenization");
    }
    let n_ctx = target.params().n_ctx.min(draft.params().n_ctx);
    if prompt_tokens.len() >= n_ctx {
        bail!(
            "prompt has {} tokens but the context size is {}",
            prompt_tokens.len(),
            n_ctx
        );
    }
    let n_vocab = target.params().n_vocab;
    let greedy = config.temperature < 1e-6;
    let temp = config.temperature;

    let mut t_sess = target.new_session();
    let mut d_sess = draft.new_session();
    let start = Instant::now();
    let mut target_logits = target.eval(&mut t_sess, &prompt_tokens, Output::LastLogits)?;
    let mut draft_logits = draft.eval(&mut d_sess, &prompt_tokens, Output::LastLogits)?;
    let mut target_passes = 1usize;

    let mut rng = XorShift64::new();
    let mut drafter = AdaptiveDrafter::new(config.draft_ahead.max(1), 1, 16);
    let mut generated: Vec<u32> = Vec::new();
    // A token already emitted but not yet evaluated by the target; it rides
    // along at the front of the next verification batch.
    let mut pending: Option<u32> = None;
    let mut draft_total = 0usize;
    let mut draft_accepted = 0usize;

    let pick = |logits: &[f32], rng: &mut XorShift64| -> (u32, Vec<f32>) {
        let probs = logits_to_probs(logits, temp);
        let id = if greedy {
            argmax(logits)
        } else {
            sample_from_probs(&probs, rng)
        };
        (id, probs)
    };

    'outer: while generated.len() < config.max_tokens {
        let off = usize::from(pending.is_some());
        let room = n_ctx.saturating_sub(t_sess.n_past() + off);
        let want = if config.adaptive {
            drafter.k()
        } else {
            config.draft_ahead.max(1)
        };
        let k = want.min(room).min(config.max_tokens - generated.len());
        if k == 0 {
            break;
        }

        // 1. Draft k tokens.
        let d_base = d_sess.n_past();
        let mut drafts: Vec<u32> = Vec::with_capacity(k);
        let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(k);
        for _ in 0..k {
            let (id, probs) = pick(&draft_logits, &mut rng);
            drafts.push(id);
            draft_probs.push(probs);
            if tok.is_eog(id) || d_sess.n_past() >= draft.params().n_ctx {
                break;
            }
            draft_logits = draft.eval(&mut d_sess, &[id], Output::LastLogits)?;
        }
        let k = drafts.len();
        draft_total += k;

        // 2. Verify all of them with one pass over the target.
        let t_base = t_sess.n_past();
        let mut batch: Vec<u32> = pending.into_iter().collect();
        batch.extend_from_slice(&drafts);
        let all = target.eval(&mut t_sess, &batch, Output::AllLogits)?;
        target_passes += 1;
        // Logits that predict draft i (0-based).
        let logits_for = |i: usize, first: &[f32]| -> Vec<f32> {
            if i == 0 && off == 0 {
                first.to_vec()
            } else {
                let row = off + i - 1;
                all[row * n_vocab..(row + 1) * n_vocab].to_vec()
            }
        };

        // 3. Accept a prefix; correct the first rejected position.
        let mut accepted = 0usize;
        let mut correction: Option<u32> = None;
        for i in 0..k {
            let tl = logits_for(i, &target_logits);
            let d = drafts[i];
            let ok = if greedy {
                argmax(&tl) == d
            } else {
                let p = logits_to_probs(&tl, temp);
                let q = &draft_probs[i];
                let ratio = if q[d as usize] > 0.0 {
                    p[d as usize] / q[d as usize]
                } else {
                    0.0
                };
                if rng.next_f32() < ratio.min(1.0) {
                    true
                } else {
                    // Resample from the residual distribution max(0, p - q).
                    let mut resid: Vec<f32> = p
                        .iter()
                        .zip(q.iter())
                        .map(|(a, b)| (a - b).max(0.0))
                        .collect();
                    let sum: f32 = resid.iter().sum();
                    if sum > 0.0 {
                        resid.iter_mut().for_each(|r| *r /= sum);
                        correction = Some(sample_from_probs(&resid, &mut rng));
                    } else {
                        correction = Some(sample_from_probs(&p, &mut rng));
                    }
                    false
                }
            };
            if !ok {
                if greedy {
                    correction = Some(argmax(&tl));
                }
                break;
            }
            accepted += 1;
        }
        draft_accepted += accepted;
        drafter.update(k, accepted);

        for &d in &drafts[..accepted] {
            if tok.is_eog(d) {
                break 'outer;
            }
            generated.push(d);
        }

        match correction {
            None => {
                // Everything accepted: the last row predicts the next token.
                let row = off + k - 1;
                target_logits = all[row * n_vocab..(row + 1) * n_vocab].to_vec();
                pending = None;
                if drafts.last().is_some_and(|&d| tok.is_eog(d)) {
                    break;
                }
            }
            Some(c) => {
                // Roll both models back to the accepted prefix.
                target.truncate(&mut t_sess, t_base + off + accepted);
                draft.truncate(&mut d_sess, d_base + accepted);
                if tok.is_eog(c) || generated.len() >= config.max_tokens {
                    break;
                }
                generated.push(c);
                pending = Some(c);
                if d_sess.n_past() >= draft.params().n_ctx {
                    break;
                }
                draft_logits = draft.eval(&mut d_sess, &[c], Output::LastLogits)?;
            }
        }
        debug!(
            "speculation round: drafted {}, accepted {}, total {}",
            k,
            accepted,
            generated.len()
        );
    }

    let elapsed = start.elapsed().as_secs_f64();
    let token_count = generated.len();
    info!(
        "Speculative decode: {} tokens, {}/{} drafts accepted, {} target passes",
        token_count, draft_accepted, draft_total, target_passes
    );
    Ok(SpeculativeResult {
        text: tok.decode(&generated),
        token_count,
        tokens_per_sec: if elapsed > 0.0 {
            token_count as f64 / elapsed
        } else {
            0.0
        },
        prompt_tokens: prompt_tokens.len(),
        kv_cache_bytes: t_sess.kv_bytes() + d_sess.kv_bytes(),
        draft_tokens_total: draft_total,
        draft_tokens_accepted: draft_accepted,
        acceptance_rate: if draft_total > 0 {
            draft_accepted as f64 / draft_total as f64
        } else {
            0.0
        },
        target_forward_passes: target_passes,
    })
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_logits_to_probs_sums_to_one() {
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let probs = logits_to_probs(&logits, 1.0);
        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "Probs should sum to 1.0, got {}",
            sum
        );
    }

    #[test]
    fn test_logits_to_probs_temperature_sharpening() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs_hot = logits_to_probs(&logits, 2.0);
        let probs_cold = logits_to_probs(&logits, 0.1);
        // Cold temperature should make distribution sharper (max prob higher)
        let max_hot = probs_hot.iter().cloned().fold(0.0f32, f32::max);
        let max_cold = probs_cold.iter().cloned().fold(0.0f32, f32::max);
        assert!(max_cold > max_hot, "Cold temp should be sharper");
    }

    #[test]
    fn test_xorshift_range() {
        let mut rng = XorShift64::new();
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "RNG value {} out of range", v);
        }
    }

    #[test]
    fn test_sample_from_probs_deterministic() {
        let probs = vec![0.0, 0.0, 1.0, 0.0];
        let mut rng = XorShift64::new();
        // With prob=1.0 at index 2, should always return 2
        for _ in 0..100 {
            assert_eq!(sample_from_probs(&probs, &mut rng), 2);
        }
    }

    #[test]
    fn test_adaptive_drafter_increases_k() {
        let mut drafter = AdaptiveDrafter::new(5, 1, 15);
        assert_eq!(drafter.k(), 5);
        // Simulate high acceptance rate
        for _ in 0..5 {
            drafter.update(5, 5); // 100% acceptance
        }
        assert!(
            drafter.k() > 5,
            "K should increase with high acceptance, got {}",
            drafter.k()
        );
    }

    #[test]
    fn test_adaptive_drafter_decreases_k() {
        let mut drafter = AdaptiveDrafter::new(5, 1, 15);
        // Simulate low acceptance rate
        for _ in 0..5 {
            drafter.update(5, 1); // 20% acceptance
        }
        assert!(
            drafter.k() < 5,
            "K should decrease with low acceptance, got {}",
            drafter.k()
        );
    }

    #[test]
    fn test_adaptive_drafter_respects_bounds() {
        let mut drafter = AdaptiveDrafter::new(3, 2, 4);
        // Drive acceptance very low
        for _ in 0..20 {
            drafter.update(5, 0); // 0% acceptance
        }
        assert!(drafter.k() >= 2, "K should not go below min_k");
        // Drive acceptance very high
        let mut drafter2 = AdaptiveDrafter::new(3, 2, 4);
        for _ in 0..20 {
            drafter2.update(5, 5); // 100% acceptance
        }
        assert!(drafter2.k() <= 4, "K should not exceed max_k");
    }
}
