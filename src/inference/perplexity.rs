//! Perplexity evaluation — measure model quality on text datasets
//!
//! Perplexity (PPL) is the exponential of the average negative log-likelihood per token.
//! Lower perplexity = better model quality. This is the standard metric for comparing
//! quantization methods and evaluating model quality.
//!
//! Supports:
//! - Sliding window evaluation for long texts (llama.cpp-compatible)
//! - Stride-based chunking for texts exceeding context length
//! - Per-chunk and aggregate statistics
//! - JSON output for CI/CD integration

use crate::inference::engine::{Engine, Output};
use anyhow::{bail, Result};
use std::time::Instant;
use tracing::info;

/// Configuration for perplexity evaluation
pub struct PerplexityConfig {
    /// Context window size (0 = use model's n_ctx)
    pub context_size: usize,
    /// Stride for sliding window (0 = context_size / 2)
    pub stride: usize,
    /// Show per-chunk results
    pub verbose: bool,
}

/// Result of perplexity evaluation
pub struct PerplexityResult {
    /// Overall perplexity
    pub perplexity: f64,
    /// Average negative log-likelihood per token
    pub nll: f64,
    /// Total tokens evaluated
    pub tokens_evaluated: usize,
    /// Total tokens in input
    pub total_tokens: usize,
    /// Number of chunks processed
    pub chunks: usize,
    /// Per-chunk perplexity values
    pub chunk_perplexities: Vec<f64>,
    /// Time taken in seconds
    pub elapsed_secs: f64,
    /// Tokens per second (evaluation throughput)
    pub tokens_per_sec: f64,
}

impl PerplexityResult {
    /// Format as JSON string
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"perplexity\": {:.4},\n",
                "  \"nll\": {:.6},\n",
                "  \"tokens_evaluated\": {},\n",
                "  \"total_tokens\": {},\n",
                "  \"chunks\": {},\n",
                "  \"elapsed_secs\": {:.2},\n",
                "  \"tokens_per_sec\": {:.1},\n",
                "  \"chunk_perplexities\": [{}]\n",
                "}}"
            ),
            self.perplexity,
            self.nll,
            self.tokens_evaluated,
            self.total_tokens,
            self.chunks,
            self.elapsed_secs,
            self.tokens_per_sec,
            self.chunk_perplexities
                .iter()
                .map(|p| format!("{:.4}", p))
                .collect::<Vec<_>>()
                .join(", "),
        )
    }
}

/// Compute log-softmax of logits, returning log-probabilities
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let log_sum_exp = max as f64 + sum_exp.ln();
    logits
        .iter()
        .map(|&x| (x as f64 - log_sum_exp) as f32)
        .collect()
}

/// Evaluate perplexity on a text string.
///
/// For each position i in the tokenized text, we compute the model's prediction
/// for token[i] given tokens[0..i], and measure the negative log-likelihood.
/// Perplexity = exp(average NLL).
pub fn evaluate_perplexity(
    engine: &Engine,
    text: &str,
    config: &PerplexityConfig,
) -> Result<PerplexityResult> {
    let model_ctx = engine.params().n_ctx;
    let vocab_size = engine.params().n_vocab;

    let ctx_size = if config.context_size > 0 {
        config.context_size.min(model_ctx)
    } else {
        model_ctx
    };

    let stride = if config.stride > 0 {
        config.stride.min(ctx_size)
    } else {
        ctx_size / 2
    };

    let tokens = engine.tokenizer().encode(text);
    let total_tokens = tokens.len();

    if total_tokens < 2 {
        bail!(
            "Text too short for perplexity evaluation ({} tokens, need at least 2)",
            total_tokens
        );
    }

    info!(
        "Perplexity eval: {} tokens, ctx={}, stride={}, vocab={}",
        total_tokens, ctx_size, stride, vocab_size
    );

    let start = Instant::now();

    let mut total_nll: f64 = 0.0;
    let mut tokens_evaluated: usize = 0;
    let mut chunk_perplexities: Vec<f64> = Vec::new();

    // Process text in chunks with sliding window
    let mut chunk_start: usize = 0;
    let mut chunk_idx: usize = 0;

    while chunk_start < total_tokens.saturating_sub(1) {
        let chunk_end = (chunk_start + ctx_size).min(total_tokens);
        let chunk_tokens = &tokens[chunk_start..chunk_end];
        let chunk_len = chunk_tokens.len();

        if chunk_len < 2 {
            break;
        }

        // Determine which tokens in this chunk to score.
        // For the first chunk, we score positions 1..chunk_len (can't predict the first token).
        // For subsequent chunks with overlap, we only score the non-overlapping (new) positions
        // to avoid double-counting.
        let score_start = if chunk_start == 0 {
            1 // Skip first token (no context to predict it)
        } else {
            // With stride < ctx_size, we have overlap. Only score the new tokens.
            ctx_size - stride
        };

        // One batched pass gives the logits at every position of the chunk.
        let mut session = engine.new_session();
        let logits = engine.eval(&mut session, chunk_tokens, Output::AllLogits)?;
        let score_start = score_start.min(chunk_len - 1).max(1);
        let mut chunk_nll = 0.0f64;
        for pos in score_start..chunk_len {
            // Logits at pos-1 predict the token at pos.
            let row = &logits[(pos - 1) * vocab_size..pos * vocab_size];
            let lp = log_softmax(row);
            chunk_nll -= lp[chunk_tokens[pos] as usize] as f64;
        }

        let scored_count = chunk_len - score_start;
        let chunk_avg_nll = chunk_nll / scored_count as f64;
        let chunk_ppl = chunk_avg_nll.exp();

        total_nll += chunk_nll;
        tokens_evaluated += scored_count;
        chunk_perplexities.push(chunk_ppl);

        chunk_idx += 1;
        if config.verbose {
            println!(
                "  chunk {}: tokens [{}-{}), scored {}, PPL = {:.4}",
                chunk_idx, chunk_start, chunk_end, scored_count, chunk_ppl,
            );
        }

        // Advance by stride
        if chunk_end >= total_tokens {
            break;
        }
        chunk_start += stride;
    }

    let elapsed = start.elapsed();
    let avg_nll = total_nll / tokens_evaluated as f64;
    let perplexity = avg_nll.exp();

    Ok(PerplexityResult {
        perplexity,
        nll: avg_nll,
        tokens_evaluated,
        total_tokens,
        chunks: chunk_perplexities.len(),
        chunk_perplexities,
        elapsed_secs: elapsed.as_secs_f64(),
        tokens_per_sec: tokens_evaluated as f64 / elapsed.as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_softmax_uniform() {
        let logits = vec![1.0, 1.0, 1.0, 1.0];
        let log_probs = log_softmax(&logits);
        let expected = -(4.0f32).ln();
        for lp in &log_probs {
            assert!(
                (lp - expected).abs() < 1e-5,
                "got {}, expected {}",
                lp,
                expected
            );
        }
    }

    #[test]
    fn test_log_softmax_peaked() {
        let logits = vec![10.0, 0.0, 0.0, 0.0];
        let log_probs = log_softmax(&logits);
        // First element should have log-prob close to 0 (high probability)
        assert!(log_probs[0] > -0.01);
        // Others should have very negative log-probs
        assert!(log_probs[1] < -9.0);
    }

    #[test]
    fn test_log_softmax_sums_to_one() {
        let logits = vec![2.0, 1.0, 0.5, -1.0, 3.0];
        let log_probs = log_softmax(&logits);
        let sum: f64 = log_probs.iter().map(|&lp| (lp as f64).exp()).sum();
        assert!((sum - 1.0).abs() < 1e-5, "probabilities sum to {}", sum);
    }

    #[test]
    fn test_log_softmax_numerical_stability() {
        // Very large logits should not cause overflow
        let logits = vec![1000.0, 999.0, 998.0];
        let log_probs = log_softmax(&logits);
        assert!(log_probs[0].is_finite());
        assert!(log_probs[1].is_finite());
        assert!(log_probs[2].is_finite());
        // First should be highest
        assert!(log_probs[0] > log_probs[1]);
        assert!(log_probs[1] > log_probs[2]);
    }

    #[test]
    fn test_perplexity_result_json() {
        let result = PerplexityResult {
            perplexity: 12.345,
            nll: 2.5135,
            tokens_evaluated: 1000,
            total_tokens: 1024,
            chunks: 2,
            chunk_perplexities: vec![11.5, 13.2],
            elapsed_secs: 45.67,
            tokens_per_sec: 21.9,
        };
        let json = result.to_json();
        assert!(json.contains("\"perplexity\": 12.3450"));
        assert!(json.contains("\"tokens_evaluated\": 1000"));
        assert!(json.contains("\"chunks\": 2"));
        assert!(json.contains("11.5000"));
        assert!(json.contains("13.2000"));
    }
}
