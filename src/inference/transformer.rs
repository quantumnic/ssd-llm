//! Text generation on top of [`Engine`]: sampling, stop conditions, streaming
//! detokenization and prefix reuse across calls.

use crate::inference::engine::{Engine, Output, Session};
use crate::inference::grammar::GrammarAcceptor;
use crate::inference::sampler::{MirostatMode, Sampler};
use crate::inference::tokenizer::TokenDecoder;
use anyhow::{bail, Result};
use std::time::Instant;
use tracing::{info, warn};

#[derive(Debug, Clone)]
pub struct InferenceConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Maximum number of tokens to generate. `usize::MAX` means "until the
    /// context is full".
    pub max_tokens: usize,
    pub stop_sequences: Vec<String>,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Tail-Free Sampling z parameter (0.0 = disabled, 0.95 = typical)
    pub tfs_z: f32,
    /// Mirostat mode: 0 = disabled, 1 = v1, 2 = v2
    pub mirostat: u8,
    /// Mirostat target surprise (tau), default 5.0
    pub mirostat_tau: f32,
    /// Mirostat learning rate (eta), default 0.1
    pub mirostat_eta: f32,
    /// GBNF grammar string for constrained generation (empty = disabled)
    pub grammar: String,
    /// Min-P filtering threshold (0.0 = disabled, 0.05–0.2 typical)
    pub min_p: f32,
    /// Optional seed for reproducible sampling (None = random)
    pub seed: Option<u64>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            max_tokens: 512,
            stop_sequences: Vec::new(),
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            tfs_z: 0.0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            grammar: String::new(),
            min_p: 0.0,
            seed: None,
        }
    }
}

/// Build the appropriate sampler from inference configuration
pub fn build_sampler(config: &InferenceConfig) -> Sampler {
    let sampler = match config.mirostat {
        1 => Sampler::with_mirostat(
            config.temperature,
            MirostatMode::V1,
            config.mirostat_tau,
            config.mirostat_eta,
        ),
        2 => Sampler::with_mirostat(
            config.temperature,
            MirostatMode::V2,
            config.mirostat_tau,
            config.mirostat_eta,
        ),
        _ => {
            if config.tfs_z > 0.0 && config.tfs_z < 1.0 {
                Sampler::with_tfs(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.tfs_z,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                )
            } else {
                Sampler::with_min_p(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.min_p,
                    config.repetition_penalty,
                    config.frequency_penalty,
                    config.presence_penalty,
                )
            }
        }
    };
    if let Some(seed) = config.seed {
        sampler.with_seed(seed)
    } else {
        sampler
    }
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted an end-of-generation token or a stop sequence matched
    Stop,
    /// `max_tokens` or the context window was reached
    Length,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub text: String,
    pub token_count: usize,
    pub tokens_per_sec: f64,
    pub prompt_tokens: usize,
    /// Prompt tokens that were already in the session and not re-evaluated
    pub prompt_tokens_cached: usize,
    pub prompt_secs: f64,
    pub decode_secs: f64,
    pub kv_cache_bytes: usize,
    pub finish_reason: FinishReason,
}

/// Holds back text that could be the start of a stop sequence.
struct StopMatcher {
    stops: Vec<String>,
    pending: String,
}

impl StopMatcher {
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            pending: String::new(),
        }
    }

    /// Returns the text that is safe to emit and whether a stop matched.
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.pending.push_str(text);
        if let Some(pos) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()))
            .min()
        {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            return (out, true);
        }
        // Keep the longest tail that is a proper prefix of some stop sequence.
        let mut hold = 0;
        for s in &self.stops {
            let max = s.len().saturating_sub(1).min(self.pending.len());
            for n in (1..=max).rev() {
                let start = self.pending.len() - n;
                if self.pending.is_char_boundary(start) && s.starts_with(&self.pending[start..]) {
                    hold = hold.max(n);
                    break;
                }
            }
        }
        let split = self.pending.len() - hold;
        let out = self.pending[..split].to_string();
        self.pending.drain(..split);
        (out, false)
    }

    fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// Evaluate `prompt_tokens` in `session`, reusing the longest prefix the
/// session already holds. Returns the logits after the last prompt token and
/// the number of reused tokens.
pub fn prefill(
    engine: &Engine,
    session: &mut Session,
    prompt_tokens: &[u32],
) -> Result<(Vec<f32>, usize)> {
    if prompt_tokens.is_empty() {
        bail!("prompt is empty after tokenization");
    }
    let common = session
        .tokens()
        .iter()
        .zip(prompt_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count();
    // Always re-evaluate at least the last token so we get its logits.
    let reuse = common.min(prompt_tokens.len() - 1);
    engine.truncate(session, reuse);
    let logits = engine.eval(session, &prompt_tokens[reuse..], Output::LastLogits)?;
    Ok((logits, reuse))
}

/// Streaming generator — yields text as tokens are produced.
pub struct StreamingGenerator<'a> {
    engine: &'a Engine,
    session: &'a mut Session,
    sampler: Sampler,
    grammar: Option<GrammarAcceptor>,
    grammar_token_strings: Vec<String>,
    decoder: TokenDecoder,
    stops: StopMatcher,
    logits: Vec<f32>,
    history: Vec<u32>,
    remaining: usize,
    done: bool,
    finish_reason: FinishReason,
    pub prompt_tokens: usize,
    pub prompt_tokens_cached: usize,
    pub prompt_secs: f64,
    generated: usize,
    decode_start: Instant,
}

impl<'a> StreamingGenerator<'a> {
    /// Tokenize `prompt`, prefill the session and get ready to decode.
    pub fn new(
        engine: &'a Engine,
        session: &'a mut Session,
        prompt: &str,
        config: &InferenceConfig,
    ) -> Result<Self> {
        let tokens = engine.tokenizer().encode(prompt);
        Self::from_tokens(engine, session, &tokens, config)
    }

    pub fn from_tokens(
        engine: &'a Engine,
        session: &'a mut Session,
        prompt_tokens: &[u32],
        config: &InferenceConfig,
    ) -> Result<Self> {
        let n_ctx = engine.params().n_ctx;
        if prompt_tokens.len() >= n_ctx {
            bail!(
                "prompt has {} tokens but the context size is {}",
                prompt_tokens.len(),
                n_ctx
            );
        }
        let start = Instant::now();
        let (logits, cached) = prefill(engine, session, prompt_tokens)?;
        let prompt_secs = start.elapsed().as_secs_f64();
        let evaluated = prompt_tokens.len() - cached;
        info!(
            "Prefill: {} tokens ({} reused) in {:.1} ms ({:.1} tok/s)",
            prompt_tokens.len(),
            cached,
            prompt_secs * 1e3,
            evaluated as f64 / prompt_secs.max(1e-9)
        );

        let grammar = if config.grammar.is_empty() {
            None
        } else {
            match crate::inference::grammar::parse_grammar(&config.grammar) {
                Ok(g) => Some(GrammarAcceptor::new(g)),
                Err(e) => bail!("invalid grammar: {}", e),
            }
        };
        // The grammar mask needs every token's text; build the table once.
        let grammar_token_strings = if grammar.is_some() {
            let tok = engine.tokenizer();
            (0..tok.vocab_size() as u32)
                .map(|id| tok.decode_token(id))
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            engine,
            session,
            sampler: build_sampler(config),
            grammar,
            grammar_token_strings,
            decoder: TokenDecoder::new(),
            stops: StopMatcher::new(&config.stop_sequences),
            logits,
            history: prompt_tokens.to_vec(),
            remaining: config.max_tokens,
            done: false,
            finish_reason: FinishReason::Length,
            prompt_tokens: prompt_tokens.len(),
            prompt_tokens_cached: cached,
            prompt_secs,
            generated: 0,
            decode_start: Instant::now(),
        })
    }

    /// Next piece of generated text, or `None` when generation has ended.
    /// A returned piece may be empty while text is held back (an incomplete
    /// UTF-8 character or a possible stop sequence).
    pub fn next_token(&mut self) -> Result<Option<String>> {
        if self.done {
            return Ok(None);
        }
        if self.remaining == 0 || self.session.n_past() >= self.engine.params().n_ctx {
            return Ok(self.end(FinishReason::Length));
        }

        let tok = self.engine.tokenizer();
        self.sampler
            .apply_penalties(&mut self.logits, &self.history);
        if let Some(acceptor) = &self.grammar {
            crate::inference::grammar::apply_grammar_mask(
                &mut self.logits,
                acceptor,
                &self.grammar_token_strings,
            );
        }
        let id = self.sampler.sample(&self.logits);

        if tok.is_eog(id) {
            return Ok(self.end(FinishReason::Stop));
        }

        self.history.push(id);
        self.generated += 1;
        self.remaining -= 1;

        let piece = self.decoder.push(tok, id);
        if let Some(acceptor) = &mut self.grammar {
            acceptor.accept_str(&piece);
        }
        let (text, stopped) = self.stops.push(&piece);
        if stopped {
            self.done = true;
            self.finish_reason = FinishReason::Stop;
            return Ok(Some(text));
        }

        // Evaluate the new token unless nothing more will be sampled.
        if self.remaining > 0 && self.session.n_past() < self.engine.params().n_ctx {
            self.logits = self.engine.eval(self.session, &[id], Output::LastLogits)?;
        } else {
            self.remaining = 0;
        }
        Ok(Some(text))
    }

    /// End generation; flush any text that was being held back.
    fn end(&mut self, reason: FinishReason) -> Option<String> {
        self.done = true;
        self.finish_reason = reason;
        let mut tail = self.decoder.finish();
        let (mut text, stopped) = self.stops.push(&tail);
        if !stopped {
            text.push_str(&self.stops.finish());
        } else {
            self.finish_reason = FinishReason::Stop;
        }
        tail.clear();
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }

    pub fn finish_reason(&self) -> FinishReason {
        self.finish_reason
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Tokens generated so far.
    pub fn generated(&self) -> usize {
        self.generated
    }

    pub fn decode_secs(&self) -> f64 {
        self.decode_start.elapsed().as_secs_f64()
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.session.kv_bytes()
    }
}

/// Generate a completion in a fresh session.
pub fn generate(
    engine: &Engine,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<GenerationResult> {
    let mut session = engine.new_session();
    generate_in_session(engine, &mut session, prompt, config)
}

/// Generate a completion, reusing whatever prefix of the prompt `session`
/// already holds.
pub fn generate_in_session(
    engine: &Engine,
    session: &mut Session,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<GenerationResult> {
    let mut gen = StreamingGenerator::new(engine, session, prompt, config)?;
    let mut text = String::new();
    while let Some(piece) = gen.next_token()? {
        text.push_str(&piece);
    }
    let decode_secs = gen.decode_secs();
    let token_count = gen.generated();
    let tokens_per_sec = if decode_secs > 0.0 {
        token_count as f64 / decode_secs
    } else {
        0.0
    };
    info!(
        "Decode: {} tokens in {:.1} ms ({:.1} tok/s)",
        token_count,
        decode_secs * 1e3,
        tokens_per_sec
    );
    Ok(GenerationResult {
        text,
        token_count,
        tokens_per_sec,
        prompt_tokens: gen.prompt_tokens,
        prompt_tokens_cached: gen.prompt_tokens_cached,
        prompt_secs: gen.prompt_secs,
        decode_secs,
        kv_cache_bytes: gen.kv_cache_bytes(),
        finish_reason: gen.finish_reason(),
    })
}

/// Create a streaming generator that yields text piece by piece.
pub fn generate_streaming<'a>(
    engine: &'a Engine,
    session: &'a mut Session,
    prompt: &str,
    config: &InferenceConfig,
) -> Result<StreamingGenerator<'a>> {
    StreamingGenerator::new(engine, session, prompt, config)
}

/// Result of embedding extraction
pub struct EmbeddingResult {
    pub embedding: Vec<f32>,
    pub prompt_tokens: usize,
}

/// Compute an embedding for `text`: the final normalized hidden state of the
/// last token, optionally L2-normalized.
///
/// This is last-token pooling on a generative model. Dedicated embedding
/// models (BERT-style, mean pooling) are not supported.
pub fn embed(engine: &Engine, text: &str, normalize: bool) -> Result<EmbeddingResult> {
    let tokens = engine.tokenizer().encode(text);
    if tokens.is_empty() {
        bail!("input is empty after tokenization");
    }
    if tokens.len() > engine.params().n_ctx {
        warn!("embedding input is longer than the context; it will be rejected");
    }
    let mut session = engine.new_session();
    let mut hidden = engine.eval(&mut session, &tokens, Output::LastHidden)?;
    if normalize {
        let norm = hidden.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for x in &mut hidden {
                *x /= norm;
            }
        }
    }
    Ok(EmbeddingResult {
        embedding: hidden,
        prompt_tokens: tokens.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inference_config_default() {
        let config = InferenceConfig::default();
        assert!((config.temperature - 0.7).abs() < 1e-6);
        assert_eq!(config.top_k, 40);
        assert!((config.top_p - 0.9).abs() < 1e-6);
        assert_eq!(config.max_tokens, 512);
        assert!((config.min_p - 0.0).abs() < 1e-6);
        assert!(config.seed.is_none());
        assert!((config.repetition_penalty - 1.0).abs() < 1e-6);
        assert_eq!(config.mirostat, 0);
    }

    #[test]
    fn test_build_sampler_with_min_p() {
        let config = InferenceConfig {
            min_p: 0.1,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn test_build_sampler_with_seed_deterministic() {
        let config = InferenceConfig {
            seed: Some(42),
            temperature: 1.0,
            ..Default::default()
        };
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        let s1 = build_sampler(&config);
        let s2 = build_sampler(&config);
        let t1: Vec<u32> = (0..10).map(|_| s1.sample(&logits)).collect();
        let t2: Vec<u32> = (0..10).map(|_| s2.sample(&logits)).collect();
        assert_eq!(t1, t2, "Seeded build_sampler should be deterministic");
    }

    #[test]
    fn test_build_sampler_mirostat_mode() {
        let config = InferenceConfig {
            mirostat: 2,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn test_build_sampler_tfs() {
        let config = InferenceConfig {
            tfs_z: 0.95,
            ..Default::default()
        };
        let sampler = build_sampler(&config);
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let token = sampler.sample(&logits);
        assert!((token as usize) < logits.len());
    }

    #[test]
    fn stop_matcher_cuts_at_stop_sequence() {
        let mut m = StopMatcher::new(&["</end>".to_string()]);
        let (a, s) = m.push("hello <");
        assert_eq!((a.as_str(), s), ("hello ", false));
        let (b, s) = m.push("/en");
        assert_eq!((b.as_str(), s), ("", false));
        let (c, s) = m.push("d> ignored");
        assert_eq!((c.as_str(), s), ("", true));
    }

    #[test]
    fn stop_matcher_releases_false_prefix() {
        let mut m = StopMatcher::new(&["STOP".to_string()]);
        let (a, _) = m.push("ST");
        assert_eq!(a, "");
        let (b, s) = m.push("ART");
        assert_eq!((b.as_str(), s), ("START", false));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn stop_matcher_without_stops_passes_through() {
        let mut m = StopMatcher::new(&[]);
        assert_eq!(m.push("abc"), ("abc".to_string(), false));
    }
}
