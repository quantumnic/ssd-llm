//! Benchmark: measures real prompt-processing and decode speed.
//!
//! Every number reported here is timed on this machine with the given model
//! and memory budget — nothing is estimated or extrapolated.

use crate::inference::engine::{Engine, Output};
use anyhow::{bail, Result};
use serde_json::json;
use std::path::Path;
use std::time::Instant;

/// Tokens evaluated in the prompt-processing measurement (capped by context).
const PREFILL_TOKENS: usize = 128;
/// Tokens generated in the decode measurement (capped by context).
const DECODE_TOKENS: usize = 32;

const BENCH_TEXT: &str = "The quick brown fox jumps over the lazy dog. \
Large language models predict the next token given all the tokens before it. ";

/// Measured benchmark results
#[derive(Debug, Clone)]
pub struct BenchmarkResults {
    pub model_path: String,
    pub architecture: String,
    pub file_size_bytes: u64,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub memory_budget_bytes: usize,
    /// Layers whose weights are kept in RAM; the rest are read from SSD on
    /// every pass.
    pub resident_layers: usize,
    /// Weight bytes read from SSD for each pass over the model.
    pub streamed_bytes_per_pass: usize,
    pub load_ms: f64,
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub decode_tokens: usize,
    pub decode_ms: f64,
}

impl BenchmarkResults {
    pub fn prefill_tok_per_sec(&self) -> f64 {
        rate(self.prefill_tokens, self.prefill_ms)
    }

    pub fn decode_tok_per_sec(&self) -> f64 {
        rate(self.decode_tokens, self.decode_ms)
    }

    pub fn to_json(&self) -> String {
        let v = json!({
            "model": {
                "path": self.model_path,
                "architecture": self.architecture,
                "file_size_bytes": self.file_size_bytes,
                "layers": self.n_layers,
                "n_embd": self.n_embd,
                "vocab_size": self.n_vocab,
            },
            "memory_budget_bytes": self.memory_budget_bytes,
            "resident_layers": self.resident_layers,
            "streamed_bytes_per_pass": self.streamed_bytes_per_pass,
            "load_ms": self.load_ms,
            "prefill": {
                "tokens": self.prefill_tokens,
                "ms": self.prefill_ms,
                "tok_per_sec": self.prefill_tok_per_sec(),
            },
            "decode": {
                "tokens": self.decode_tokens,
                "ms": self.decode_ms,
                "tok_per_sec": self.decode_tok_per_sec(),
            },
        });
        serde_json::to_string_pretty(&v).unwrap_or_else(|_| v.to_string())
    }

    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        md.push_str("# ssd-llm benchmark\n\n");
        md.push_str("| Metric | Value |\n|---|---|\n");
        md.push_str(&format!("| Model | {} |\n", self.model_path));
        md.push_str(&format!("| Architecture | {} |\n", self.architecture));
        md.push_str(&format!(
            "| File size | {:.2} GB |\n",
            self.file_size_bytes as f64 / GIB
        ));
        md.push_str(&format!(
            "| Memory budget | {:.2} GB |\n",
            self.memory_budget_bytes as f64 / GIB
        ));
        md.push_str(&format!(
            "| Layers in RAM | {} of {} |\n",
            self.resident_layers, self.n_layers
        ));
        md.push_str(&format!(
            "| Read from SSD per pass | {:.2} GB |\n",
            self.streamed_bytes_per_pass as f64 / GIB
        ));
        md.push_str(&format!("| Load time | {:.0} ms |\n", self.load_ms));
        md.push_str(&format!(
            "| Prompt processing | {:.2} tok/s ({} tokens) |\n",
            self.prefill_tok_per_sec(),
            self.prefill_tokens
        ));
        md.push_str(&format!(
            "| Decode | {:.2} tok/s ({} tokens) |\n",
            self.decode_tok_per_sec(),
            self.decode_tokens
        ));
        md
    }
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn rate(tokens: usize, ms: f64) -> f64 {
    if ms > 0.0 {
        tokens as f64 / (ms / 1e3)
    } else {
        0.0
    }
}

/// Load the model and time a real prompt evaluation and a real greedy decode.
pub fn run_benchmark_structured(model_path: &Path, budget: usize) -> Result<BenchmarkResults> {
    let t = Instant::now();
    let engine = Engine::open(model_path, budget)?;
    let load_ms = t.elapsed().as_secs_f64() * 1e3;
    let p = engine.params();
    if p.n_ctx < 4 {
        bail!("model context ({}) is too small to benchmark", p.n_ctx);
    }

    // Build a prompt of the wanted length by repeating a fixed text.
    let n_prefill = PREFILL_TOKENS.min(p.n_ctx / 2).max(1);
    let n_decode = DECODE_TOKENS.min(p.n_ctx - n_prefill - 1).max(1);
    let tok = engine.tokenizer();
    let mut tokens = tok.encode(BENCH_TEXT);
    if tokens.is_empty() {
        bail!("tokenizer produced no tokens for the benchmark text");
    }
    let body = tok.encode_with(BENCH_TEXT, false, false);
    while tokens.len() < n_prefill && !body.is_empty() {
        tokens.extend_from_slice(&body);
    }
    tokens.truncate(n_prefill);

    let mut session = engine.new_session();
    let t = Instant::now();
    let mut logits = engine.eval(&mut session, &tokens, Output::LastLogits)?;
    let prefill_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    for _ in 0..n_decode {
        let mut best = 0usize;
        for (i, x) in logits.iter().enumerate() {
            if *x > logits[best] {
                best = i;
            }
        }
        logits = engine.eval(&mut session, &[best as u32], Output::LastLogits)?;
    }
    let decode_ms = t.elapsed().as_secs_f64() * 1e3;

    Ok(BenchmarkResults {
        model_path: model_path.display().to_string(),
        architecture: p.arch.clone(),
        file_size_bytes: engine.gguf().file_size,
        n_layers: p.n_layer,
        n_embd: p.n_embd,
        n_vocab: p.n_vocab,
        memory_budget_bytes: budget,
        resident_layers: engine.resident_layers(),
        streamed_bytes_per_pass: engine.streamed_bytes_per_pass(),
        load_ms,
        prefill_tokens: tokens.len(),
        prefill_ms,
        decode_tokens: n_decode,
        decode_ms,
    })
}

/// Run the benchmark and print a human-readable report.
pub fn run_benchmark(model_path: &Path, budget: usize) -> Result<()> {
    let r = run_benchmark_structured(model_path, budget)?;
    println!("=== ssd-llm benchmark (measured) ===");
    println!("Model:             {}", r.model_path);
    println!(
        "Architecture:      {} ({} layers, {} embd)",
        r.architecture, r.n_layers, r.n_embd
    );
    println!(
        "File size:         {:.2} GB",
        r.file_size_bytes as f64 / GIB
    );
    println!(
        "Memory budget:     {:.2} GB",
        r.memory_budget_bytes as f64 / GIB
    );
    println!("Layers in RAM:     {} of {}", r.resident_layers, r.n_layers);
    println!(
        "SSD read per pass: {:.2} GB",
        r.streamed_bytes_per_pass as f64 / GIB
    );
    println!("Load time:         {:.0} ms", r.load_ms);
    println!(
        "Prompt processing: {:.2} tok/s ({} tokens in {:.0} ms)",
        r.prefill_tok_per_sec(),
        r.prefill_tokens,
        r.prefill_ms
    );
    println!(
        "Decode:            {:.2} tok/s ({} tokens in {:.0} ms)",
        r.decode_tok_per_sec(),
        r.decode_tokens,
        r.decode_ms
    );
    Ok(())
}

/// Run the benchmark and return JSON.
pub fn run_benchmark_json(model_path: &Path, budget: usize) -> Result<String> {
    Ok(run_benchmark_structured(model_path, budget)?.to_json())
}

/// Run the benchmark and return a Markdown table.
pub fn run_benchmark_markdown(model_path: &Path, budget: usize) -> Result<String> {
    Ok(run_benchmark_structured(model_path, budget)?.to_markdown())
}

/// Quantization comparison results for the benchmark report
#[derive(Debug, Clone)]
pub struct QuantComparison {
    pub bit_width: u32,
    pub group_size: usize,
    pub alpha: f32,
    pub mse: f64,
    pub snr_db: f64,
    pub compression_ratio: f64,
    pub matvec_us: f64,
    pub memory_bytes: usize,
}

/// Run AWQ quantization benchmark comparing different bit widths
/// Uses synthetic weights for measurement (no model file needed)
pub fn benchmark_quantization_levels(d_out: usize, d_in: usize) -> Vec<QuantComparison> {
    use crate::inference::awq::{
        measure_quantization_error, quantize_awq, ActivationStats, AwqConfig,
    };

    let mut results = Vec::new();

    // Generate deterministic synthetic weights
    let mut weights = vec![0.0f32; d_out * d_in];
    let mut state = 42u64;
    for w in weights.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *w = ((state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.5;
    }

    // Generate synthetic activation stats
    let mut stats = ActivationStats::new(d_in);
    let mut act = vec![0.0f32; d_in];
    for (i, a) in act.iter_mut().enumerate() {
        // Power-law distribution: few channels have large activations
        *a = (1.0 + i as f32).powf(-0.5) * 10.0;
    }
    stats.update(&act, d_in);

    for &bits in &[2u32, 3, 4, 8] {
        for &alpha in &[0.0f32, 0.5] {
            let config = AwqConfig {
                bits,
                group_size: 128,
                alpha,
                calibration_samples: 1,
                clip: true,
                clip_steps: 20,
            };

            if let Ok(qw) = quantize_awq(&weights, d_out, d_in, &stats, &config) {
                let err = measure_quantization_error(&weights, &qw);
                let input: Vec<f32> = (0..d_in).map(|i| (i as f32 * 0.01).sin()).collect();

                let start = std::time::Instant::now();
                let iterations = 10;
                for _ in 0..iterations {
                    let _ = qw.matvec(&input);
                }
                let elapsed = start.elapsed();

                results.push(QuantComparison {
                    bit_width: bits,
                    group_size: 128,
                    alpha,
                    mse: err.mse,
                    snr_db: err.snr_db,
                    compression_ratio: qw.compression_ratio(),
                    matvec_us: elapsed.as_micros() as f64 / iterations as f64,
                    memory_bytes: qw.size_bytes(),
                });
            }
        }
    }

    results
}

/// Generate markdown report comparing quantization levels
pub fn quantization_report_markdown(d_out: usize, d_in: usize) -> String {
    let results = benchmark_quantization_levels(d_out, d_in);
    let mut md = String::new();

    md.push_str("# AWQ Quantization Comparison Report\n\n");
    md.push_str(&format!(
        "Matrix size: {}×{} ({:.2} MB f32)\n\n",
        d_out,
        d_in,
        (d_out * d_in * 4) as f64 / (1024.0 * 1024.0)
    ));
    md.push_str("| Bits | Alpha | Compression | MSE | SNR (dB) | MatVec (µs) | Memory |\n");
    md.push_str("|-----:|------:|------------:|----:|---------:|------------:|-------:|\n");

    for r in &results {
        let alpha_str = if r.alpha < 0.01 {
            "RTN".to_string()
        } else {
            format!("{:.1}", r.alpha)
        };
        md.push_str(&format!(
            "| {} | {} | {:.1}x | {:.2e} | {:.1} | {:.0} | {:.2} KB |\n",
            r.bit_width,
            alpha_str,
            r.compression_ratio,
            r.mse,
            r.snr_db,
            r.matvec_us,
            r.memory_bytes as f64 / 1024.0,
        ));
    }

    md.push_str(
        "\n_RTN = Round-to-Nearest (no activation awareness), Alpha = AWQ scaling exponent_\n",
    );
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> BenchmarkResults {
        BenchmarkResults {
            model_path: "m \"q\".gguf".to_string(),
            architecture: "llama".to_string(),
            file_size_bytes: 2 * 1024 * 1024 * 1024,
            n_layers: 4,
            n_embd: 64,
            n_vocab: 100,
            memory_budget_bytes: 1024 * 1024 * 1024,
            resident_layers: 2,
            streamed_bytes_per_pass: 1024,
            load_ms: 10.0,
            prefill_tokens: 100,
            prefill_ms: 500.0,
            decode_tokens: 10,
            decode_ms: 1000.0,
        }
    }

    #[test]
    fn rates_come_from_measured_times() {
        let r = sample();
        assert!((r.prefill_tok_per_sec() - 200.0).abs() < 1e-9);
        assert!((r.decode_tok_per_sec() - 10.0).abs() < 1e-9);
        assert_eq!(rate(5, 0.0), 0.0);
    }

    #[test]
    fn json_is_valid_and_escaped() {
        let v: serde_json::Value = serde_json::from_str(&sample().to_json()).unwrap();
        assert_eq!(v["model"]["path"], "m \"q\".gguf");
        assert_eq!(v["decode"]["tokens"], 10);
        assert_eq!(v["resident_layers"], 2);
    }

    #[test]
    fn markdown_has_measured_rows() {
        let md = sample().to_markdown();
        assert!(md.contains("| Layers in RAM | 2 of 4 |"));
        assert!(md.contains("| Decode | 10.00 tok/s (10 tokens) |"));
    }

    #[test]
    fn test_benchmark_quantization_levels() {
        let results = benchmark_quantization_levels(64, 64);
        assert!(!results.is_empty());
        // Should have results for 2, 3, 4, 8 bits × 2 alpha values = 8
        assert_eq!(results.len(), 8);
        // Higher bits should have lower MSE
        let mse_4bit: f64 = results
            .iter()
            .filter(|r| r.bit_width == 4 && r.alpha < 0.01)
            .map(|r| r.mse)
            .next()
            .unwrap_or(0.0);
        let mse_8bit: f64 = results
            .iter()
            .filter(|r| r.bit_width == 8 && r.alpha < 0.01)
            .map(|r| r.mse)
            .next()
            .unwrap_or(0.0);
        assert!(mse_8bit <= mse_4bit, "8-bit should have <= MSE than 4-bit");
    }

    #[test]
    fn test_quantization_report_markdown() {
        let md = quantization_report_markdown(32, 32);
        assert!(md.contains("# AWQ Quantization Comparison Report"));
        assert!(md.contains("| Bits |"));
        assert!(md.contains("RTN"));
    }
}
