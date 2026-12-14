//! Reference tests: tokenization, logits and greedy decoding must match
//! llama.cpp.
//!
//! `tests/fixtures/models/stories260K.gguf` (a 1 MB Llama-architecture model
//! from the tinyllamas collection) and its reference output are committed, so
//! this runs everywhere. To check real models too, point `SSD_LLM_TEST_MODELS`
//! at a directory of `NAME.gguf` + `NAME.ref.json` pairs produced by
//! `scripts/gen_reference.py`. A `NAME.lora.gguf` next to `NAME.gguf` is
//! applied as a LoRA adapter (scale 1), for references generated with
//! `gen_reference.py --lora`.

use serde::Deserialize;
use ssd_llm::inference::engine::{Engine, Output};
use ssd_llm::inference::lora::LoraAdapter;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Reference {
    generator: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    /// Per generated position: `[token id, log-probability]`, best first
    top_logprobs: Vec<Vec<(u32, f64)>>,
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    let lse = max + sum.ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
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

/// Check one model against its reference. `tol` is the allowed absolute error
/// in log-probability of the reference's top tokens.
fn check_model(model: &Path, reference: &Path, tol: f64) -> Result<(), String> {
    check_model_lora(model, &[], 1.0, reference, tol)
}

/// `check_model` with LoRA adapters applied at `scale`.
fn check_model_lora(
    model: &Path,
    loras: &[PathBuf],
    scale: f32,
    reference: &Path,
    tol: f64,
) -> Result<(), String> {
    let mut name = model.file_name().unwrap().to_string_lossy().into_owned();
    for l in loras {
        name += &format!(" + {}", l.file_name().unwrap().to_string_lossy());
    }
    let refs: Reference =
        serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
    let adapters: Vec<LoraAdapter> = loras
        .iter()
        .map(|l| LoraAdapter::load(l, scale).unwrap())
        .collect();
    let engine = Engine::open_with_lora(model, usize::MAX, &adapters)
        .unwrap_or_else(|e| panic!("{}: cannot open: {:#}", name, e));
    let n_vocab = engine.params().n_vocab;
    let mut worst = 0.0f64;
    let mut worst_at = String::new();
    // Largest disagreement between token-by-token and batched evaluation
    let mut worst_paths = 0.0f64;

    for case in &refs.cases {
        // 1. Tokenization
        let tokens = engine.tokenizer().encode(&case.prompt);
        assert_eq!(
            tokens, case.prompt_tokens,
            "{}: tokenization of {:?} differs from {}",
            name, case.prompt, refs.generator
        );

        // 2. Teacher-forced logits over prompt + reference continuation, in
        //    one batched pass.
        let mut all = case.prompt_tokens.clone();
        all.extend_from_slice(&case.generated_tokens);
        let mut session = engine.new_session();
        let logits = engine
            .eval(&mut session, &all, Output::AllLogits)
            .unwrap_or_else(|e| panic!("{}: eval failed: {:#}", name, e));
        assert_eq!(logits.len(), all.len() * n_vocab);

        for (i, top) in case.top_logprobs.iter().enumerate() {
            // No reference probabilities for this step (the token was part
            // of a multi-byte character).
            if top.is_empty() {
                continue;
            }
            // Logits at the position that predicts generated token i
            let pos = case.prompt_tokens.len() - 1 + i;
            let lp = log_softmax(&logits[pos * n_vocab..(pos + 1) * n_vocab]);
            for &(id, ref_lp) in top {
                // Only compare tokens with non-negligible probability; the
                // tail is dominated by quantization noise.
                if ref_lp < -6.0 {
                    continue;
                }
                let err = (lp[id as usize] - ref_lp).abs();
                if err > worst {
                    worst = err;
                    worst_at = format!(
                        "prompt {:?} step {} token {}: logprob {:.4}, reference {:.4}",
                        case.prompt, i, id, lp[id as usize], ref_lp
                    );
                }
            }
            // Greedy choice must agree unless the reference itself is a near-tie.
            let ours = argmax(&logits[pos * n_vocab..(pos + 1) * n_vocab]);
            let margin = if top.len() > 1 {
                top[0].1 - top[1].1
            } else {
                1.0
            };
            if margin > 2.0 * tol {
                assert_eq!(
                    ours,
                    case.generated_tokens[i],
                    "{}: prompt {:?} step {}: greedy token differs (ours: logprob {:.4}; reference top: {:?}; our logprobs for those: {:?})",
                    name,
                    case.prompt,
                    i,
                    lp[ours as usize],
                    top,
                    top.iter().map(|&(id, _)| lp[id as usize]).collect::<Vec<_>>()
                );
            }
        }

        // 3. Incremental decoding (KV cache, one token at a time) uses
        //    different kernels and a different summation order than the
        //    batched pass, so it is held to the same standard on its own: its
        //    log-probabilities must match the reference within `tol`.
        let mut session = engine.new_session();
        let mut step = engine
            .eval(&mut session, &case.prompt_tokens, Output::LastLogits)
            .unwrap();
        for (i, &tok) in case.generated_tokens.iter().enumerate().take(8) {
            let pos = case.prompt_tokens.len() - 1 + i;
            let lp_step = log_softmax(&step);
            let lp_batch = log_softmax(&logits[pos * n_vocab..(pos + 1) * n_vocab]);
            if let Some(top) = case.top_logprobs.get(i) {
                for &(id, ref_lp) in top {
                    if ref_lp < -6.0 {
                        continue;
                    }
                    let err = (lp_step[id as usize] - ref_lp).abs();
                    if err > worst {
                        worst = err;
                        worst_at = format!(
                            "prompt {:?} step {} token {} (token-by-token): logprob {:.4}, reference {:.4}",
                            case.prompt, i, id, lp_step[id as usize], ref_lp
                        );
                    }
                }
            }
            // The two paths may differ from each other by float rounding
            // that some models amplify, but never by more than both being
            // within `tol` of the reference allows.
            let max_diff = lp_step
                .iter()
                .zip(lp_batch.iter())
                .filter(|(a, _)| **a > -6.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            worst_paths = worst_paths.max(max_diff);
            assert!(
                max_diff < 2.0 * tol,
                "{}: token-by-token and batched log-probabilities differ by {} at step {}",
                name,
                max_diff,
                i
            );
            step = engine
                .eval(&mut session, &[tok], Output::LastLogits)
                .unwrap();
        }
    }
    println!(
        "{}: worst logprob error {:.5} (tolerance {}); token-by-token vs batched {:.5}",
        name, worst, tol, worst_paths
    );
    if worst <= tol {
        Ok(())
    } else {
        Err(format!("{}: {}", name, worst_at))
    }
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models")
}

#[test]
fn stories260k_matches_llama_cpp() {
    let dir = fixtures();
    // The reference is generated with llama.cpp at full precision (f32 KV
    // cache, flash attention off); its defaults use half precision in
    // attention and differ from exact f32 math by up to ~2e-2.
    check_model(
        &dir.join("stories260K.gguf"),
        &dir.join("stories260K.ref.json"),
        1e-3,
    )
    .unwrap();
}

/// LoRA adapters must change the output exactly as llama.cpp's
/// `--lora-scaled` does. Adapter `a` (all attention/FFN matrices and the
/// output head, mixed ranks, alpha 12) and `b` (alpha 0, a few FFN matrices)
/// come from `scripts/make_lora_adapter.py`.
#[test]
fn stories260k_lora_matches_llama_cpp() {
    let dir = fixtures();
    check_model_lora(
        &dir.join("stories260K.gguf"),
        &[dir.join("stories260K-lora-a.gguf")],
        1.0,
        &dir.join("stories260K-lora-a.ref.json"),
        1e-3,
    )
    .unwrap();
}

#[test]
fn stories260k_two_scaled_loras_match_llama_cpp() {
    let dir = fixtures();
    check_model_lora(
        &dir.join("stories260K.gguf"),
        &[
            dir.join("stories260K-lora-a.gguf"),
            dir.join("stories260K-lora-b.gguf"),
        ],
        0.5,
        &dir.join("stories260K-lora-ab.ref.json"),
        1e-3,
    )
    .unwrap();
}

/// Guards against both sides silently ignoring the adapter.
#[test]
fn lora_changes_the_output() {
    let dir = fixtures();
    let model = dir.join("stories260K.gguf");
    let base = Engine::open(&model, usize::MAX).unwrap();
    let adapter = LoraAdapter::load(&dir.join("stories260K-lora-a.gguf"), 1.0).unwrap();
    let lora = Engine::open_with_lora(&model, usize::MAX, &[adapter]).unwrap();
    let tokens = base.tokenizer().encode("Once upon a time");
    let a = base
        .eval(&mut base.new_session(), &tokens, Output::LastLogits)
        .unwrap();
    let b = lora
        .eval(&mut lora.new_session(), &tokens, Output::LastLogits)
        .unwrap();
    let diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(diff > 0.5, "adapter barely changes the logits ({})", diff);

    // In the two-adapter reference, adapter b (alpha 0) must matter on its
    // own, or matching it would not test b at all.
    let load_at = |f: &str| LoraAdapter::load(&dir.join(f), 0.5).unwrap();
    let only_a =
        Engine::open_with_lora(&model, usize::MAX, &[load_at("stories260K-lora-a.gguf")]).unwrap();
    let both = Engine::open_with_lora(
        &model,
        usize::MAX,
        &[
            load_at("stories260K-lora-a.gguf"),
            load_at("stories260K-lora-b.gguf"),
        ],
    )
    .unwrap();
    let la = only_a
        .eval(&mut only_a.new_session(), &tokens, Output::AllLogits)
        .unwrap();
    let lb = both
        .eval(&mut both.new_session(), &tokens, Output::AllLogits)
        .unwrap();
    let n_vocab = base.params().n_vocab;
    let mut diff_b = 0.0f64;
    for (ca, cb) in la.chunks(n_vocab).zip(lb.chunks(n_vocab)) {
        for (x, y) in log_softmax(ca).iter().zip(log_softmax(cb).iter()) {
            diff_b = diff_b.max((x - y).abs());
        }
    }
    assert!(diff_b > 0.05, "adapter b barely matters ({})", diff_b);

    // The llama.cpp references with and without the adapter differ too.
    let load = |f: &str| -> Reference {
        serde_json::from_str(&std::fs::read_to_string(dir.join(f)).unwrap()).unwrap()
    };
    let (r0, r1) = (
        load("stories260K.ref.json"),
        load("stories260K-lora-a.ref.json"),
    );
    assert!(r0
        .cases
        .iter()
        .zip(r1.cases.iter())
        .any(|(x, y)| x.generated_tokens != y.generated_tokens));
}

#[test]
fn invalid_lora_adapters_are_refused() {
    let dir = fixtures();
    // A model is not an adapter.
    let e = LoraAdapter::load(&dir.join("stories260K.gguf"), 1.0)
        .err()
        .expect("model accepted as adapter");
    assert!(format!("{:#}", e).contains("general.type"), "{:#}", e);

    // Adapters that do not fit the base model.
    let model = dir.join("stories260K.gguf");
    for (file, msg) in [
        ("bad-lora-shape.gguf", "has incorrect shape"),
        ("bad-lora-missing.gguf", "does not exist in the base model"),
        ("bad-lora-embd.gguf", "token_embd.weight are not supported"),
        (
            "bad-lora-arch.gguf",
            "is for architecture 'qwen2', the model is 'llama'",
        ),
    ] {
        let adapter = LoraAdapter::load(&dir.join(file), 1.0).unwrap();
        let e = Engine::open_with_lora(&model, usize::MAX, &[adapter])
            .err()
            .unwrap_or_else(|| panic!("{} accepted", file));
        assert!(format!("{:#}", e).contains(msg), "{}: {:#}", file, e);
    }
}

#[test]
fn session_prefix_can_be_truncated_and_reused() {
    let engine = Engine::open(&fixtures().join("stories260K.gguf"), usize::MAX).unwrap();
    let tokens = engine
        .tokenizer()
        .encode("Once upon a time there was a cat");
    let mut a = engine.new_session();
    let full = engine.eval(&mut a, &tokens, Output::LastLogits).unwrap();

    // Evaluate, roll back three tokens, evaluate them again.
    let mut b = engine.new_session();
    engine.eval(&mut b, &tokens, Output::None).unwrap();
    engine.truncate(&mut b, tokens.len() - 3);
    assert_eq!(b.n_past(), tokens.len() - 3);
    let again = engine
        .eval(&mut b, &tokens[tokens.len() - 3..], Output::LastLogits)
        .unwrap();
    for (x, y) in full.iter().zip(again.iter()) {
        assert!((x - y).abs() < 1e-4);
    }
}

#[test]
fn streaming_budget_gives_same_logits() {
    // A tiny memory budget forces the page-in/page-out path for every layer;
    // results must not depend on it.
    let path = fixtures().join("stories260K.gguf");
    let resident = Engine::open(&path, usize::MAX).unwrap();
    let streamed = Engine::open(&path, 0).unwrap();
    assert_eq!(streamed.resident_layers(), 0);
    assert!(streamed.streamed_bytes_per_pass() > 0);
    let tokens = resident.tokenizer().encode("Once upon a time");
    let a = resident
        .eval(&mut resident.new_session(), &tokens, Output::LastLogits)
        .unwrap();
    let b = streamed
        .eval(&mut streamed.new_session(), &tokens, Output::LastLogits)
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn context_overflow_is_an_error() {
    let engine = Engine::open(&fixtures().join("stories260K.gguf"), usize::MAX).unwrap();
    let n_ctx = engine.params().n_ctx;
    let tokens = vec![1u32; n_ctx + 1];
    assert!(engine
        .eval(&mut engine.new_session(), &tokens, Output::None)
        .is_err());
}

/// Runs against every `NAME.gguf` + `NAME.ref.json` pair in
/// `$SSD_LLM_TEST_MODELS`. Does nothing when the variable is unset.
#[test]
fn local_models_match_llama_cpp() {
    let Ok(dir) = std::env::var("SSD_LLM_TEST_MODELS") else {
        eprintln!("SSD_LLM_TEST_MODELS not set; skipping local model checks");
        return;
    };
    let only = std::env::var("SSD_LLM_TEST_ONLY").ok();
    let mut checked = 0;
    let mut failures = Vec::new();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    entries.sort();
    for model in entries {
        let reference = model.with_extension("ref.json");
        if !reference.exists() {
            continue;
        }
        if let Some(only) = &only {
            if !model.to_string_lossy().contains(only.as_str()) {
                continue;
            }
        }
        // References must come from an F32 expansion of the model (see
        // scripts/dequantize_gguf.py): llama.cpp quantizes activations to 8
        // bits when multiplying by quantized weights, so its output on the
        // quantized file itself is off by up to ~0.4 in log-probability.
        let tol = 5e-3;
        let lora = model.with_extension("lora.gguf");
        let loras: Vec<PathBuf> = if lora.exists() { vec![lora] } else { vec![] };
        // Keep going after a failure so one run reports every model.
        match std::panic::catch_unwind(|| check_model_lora(&model, &loras, 1.0, &reference, tol)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => failures.push(e),
            Err(_) => failures.push(format!("{}: assertion failed (see above)", model.display())),
        }
        checked += 1;
    }
    assert!(checked > 0, "no model/reference pairs found in {}", dir);
    assert!(failures.is_empty(), "{:#?}", failures);
}

/// Greedy speculative decoding must produce exactly the target model's own
/// greedy output, whatever the draft proposes.
#[test]
fn speculative_greedy_matches_plain_greedy() {
    use ssd_llm::inference::speculative::{generate_speculative, SpeculativeConfig};
    use ssd_llm::inference::transformer::{generate, InferenceConfig};

    let model = fixtures().join("stories260K.gguf");
    let engine = Engine::open(&model, usize::MAX).unwrap();
    let draft = Engine::open(&model, usize::MAX).unwrap();
    for max_tokens in [1usize, 7, 40] {
        let plain = generate(
            &engine,
            "Once upon a time",
            &InferenceConfig {
                temperature: 0.0,
                max_tokens,
                ..Default::default()
            },
        )
        .unwrap();
        for (draft_ahead, adaptive) in [(1, false), (4, false), (5, true)] {
            let spec = generate_speculative(
                &engine,
                &draft,
                "Once upon a time",
                &SpeculativeConfig {
                    temperature: 0.0,
                    top_k: 40,
                    top_p: 1.0,
                    max_tokens,
                    draft_ahead,
                    adaptive,
                },
            )
            .unwrap();
            assert_eq!(
                spec.text, plain.text,
                "max_tokens {} draft_ahead {}",
                max_tokens, draft_ahead
            );
            assert_eq!(spec.token_count, plain.token_count);
            // An identical draft is always right.
            assert_eq!(spec.draft_tokens_accepted, spec.draft_tokens_total);
        }
    }
}
