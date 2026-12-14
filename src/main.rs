// v1.0 — Production-ready ssd-llm
// Many public API items are defined but not yet wired into all code paths
// (e.g., GPU dispatch, advanced attention strategies, streaming generators).
// These will be connected as features mature.
#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]

use ssd_llm::{api, benchmark, config, inference, model, pull};

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;
use tracing::info;

#[derive(Parser)]
#[command(
    name = "ssd-llm",
    version,
    about = "Run GGUF language models, streaming the weights that do not fit in RAM from SSD"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run inference on a GGUF model
    Run {
        /// Path to GGUF model file
        model: PathBuf,

        /// RAM to spend on model weights, e.g. "8G", "512M"; layers beyond it are streamed from SSD
        #[arg(long, default_value = "8G")]
        memory_budget: String,

        /// Prompt text
        #[arg(long)]
        prompt: String,

        /// Maximum tokens to generate
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,

        /// Temperature for sampling
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,

        /// Top-K sampling
        #[arg(long, default_value_t = 40)]
        top_k: usize,

        /// Top-P (nucleus) sampling
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,

        /// Path to draft model for speculative decoding (smaller GGUF)
        #[arg(long)]
        draft_model: Option<PathBuf>,

        /// Number of tokens to draft per speculation step
        #[arg(long, default_value_t = 5)]
        draft_ahead: usize,

        /// Enable adaptive draft length (adjusts K based on acceptance rate)
        #[arg(long, default_value_t = false)]
        adaptive_draft: bool,

        /// Random seed (omit for a different result each run)
        #[arg(long)]
        seed: Option<u64>,
        /// Repetition penalty (1.0 = off)
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        /// Stop generating when this text appears — can be given multiple times
        #[arg(long = "stop")]
        stop: Vec<String>,
        /// Treat the prompt as a chat message and apply the model's chat template
        #[arg(long, default_value_t = false)]
        chat: bool,
        /// System prompt (only with --chat)
        #[arg(long)]
        system: Option<String>,
        /// GBNF grammar string for constrained generation
        #[arg(long)]
        grammar: Option<String>,

        /// Path to GBNF grammar file for constrained generation
        #[arg(long)]
        grammar_file: Option<PathBuf>,

        /// LoRA adapter GGUF to apply (llama.cpp format) — can be given multiple times
        #[arg(long = "lora")]
        lora: Vec<PathBuf>,

        /// Scale for every --lora adapter
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
    },
    /// Show model info from GGUF file
    Info {
        /// Path to GGUF model file
        model: PathBuf,
    },
    /// Measure real prompt-processing and decode speed
    Bench {
        /// Path to GGUF model file
        model: PathBuf,

        /// RAM to spend on model weights, e.g. "8G", "512M"
        #[arg(long, default_value = "8G")]
        memory_budget: String,

        /// Output results as JSON (for CI/CD integration)
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Start the Ollama- and OpenAI-compatible API server
    Serve {
        /// Path to GGUF model file (default: `path` under [model] in ssd-llm.toml)
        model: Option<PathBuf>,

        /// RAM to spend on model weights, e.g. "8G", "512M"; layers beyond it are streamed from SSD
        /// (default: ssd-llm.toml, else 8G)
        #[arg(long)]
        memory_budget: Option<String>,

        /// Host to bind to (default: ssd-llm.toml, else 127.0.0.1)
        #[arg(long)]
        host: Option<String>,

        /// Port to listen on (default: ssd-llm.toml, else 11434)
        #[arg(long)]
        port: Option<u16>,

        /// LoRA adapter GGUF to apply (llama.cpp format) — can be given multiple times
        #[arg(long = "lora")]
        lora: Vec<PathBuf>,

        /// Scale for every --lora adapter
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
    },
    /// Download a GGUF model from Hugging Face
    Pull {
        /// Model specifier: user/repo:file.gguf, user/repo, or HF URL
        model: String,

        /// Output directory for downloaded models
        #[arg(long)]
        output: Option<PathBuf>,

        /// Force re-download even if file exists
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// List locally downloaded models
    Models {
        /// Directory to scan (defaults to models/ or $SSD_LLM_MODEL_DIR)
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Interactive multi-turn chat with a model
    Chat {
        /// Path to GGUF model file
        model: PathBuf,

        /// RAM to spend on model weights, e.g. "8G", "512M"; layers beyond it are streamed from SSD
        #[arg(long, default_value = "8G")]
        memory_budget: String,

        /// System prompt to prepend to conversation
        #[arg(long)]
        system: Option<String>,

        /// Temperature for sampling
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,

        /// Top-K sampling
        #[arg(long, default_value_t = 40)]
        top_k: usize,

        /// Top-P (nucleus) sampling
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,

        /// Maximum tokens per response
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,

        /// Force a built-in chat format instead of the model's own template
        /// (chatml, llama2, llama3, mistral, gemma, phi3, raw)
        #[arg(long)]
        template: Option<String>,

        /// Repetition penalty
        #[arg(long, default_value_t = 1.1)]
        repetition_penalty: f32,

        /// LoRA adapter GGUF to apply (llama.cpp format) — can be given multiple times
        #[arg(long = "lora")]
        lora: Vec<PathBuf>,

        /// Scale for every --lora adapter
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
    },
    /// Evaluate perplexity on a text file (measure model quality)
    Perplexity {
        /// Path to GGUF model file
        model: PathBuf,

        /// Path to text file to evaluate
        file: PathBuf,

        /// RAM to spend on model weights, e.g. "8G", "512M"; layers beyond it are streamed from SSD
        #[arg(long, default_value = "8G")]
        memory_budget: String,

        /// Context window size (0 = use model's n_ctx)
        #[arg(long, default_value_t = 0)]
        context_size: usize,

        /// Stride for sliding window (0 = context_size / 2)
        #[arg(long, default_value_t = 0)]
        stride: usize,

        /// Show per-chunk perplexity values
        #[arg(long, default_value_t = false)]
        verbose: bool,

        /// Output results as JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Generate or show configuration
    Config {
        /// Generate a default config file
        #[arg(long, default_value_t = false)]
        init: bool,
    },
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.1} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{} bytes", bytes)
    }
}

fn parse_memory_budget(s: &str) -> Result<usize> {
    let t = s.trim().to_uppercase();
    let t = t.strip_suffix("IB").or(t.strip_suffix('B')).unwrap_or(&t);
    let (num, mult) = match t.chars().last() {
        Some('T') => (&t[..t.len() - 1], 1u64 << 40),
        Some('G') => (&t[..t.len() - 1], 1u64 << 30),
        Some('M') => (&t[..t.len() - 1], 1u64 << 20),
        Some('K') => (&t[..t.len() - 1], 1u64 << 10),
        _ => (t, 1),
    };
    let value: f64 = num
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid memory budget '{}' (examples: 8G, 512M)", s))?;
    if !value.is_finite() || value < 0.0 {
        anyhow::bail!("invalid memory budget '{}'", s);
    }
    Ok((value * mult as f64) as usize)
}

/// Load a model for inference and say how it was placed in memory.
fn open_engine(model: &std::path::Path, budget: usize) -> Result<inference::engine::Engine> {
    open_engine_lora(model, budget, &[], 1.0)
}

/// `open_engine` with LoRA adapters applied at `lora_scale`.
fn open_engine_lora(
    model: &std::path::Path,
    budget: usize,
    lora: &[PathBuf],
    lora_scale: f32,
) -> Result<inference::engine::Engine> {
    let t = Instant::now();
    let adapters = lora
        .iter()
        .map(|p| inference::lora::LoraAdapter::load(p, lora_scale))
        .collect::<Result<Vec<_>>>()?;
    let engine = inference::engine::Engine::open_with_lora(model, budget, &adapters)?;
    let p = engine.params();
    eprintln!(
        "Model: {} — {} ({} layers, {} embd, ctx {}), {} — loaded in {:.1}s",
        model.display(),
        p.arch,
        p.n_layer,
        p.n_embd,
        p.n_ctx,
        format_bytes(engine.gguf().file_size),
        t.elapsed().as_secs_f64()
    );
    for a in &adapters {
        eprintln!(
            "LoRA: {} ({} matrices, alpha {}, scale {})",
            a.path.display(),
            a.weights.len(),
            a.alpha,
            a.scale
        );
    }
    if engine.resident_layers() < p.n_layer {
        eprintln!(
            "Memory: {} of {} layers in RAM; {} streamed from SSD on every pass",
            engine.resident_layers(),
            p.n_layer,
            format_bytes(engine.streamed_bytes_per_pass() as u64)
        );
    }
    Ok(engine)
}

fn model_name(model: &std::path::Path) -> String {
    model
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string())
}

fn main() -> Result<()> {
    // Logs go to stderr so stdout carries only the model's output.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();

    match cli.command {
        Commands::Info { model } => {
            let gguf = model::gguf::GgufFile::open(&model)?;
            println!("=== GGUF Model Info ===");
            println!("Magic: GGUF v{}", gguf.header.version);
            println!("Architecture: {}", gguf.architecture());
            println!("Tensors: {}", gguf.header.tensor_count);
            println!("Metadata entries: {}", gguf.header.metadata_kv_count);
            println!(
                "File size: {:.2} GB",
                gguf.file_size as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            println!();

            println!("=== Architecture ===");
            println!("  Layers: {}", gguf.n_layers());
            println!("  Embedding dim: {}", gguf.n_embd());
            println!("  Attention heads: {}", gguf.n_head());
            println!("  KV heads: {}", gguf.n_head_kv());
            println!("  Context length: {}", gguf.n_ctx());
            println!("  Vocab size: {}", gguf.vocab_size());
            println!();

            println!("=== Metadata ===");
            for (key, value) in &gguf.metadata {
                println!("  {}: {}", key, value);
            }
            println!();

            println!("=== Tensor Summary ===");
            let total_bytes: u64 = gguf.tensors.iter().map(|t| t.size_bytes).sum();
            println!("  Total tensors: {}", gguf.tensors.len());
            println!(
                "  Total tensor data: {:.2} GB",
                total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );

            if gguf.tensors.len() <= 20 {
                for t in &gguf.tensors {
                    println!(
                        "  {} — {:?} — {:.2} MB",
                        t.name,
                        t.dimensions,
                        t.size_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
            } else {
                for t in gguf.tensors.iter().take(10) {
                    println!(
                        "  {} — {:?} — {:.2} MB",
                        t.name,
                        t.dimensions,
                        t.size_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
                println!("  ... ({} more tensors)", gguf.tensors.len() - 10);
            }
        }

        Commands::Run {
            model,
            memory_budget,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            draft_model,
            draft_ahead,
            adaptive_draft,
            seed,
            repetition_penalty,
            stop,
            chat,
            system,
            grammar,
            grammar_file,
            lora,
            lora_scale,
        } => {
            use std::io::Write;

            // Load grammar from string or file
            let grammar_str = if let Some(gf) = grammar_file {
                std::fs::read_to_string(&gf).map_err(|e| {
                    anyhow::anyhow!("Failed to read grammar file {}: {}", gf.display(), e)
                })?
            } else {
                grammar.unwrap_or_default()
            };

            let budget = parse_memory_budget(&memory_budget)?;
            info!("Memory budget: {}", format_bytes(budget as u64));
            let engine = open_engine_lora(&model, budget, &lora, lora_scale)?;

            let mut config = inference::transformer::InferenceConfig {
                temperature,
                top_k,
                top_p,
                max_tokens,
                stop_sequences: stop,
                repetition_penalty,
                grammar: grammar_str,
                seed,
                ..Default::default()
            };

            let prompt = if chat {
                use api::openai::{ChatMessage, Role};
                let mut messages = Vec::new();
                if let Some(system) = system {
                    messages.push(ChatMessage {
                        role: Role::System,
                        content: system,
                    });
                }
                messages.push(ChatMessage {
                    role: Role::User,
                    content: prompt,
                });
                let rendered = inference::chat_template::apply_chat_template(
                    &engine,
                    &messages,
                    &model_name(&model),
                );
                config.stop_sequences.extend(rendered.stop_sequences);
                rendered.prompt
            } else {
                prompt
            };

            if let Some(draft_path) = draft_model {
                // Speculative decoding: a small model drafts, the main model
                // verifies each batch of drafts in one pass.
                let draft = open_engine(&draft_path, budget / 4)?;
                let spec_config = inference::speculative::SpeculativeConfig {
                    temperature,
                    top_k,
                    top_p,
                    max_tokens,
                    draft_ahead,
                    adaptive: adaptive_draft,
                };
                let start = Instant::now();
                let result = inference::speculative::generate_speculative(
                    &engine,
                    &draft,
                    &prompt,
                    &spec_config,
                )?;
                println!("{}", result.text);
                eprintln!(
                    "Prompt tokens: {} | Generated: {} | Time: {:.2}s | Speed: {:.2} tok/s",
                    result.prompt_tokens,
                    result.token_count,
                    start.elapsed().as_secs_f64(),
                    result.tokens_per_sec
                );
                eprintln!(
                    "Drafts accepted: {}/{} ({:.1}%) | Passes over the main model: {}",
                    result.draft_tokens_accepted,
                    result.draft_tokens_total,
                    result.acceptance_rate * 100.0,
                    result.target_forward_passes,
                );
            } else {
                let mut session = engine.new_session();
                let mut gen = inference::transformer::generate_streaming(
                    &engine,
                    &mut session,
                    &prompt,
                    &config,
                )?;
                let mut out = std::io::stdout();
                while let Some(piece) = gen.next_token()? {
                    out.write_all(piece.as_bytes())?;
                    out.flush()?;
                }
                println!();
                let decode = gen.decode_secs();
                eprintln!(
                    "Prompt: {} tokens in {:.2}s ({:.1} tok/s) | Generated: {} tokens in {:.2}s ({:.2} tok/s) | Stopped: {}",
                    gen.prompt_tokens,
                    gen.prompt_secs,
                    if gen.prompt_secs > 0.0 {
                        gen.prompt_tokens as f64 / gen.prompt_secs
                    } else {
                        0.0
                    },
                    gen.generated(),
                    decode,
                    if decode > 0.0 {
                        gen.generated() as f64 / decode
                    } else {
                        0.0
                    },
                    gen.finish_reason().as_str(),
                );
            }
        }

        Commands::Bench {
            model,
            memory_budget,
            json,
        } => {
            let budget = parse_memory_budget(&memory_budget)?;
            if json {
                let json_str = benchmark::run_benchmark_json(&model, budget)?;
                println!("{}", json_str);
            } else {
                benchmark::run_benchmark(&model, budget)?;
            }
        }

        Commands::Serve {
            model,
            memory_budget,
            host,
            port,
            lora,
            lora_scale,
        } => {
            let settings =
                config::Config::load()?.resolve_serve(model, memory_budget, host, port)?;
            let budget = parse_memory_budget(&settings.memory_budget)?;
            let server = api::server::ApiServer::new(api::server::ServerConfig {
                host: settings.host,
                port: settings.port,
                model_path: settings.model,
                memory_budget: budget,
                lora,
                lora_scale,
            });
            server.run()?;
        }

        Commands::Pull {
            model: spec,
            output,
            force,
        } => {
            let (repo, filename) = pull::parse_model_spec(&spec)?;
            let output_dir = output.unwrap_or_else(pull::default_model_dir);

            let filename = match filename {
                Some(f) => f,
                None => {
                    println!("🔍 Listing GGUF files in {}...", repo);
                    let files = pull::list_gguf_files(&repo)?;
                    if files.is_empty() {
                        anyhow::bail!("No GGUF files found in {}", repo);
                    }
                    println!("Available GGUF files:");
                    for (i, f) in files.iter().enumerate() {
                        println!("  [{}] {}", i + 1, f);
                    }
                    if files.len() == 1 {
                        files[0].clone()
                    } else {
                        anyhow::bail!(
                            "Multiple GGUF files found. Specify one: {}:<filename>",
                            repo
                        );
                    }
                }
            };

            pull::download_model(&repo, &filename, &output_dir, force)?;
        }

        Commands::Models { dir } => {
            let dir = dir.unwrap_or_else(pull::default_model_dir);
            let models = pull::list_local_models(&dir)?;
            if models.is_empty() {
                println!("No models found in {}", dir.display());
                println!("Download one with: ssd-llm pull <user/repo:file.gguf>");
            } else {
                println!("📦 Local models ({}):", dir.display());
                for (name, size) in &models {
                    println!(
                        "  {} ({:.2} GB)",
                        name,
                        *size as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
                println!("  Total: {} model(s)", models.len());
            }
        }

        Commands::Chat {
            model,
            memory_budget,
            system,
            temperature,
            top_k,
            top_p,
            max_tokens,
            template,
            repetition_penalty,
            lora,
            lora_scale,
        } => {
            use inference::chat_template::ChatTemplateFormat;

            let budget = parse_memory_budget(&memory_budget)?;
            let template = match template.as_deref().map(str::to_lowercase).as_deref() {
                None | Some("auto") => None,
                Some("chatml") => Some(ChatTemplateFormat::ChatML),
                Some("llama2") => Some(ChatTemplateFormat::Llama2),
                Some("llama3") => Some(ChatTemplateFormat::Llama3),
                Some("mistral") => Some(ChatTemplateFormat::Mistral),
                Some("gemma") => Some(ChatTemplateFormat::Gemma),
                Some("phi3") => Some(ChatTemplateFormat::Phi3),
                Some("raw") => Some(ChatTemplateFormat::Raw),
                Some(other) => anyhow::bail!(
                    "unknown chat template '{}' (use chatml, llama2, llama3, mistral, gemma, phi3, raw or auto)",
                    other
                ),
            };
            let engine = open_engine_lora(&model, budget, &lora, lora_scale)?;
            let chat_config = inference::chat::ChatConfig {
                temperature,
                top_k,
                top_p,
                max_tokens,
                system_prompt: system,
                template,
                repetition_penalty,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
            };
            inference::chat::run_interactive(&engine, &model_name(&model), &chat_config)?;
        }

        Commands::Perplexity {
            model,
            file,
            memory_budget,
            context_size,
            stride,
            verbose,
            json,
        } => {
            let budget = parse_memory_budget(&memory_budget)?;
            let text = std::fs::read_to_string(&file)
                .map_err(|e| anyhow::anyhow!("Failed to read {}: {}", file.display(), e))?;

            if text.is_empty() {
                anyhow::bail!("Input file is empty: {}", file.display());
            }

            let engine = open_engine(&model, budget)?;
            eprintln!("Input: {} ({} bytes)", file.display(), text.len());

            let config = inference::perplexity::PerplexityConfig {
                context_size,
                stride,
                verbose,
            };
            let result = inference::perplexity::evaluate_perplexity(&engine, &text, &config)?;

            if json {
                println!("{}", result.to_json());
            } else {
                println!("=== Perplexity Results ===");
                println!("  Perplexity:       {:.4}", result.perplexity);
                println!("  Avg NLL:          {:.6}", result.nll);
                println!(
                    "  Tokens evaluated: {} / {}",
                    result.tokens_evaluated, result.total_tokens
                );
                println!("  Chunks:           {}", result.chunks);
                println!("  Time:             {:.2}s", result.elapsed_secs);
                println!("  Throughput:       {:.1} tok/s", result.tokens_per_sec);
            }
        }

        Commands::Config { init } => {
            if init {
                let path = std::path::PathBuf::from("ssd-llm.toml");
                if path.exists() {
                    println!("⚠ ssd-llm.toml already exists. Remove it first to regenerate.");
                } else {
                    std::fs::write(&path, config::Config::default_toml())?;
                    println!("✓ Generated ssd-llm.toml with default settings");
                }
            } else {
                match config::Config::load() {
                    Ok(cfg) => {
                        println!("=== ssd-llm Configuration ===");
                        println!("Model path: {:?}", cfg.model.path);
                        println!("Memory budget: {}", cfg.model.memory_budget);
                        println!("Server: {}:{}", cfg.server.host, cfg.server.port);
                        println!("Flash attention: {}", cfg.inference.flash_attention);
                        println!("KV quantization: {}", cfg.inference.kv_quantize);
                        println!("Swap quantization: {}", cfg.inference.swap_quantize);
                        println!("Adaptive memory: {}", cfg.inference.adaptive_memory);
                        println!("Sliding window: {}", cfg.inference.sliding_window);
                        println!("Model directory: {}", cfg.paths.model_dir.display());
                    }
                    Err(e) => {
                        println!("No config loaded (using defaults): {}", e);
                        println!("Run `ssd-llm config --init` to create one.");
                    }
                }
            }
        }
    }

    Ok(())
}
