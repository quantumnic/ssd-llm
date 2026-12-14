# ssd-llm

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/redbasecap)

**Run GGUF language models on a Mac, including models bigger than your RAM.**

ssd-llm keeps as many transformer layers in memory as your budget allows and
streams the rest from SSD on every pass. It speaks the Ollama and OpenAI HTTP
APIs, so existing clients work against it.

Its output is checked against llama.cpp: for every supported architecture and
quantization format, the token probabilities match the reference to within
0.003 in log-probability (see [Correctness](#correctness)).

## What to expect

- **Models that fit in RAM** run on the CPU. On macOS, prompt processing is
  faster than llama.cpp's CPU backend (it uses Apple's Accelerate
  framework); token-by-token generation is still slower than llama.cpp's,
  roughly half its CPU speed or less (measured numbers in
  [BENCHMARKS.md](BENCHMARKS.md)). If your model fits in memory and you only
  want generation speed, llama.cpp is faster.
- **Models that do not fit in RAM** still run. Speed is then bounded by how
  fast the SSD can deliver the streamed layers: a dense model reads its
  streamed weights once per generated token, so a 40 GB model on a 16 GB Mac
  produces a fraction of a token per second. That is usable for batch jobs,
  not for chat.
- The GPU is not used for inference yet (see [Status](#status)).

## Install

### Prebuilt binaries

When a version is released, the [Releases page](https://github.com/quantumnic/ssd-llm/releases)
is meant to carry `ssd-llm-<version>-<target>.tar.gz` archives (binary, README,
LICENSE) plus a `.sha256` file each, for `aarch64-apple-darwin`,
`x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`. The release
workflow is in `.github/workflows/release.yml`; check the Releases page to see
whether a release has been published yet.

```bash
shasum -a 256 -c ssd-llm-<version>-<target>.tar.gz.sha256
tar -xzf ssd-llm-<version>-<target>.tar.gz
./ssd-llm-<version>-<target>/ssd-llm --version
```

The macOS binaries are **not code-signed or notarized**, so Gatekeeper blocks
a downloaded binary at first launch. Either remove the quarantine flag
(`xattr -d com.apple.quarantine ssd-llm`) or build from source, which produces
a binary that runs without any warning.

### Homebrew

There is no published tap. The repository carries a formula that builds the
tagged source with cargo; once a release tag exists and its `sha256` has been
filled in (see the comment in the file), install it from a checkout:

```bash
brew install --formula ./packaging/homebrew/ssd-llm.rb
```

### From source

You need [Rust](https://www.rust-lang.org/tools/install):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Then:

```bash
git clone https://github.com/quantumnic/ssd-llm.git
cd ssd-llm
cargo install --path .     # installs `ssd-llm` into ~/.cargo/bin
ssd-llm --help
```

## Quick start

```bash
# Download a model from Hugging Face
ssd-llm pull Qwen/Qwen2.5-0.5B-Instruct-GGUF:qwen2.5-0.5b-instruct-q4_k_m.gguf

# Ask one question, using the model's own chat template
ssd-llm run model.gguf --chat --prompt "What is the capital of France?"

# Plain text completion
ssd-llm run model.gguf --prompt "Once upon a time" --max-tokens 100

# Interactive chat
ssd-llm chat model.gguf --system "You are concise."

# Limit weights held in RAM to 8 GB; the remaining layers stream from SSD
ssd-llm run big-model.gguf --memory-budget 8G --prompt "Hello"

# Measure real speed on your machine
ssd-llm bench model.gguf

# Perplexity of a text file
ssd-llm perplexity model.gguf text.txt

# Model metadata
ssd-llm info model.gguf

# Apply a LoRA adapter (llama.cpp GGUF format) to run, chat or serve
ssd-llm run model.gguf --lora adapter.gguf --lora-scale 1.0 --prompt "Hello"

# A split model: pass the first part, the others are found next to it
ssd-llm run model-00001-of-00003.gguf --prompt "Hello"
```

Logs go to stderr; stdout carries only the generated text.

### Speculative decoding

A small draft model proposes several tokens and the large model checks them all
in a single pass, so its streamed weights are read once per batch of tokens
instead of once per token. Both models must share a vocabulary.

```bash
ssd-llm run big.gguf --draft-model small.gguf --draft-ahead 5 --prompt "..."
```

At `--temperature 0` the result is identical to running the large model alone.

### Grammar-constrained output

```bash
ssd-llm run model.gguf --prompt "Answer yes or no:" --grammar 'root ::= "yes" | "no"'
ssd-llm run model.gguf --prompt "..." --grammar-file schema.gbnf
```

## API server

```bash
ssd-llm serve model.gguf --memory-budget 8G --port 11434
```

| Endpoint | Notes |
|---|---|
| `POST /api/generate`, `POST /api/chat` | Ollama; NDJSON streaming by default; `options` (temperature, top_k, top_p, num_predict, stop, seed, repeat_penalty, ...) |
| `POST /api/embed`, `POST /api/embeddings` | Ollama embeddings |
| `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show` | Ollama model info |
| `POST /api/pull`, `POST /api/copy`, `DELETE /api/delete` | Ollama model management |
| `POST /v1/chat/completions` | OpenAI; SSE streaming, `stop`, `max_tokens`, `seed`, `tools`, `response_format` |
| `POST /v1/completions` | OpenAI text completion |
| `POST /v1/embeddings`, `GET /v1/models` | OpenAI |
| `GET /health`, `GET /metrics` | Status |

```bash
curl http://localhost:11434/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Hello!"}],
  "max_tokens": 50
}'
```

How the server behaves:

- The whole conversation is rendered with the chat template stored in the
  model file, the same way llama.cpp and Hugging Face do it.
- One model is loaded and generations run one at a time. Other endpoints
  (`/health`, `/api/tags`, ...) answer while a generation is running.
- A follow-up request that starts with the same tokens as the previous one
  (the next turn of a chat) reuses the work already done for that prefix.
- JSON mode and tool calls are best-effort: the model is prompted for them and
  its output is parsed afterwards; output is not constrained to a schema. Use
  `grammar` when you need a guarantee.

### Configuration file

`ssd-llm serve` reads `ssd-llm.toml` from the current directory, else
`~/.config/ssd-llm/ssd-llm.toml`; `$SSD_LLM_CONFIG` names a file explicitly.
`ssd-llm config --init` writes a template. For `serve`, these keys are used
and command-line flags override them:

```toml
[model]
path = "/Users/you/models/model.gguf"   # used when no model argument is given
memory_budget = "8G"

[server]
host = "127.0.0.1"
port = 11434
```

With that file in place, `ssd-llm serve` needs no arguments. Use an absolute
`path`: a relative one is resolved against the directory the server starts in.

Other keys (`[inference]`, `[paths]`, `draft_model`) are parsed and shown by
`ssd-llm config`, but `run`, `chat` and `serve` do not read them; sampling
settings come from command-line flags or from each API request.

## Run as a service

These files are provided in `packaging/`; nothing is installed for you.

- **macOS, launchd:** `packaging/launchd/com.ssd-llm.server.plist` is a user
  LaunchAgent that runs `ssd-llm serve <model> --port 11434`, logs to
  `~/Library/Logs/ssd-llm.log` and restarts after a crash. Edit the paths, then
  follow [packaging/launchd/README.md](packaging/launchd/README.md).
- **Linux, systemd:** `packaging/systemd/ssd-llm.service` is a user unit
  (`systemctl --user enable --now ssd-llm`; logs via `journalctl --user -u ssd-llm`).
  The install steps are at the top of the file.
- **Homebrew:** the formula in `packaging/homebrew/` defines a service, so
  `brew services start ssd-llm` runs `ssd-llm serve` with the model taken from
  the config file above (`~/.config/ssd-llm/ssd-llm.toml`).

The server has no authentication; keep `host` at `127.0.0.1` unless the
network is trusted.

## Supported models

| | |
|---|---|
| **Architectures** | `llama` (Llama 2/3, TinyLlama, SmolLM, Mistral-style), `qwen2`, `qwen3`, `gemma2` (Gemma 2), `phi3` (Phi-3.5, Phi-4-mini; context capped at 4096) |
| **Quantization** | F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4 |
| **Tokenizers** | SentencePiece and byte-level BPE (GPT-2, Llama 3, Qwen, SmolLM, GPT-4o pre-tokenizers) |
| **LoRA** | llama.cpp GGUF adapters (`--lora`, repeatable, with `--lora-scale`) on attention, feed-forward and output matrices; same result as llama.cpp's `--lora-scaled` |
| **Files** | Single GGUF files and split models from `llama-gguf-split` (`name-00001-of-0000N.gguf`; pass any part, the others are found next to it) |

Anything else is refused with an error message when the model is opened.
ssd-llm never runs a model it cannot evaluate exactly: unsupported
architectures, quantization formats (e.g. NVFP4), mixture-of-experts
models and files containing tensors the engine does not
apply all fail up front instead of producing wrong text.

## Correctness

`tests/reference.rs` compares ssd-llm with llama.cpp on a model checked into
the repository, on every run of `cargo test`:

- the tokenizer must produce the same token ids,
- log-probabilities of the most likely tokens must agree at every step,
- greedy generation must pick the same tokens.

The same test runs against any directory of models you point it at:

```bash
python3 scripts/dequantize_gguf.py model.gguf refs/model.f32.gguf   # exact F32 copy
python3 scripts/gen_reference.py refs/model.f32.gguf refs/model.ref.json
ln -s "$PWD/model.gguf" refs/model.gguf
SSD_LLM_TEST_MODELS=refs cargo test --release --test reference
```

This has been run for Llama 3.2 1B, TinyLlama 1.1B, SmolLM2 135M, Qwen2.5
0.5B, Qwen3 0.6B and the tinyllamas story models, covering every quantization
format listed above. The largest difference seen was 0.0011 in log-probability.
Gemma 2 2B IT, Phi-3.5-mini-instruct and Phi-4-mini-instruct (all Q4_K_M) are
verified the same way, with largest differences of 0.0028, 0.0001 and 0.0012.

The reference is produced from an F32 copy of each model with llama.cpp's
flash attention off and an F32 KV cache. llama.cpp's defaults trade a little
accuracy for speed, and comparing against those would hide real errors.

## How it works

1. The GGUF file is memory-mapped. Weights stay in their quantized form. When
   generating one token, NEON kernels multiply the common formats (Q4_0, Q5_0,
   Q8_0, Q4_K, Q5_K, Q6_K) without decoding rows to memory; other formats
   decode each row into a small per-thread buffer just before use. A prompt
   decodes small tiles of rows and multiplies each tile with all prompt
   tokens at once (Accelerate `cblas_sgemm` on macOS).
2. Layers are pinned in RAM from the first one onward until the memory budget
   is used up. The rest are streamed: the OS is asked to read a layer ahead of
   time and to drop it again once it has been applied.
3. A prompt is evaluated layer by layer for all of its tokens at once, so each
   streamed layer is read from SSD once per prompt rather than once per token.
4. Matrix products run on the performance cores (`SSD_LLM_THREADS` overrides
   the thread count).

## Status

Working and tested: everything described above.

In the source tree but **not connected to inference**: the Metal GPU kernels,
mixture-of-experts routing, the vision encoder, paged /
quantized / memory-mapped KV caches, sliding-window attention, tensor
parallelism and continuous batching. They have unit tests of their own but the
engine does not call them, so the command-line flags that used to announce
them have been removed.

Not supported yet: Gemma 3 (implemented, but one test prompt differs from
llama.cpp by more than the tolerance, so it stays refused) and
mixture-of-experts models.

Next steps, in order: faster quantized kernels and a GPU path, Gemma 3,
mixture-of-experts models (the case where streaming from SSD pays off most,
because only a few experts are read per token).

## Prior art

- **llama.cpp** — the reference implementation this project is tested against
- **FlexGen** — SSD offloading for throughput-oriented inference
- **PowerInfer** — sparsity-based selective loading
- **LLM in a Flash** (Apple) — flash memory optimization for LLM inference
- **FlexInfer** — offloading with computation/I-O overlap

## Requirements

- macOS 13+ on Apple Silicon (Linux builds and passes the test suite, CPU only)
- A recent stable Rust toolchain
- A GGUF model file (from [Hugging Face](https://huggingface.co/models?library=gguf))

## License

MIT
