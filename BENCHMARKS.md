# Benchmarks

Every number here was measured; nothing is estimated. Reproduce with
`ssd-llm bench <model.gguf>` and `llama-bench -m <model.gguf> -ngl 0 -p 128 -n 32`.

## Test environment

| | |
|---|---|
| Machine | Apple M3 Max, 12 performance cores, 64 GB |
| macOS | 26.5.2 |
| ssd-llm | CPU only (revision noted per table) |
| llama.cpp | build 10809, CPU only (`-ngl 0`) |
| Workload | 128-token prompt, 32 generated tokens |

## Model fits in RAM

Tokens per second, higher is better.

### Current revision

Generation uses fused NEON decode + dot kernels and prompts use a tiled
multiply through Accelerate's `cblas_sgemm` (`src/model/qdot.rs`).

The machine was not idle for this run: other work kept the load average
around 16 on 16 cores. ssd-llm and llama.cpp were measured back to back under
that same load (ssd-llm: median of 3 `ssd-llm bench` runs; llama.cpp:
`llama-bench -r 3`), so compare the two columns with each other, not with the
idle-machine table below.

| Model | ssd-llm prompt | llama.cpp prompt | ssd-llm decode | llama.cpp decode |
|---|---|---|---|---|
| Qwen2.5 0.5B Q4_K_M (0.46 GB) | 899 | 620 | 59 | 82 |
| TinyLlama 1.1B Q4_K_M (0.62 GB) | 542 | 292 | 40 | 88 |
| Llama 3.2 1B Q4_K_M (0.75 GB) | 580 | 332 | 45 | 70 |

Larger models at the same revision, ssd-llm only:

| Model | prompt | decode |
|---|---|---|
| Gemma 2 2B Q4_K_M (1.59 GB) | 90 | 23 |
| Phi-3.5-mini Q4_K_M (2.23 GB) | 92 | 17 |

Prompt processing is now 1.5-1.9x faster than llama.cpp's CPU backend in
this comparison. Generation is still 1.4-2.2x slower: llama.cpp quantizes
activations to 8 bits and uses integer dot products, while ssd-llm keeps
activations in f32 so that its output stays within float rounding of the
exact result. Compared with the previous revision of ssd-llm, prompts are
about 4x faster and generation 1.3-1.7x faster (measured by alternating the
two binaries under the same load).

### Previous revision, idle machine

| Model | ssd-llm prompt | llama.cpp prompt | ssd-llm decode | llama.cpp decode |
|---|---|---|---|---|
| Qwen2.5 0.5B Q4_K_M (0.46 GB) | 352 | 793 | 48 | 206 |
| TinyLlama 1.1B Q4_K_M (0.62 GB) | 161 | 427 | 37 | 112 |
| Llama 3.2 1B Q4_K_M (0.75 GB) | 149 | 425 | 34 | 129 |

At that revision every weight row was decoded to f32 before its dot
product, which made ssd-llm 2-3x slower than llama.cpp on prompt processing
and 3-4x slower on decoding, both on CPU. With the GPU enabled, llama.cpp
decodes Llama 3.2 1B at about 285 tok/s on this machine; ssd-llm has no GPU
path yet.

## Model does not fit in the budget

Llama 3.2 1B Q4_K_M with `--memory-budget 200M` (no layer pinned, 0.54 GB of
weights streamed per pass), current revision, same loaded machine as above:

| | Prompt | Decode |
|---|---|---|
| All layers in RAM | 580 tok/s | 45 tok/s |
| All layers streamed | 555 tok/s | 24 tok/s |

Read this with care: the file was already in the operating system's file
cache, so this measures the cost of the streaming code path, not of a cold
SSD. When a model is truly larger than RAM the SSD has to deliver the streamed
bytes on every pass, and the ceiling is

```
tokens per second  ≈  SSD read speed  /  bytes streamed per pass
```

For example, 30 GB of streamed weights on a 5 GB/s SSD gives at most about
0.17 tok/s when decoding token by token. Prompt processing and speculative
decoding evaluate many tokens per pass, so they are far less affected.

No larger-than-RAM run has been measured on this hardware yet (it has 64 GB).
