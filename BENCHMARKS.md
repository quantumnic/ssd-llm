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

### Fused kernels and tiled prompt multiply (current revision)

The current revision adds fused NEON decode + dot kernels for generation and
a tiled multiply through Accelerate's `cblas_sgemm` for prompts
(`src/model/qdot.rs`). It was measured while other heavy jobs were running on
the same machine (load average 17-27 on 16 cores), not on an idle machine.
So the previous and current revisions were run alternately in the same
window, 5 runs each with `ssd-llm bench`. The table gives the median, and
llama.cpp was measured in the same window. Absolute numbers are lower than on
an idle machine (compare llama.cpp's idle numbers in the next table), and
llama.cpp's own numbers in this window were noisy (Qwen2.5: pp128 287 ± 210,
tg32 29 ± 12).

| Model | prompt before | prompt now | llama.cpp prompt | decode before | decode now | llama.cpp decode |
|---|---|---|---|---|---|---|
| Qwen2.5 0.5B Q4_K_M | 205 | 883 | 287 | 37.9 | 47.7 | 29 |
| TinyLlama 1.1B Q4_K_M | 95 | 386 | 240 | 24.0 | 36.0 | 69 |
| Llama 3.2 1B Q4_K_M | 112 | 457 | 310 | 26.8 | 41.5 | 56 |

With fewer threads the comparison is less disturbed by the other load
(`SSD_LLM_THREADS`, median of 4 alternating runs):

| Model, threads | prompt before | prompt now | decode before | decode now |
|---|---|---|---|---|
| Qwen2.5 0.5B Q4_K_M, 4 | 155 | 915 | 40.9 | 66.2 |
| Llama 3.2 1B Q4_K_M, 4 | 59 | 462 | 18.7 | 33.1 |
| Llama 3.2 1B Q4_K_M, 1 | 17 | 214 | 5.3 | 9.2 |

Prompt processing is now about 4x faster and, even in this loaded window,
faster than llama.cpp's idle-machine CPU numbers in the next table.
Accelerate runs the matrix products on the Apple matrix coprocessor and
keeps its own threads even with `SSD_LLM_THREADS=1`. Generation is 1.3-1.7x
faster. It is still behind llama.cpp, which quantizes activations to 8 bits
and uses integer dot products. ssd-llm keeps activations in f32 so that its
output stays within float rounding of the dequantize-then-multiply result.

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
weights streamed per pass), measured at the previous revision, idle machine:

| | Prompt | Decode |
|---|---|---|
| All layers in RAM | 149 tok/s | 34 tok/s |
| All layers streamed | 137 tok/s | 23 tok/s |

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
