# Benchmarks

Every number here was measured; nothing is estimated. Reproduce with
`ssd-llm bench <model.gguf>` and `llama-bench -m <model.gguf> -ngl 0 -p 128 -n 32`.

## Test environment

| | |
|---|---|
| Machine | Apple M3 Max, 12 performance cores, 64 GB |
| macOS | 26.5.2 |
| ssd-llm | this revision, CPU only |
| llama.cpp | build 10809, CPU only (`-ngl 0`) |
| Workload | 128-token prompt, 32 generated tokens |

## Model fits in RAM

Tokens per second, higher is better.

| Model | ssd-llm prompt | llama.cpp prompt | ssd-llm decode | llama.cpp decode |
|---|---|---|---|---|
| Qwen2.5 0.5B Q4_K_M (0.46 GB) | 352 | 793 | 48 | 206 |
| TinyLlama 1.1B Q4_K_M (0.62 GB) | 161 | 427 | 37 | 112 |
| Llama 3.2 1B Q4_K_M (0.75 GB) | 149 | 425 | 34 | 129 |

ssd-llm is currently 2–3x slower than llama.cpp on prompt processing and 3–4x
slower on decoding, both on CPU. With the GPU enabled, llama.cpp decodes
Llama 3.2 1B at about 285 tok/s on this machine; ssd-llm has no GPU path yet.

The gap comes from decoding each quantized weight row to floats before
multiplying. llama.cpp multiplies in the quantized domain with hand-written
SIMD kernels. Closing this gap is the next performance task.

## Model does not fit in the budget

Llama 3.2 1B Q4_K_M with `--memory-budget 200M` (no layer pinned, 0.54 GB of
weights streamed per pass):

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
