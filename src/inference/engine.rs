//! Inference engine: a transformer forward pass that computes directly on the
//! memory-mapped, still-quantized GGUF weights.
//!
//! Design points:
//!
//! * Weights are never copied into f32 caches. A tensor is a byte range of the
//!   mmap. For a single token, common quantized types are multiplied by fused
//!   decode + dot kernels (`model::qdot`) that never write the row out as
//!   f32; other types are dequantized row by row into a per-thread scratch
//!   buffer. For several tokens, a small tile of rows is decoded and
//!   multiplied with all tokens at once. Resident memory is therefore the
//!   on-disk size of whatever pages the OS keeps, not 4-8x that.
//! * One code path serves prefill and decode: `eval` takes any number of
//!   tokens and walks the layers once ("layer-major"), so each layer's weights
//!   are read from SSD once per call no matter how many tokens are processed.
//! * Everything model-specific comes from GGUF metadata (RoPE base and type,
//!   norm epsilon, head sizes). Unknown architectures and unexpected tensors
//!   are hard errors rather than silently skipped blocks.
//!
//! Output is verified against llama.cpp in `tests/reference.rs`.

use crate::inference::lora::{LoraAdapter, LoraWeight};
use crate::inference::tokenizer::Tokenizer;
use crate::model::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::{qdot, quant};
use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use tracing::{debug, info};

/// How rotary position embeddings pair up the elements of a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    /// Consecutive pairs `(2i, 2i+1)` — Llama, Mistral
    Norm,
    /// Pairs offset by half the rotated width `(i, i + n/2)` — Qwen, Phi, Gemma
    Neox,
}

/// Hyper-parameters read from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelParams {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub norm_eps: f32,
    pub rope_kind: RopeKind,
    pub rope_base: f32,
    pub rope_freq_scale: f32,
    /// Number of leading elements of each head that are rotated
    pub rope_dims: usize,
    /// Per-frequency divisors from the model's `rope_freqs.weight` tensor
    /// (Llama 3.1+ long-context scaling) or `rope_factors_short.weight`
    /// (Phi-3 LongRoPE). Empty when the model has none.
    pub rope_freq_factors: Vec<f32>,
    /// Multiplier on RoPE cos/sin (`rope.scaling.attn_factor`, Phi-3.5)
    pub rope_attn_factor: f32,
    /// Architecture-specific parts of the forward pass
    pub arch_spec: ArchSpec,
}

/// Feed-forward gate activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `silu(gate) * up` — Llama, Qwen, Phi-3
    SiLU,
    /// `gelu(gate) * up` with ggml's tanh approximation, evaluated through
    /// an f16 lookup table exactly as ggml's CPU backend does — Gemma
    GeluF16,
}

/// The parts of the forward pass that differ between architectures. All of
/// it is derived from GGUF metadata the same way llama.cpp derives it.
#[derive(Debug, Clone)]
pub struct ArchSpec {
    /// Token embeddings are multiplied by this (Gemma: `sqrt(n_embd)`)
    pub embd_scale: Option<f32>,
    /// Q is multiplied by this after RoPE (Gemma, Phi-3). When `None`,
    /// attention scores are scaled by `1/sqrt(head_dim)` instead (Llama).
    pub q_scale: Option<f32>,
    /// `cap * tanh(score / cap)` on attention scores (Gemma 2)
    pub attn_softcap: Option<f32>,
    /// `cap * tanh(logit / cap)` on output logits (Gemma 2)
    pub final_softcap: Option<f32>,
    pub activation: Activation,
    /// RMS norms applied to the attention and FFN outputs before the
    /// residual add (Gemma 2/3)
    pub post_norms: bool,
    /// Sliding-window size for local-attention layers
    pub swa_window: usize,
    /// Per layer: whether it uses sliding-window (local) attention. Empty
    /// when every layer is global.
    pub swa_layers: Vec<bool>,
    /// RoPE base and frequency scale of local-attention layers
    pub rope_base_swa: f32,
    pub rope_freq_scale_swa: f32,
}

impl ArchSpec {
    /// Plain Llama-style decoder.
    pub fn llama() -> Self {
        Self {
            embd_scale: None,
            q_scale: None,
            attn_softcap: None,
            final_softcap: None,
            activation: Activation::SiLU,
            post_norms: false,
            swa_window: 0,
            swa_layers: Vec::new(),
            rope_base_swa: 10000.0,
            rope_freq_scale_swa: 1.0,
        }
    }

    fn is_swa(&self, layer: usize) -> bool {
        self.swa_layers.get(layer).copied().unwrap_or(false)
    }
}

/// llama.cpp's `set_swa_pattern(n, dense_first = false)`: in every group of
/// `n` layers the last one is global, the others use the sliding window.
/// `n == 0` makes every layer local.
pub fn swa_pattern(n_layer: usize, period: usize) -> Vec<bool> {
    (0..n_layer)
        .map(|il| period == 0 || il % period < period - 1)
        .collect()
}

/// First key position visible to a query at `q_pos`. With a sliding window of
/// `window` positions, key `p` is masked when `q_pos - p >= window` (llama.cpp
/// `LLAMA_SWA_TYPE_STANDARD`).
#[inline]
pub fn attn_window_start(q_pos: usize, window: Option<usize>) -> usize {
    match window {
        Some(w) => (q_pos + 1).saturating_sub(w),
        None => 0,
    }
}

/// `cap * tanh(x / cap)`, in ggml's order of operations.
#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    (x * (1.0 / cap)).tanh() * cap
}

/// ggml's tanh-approximated GELU in f32.
#[inline]
fn gelu_f32(x: f32) -> f32 {
    const GELU_COEF_A: f32 = 0.044715;
    // Same f32 as ggml's 0.79788456080286535587989211986876f
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// ggml CPU `geglu`: GELU through a table indexed by the f16 bits of the
/// input, holding f16-rounded results; inputs outside (-10, 10) bypass it.
#[inline]
pub fn geglu(x: f32, g: f32) -> f32 {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x * g
    } else {
        let table = TABLE.get_or_init(|| {
            (0..=u16::MAX)
                .map(|bits| {
                    let v = half::f16::from_bits(bits).to_f32();
                    half::f16::from_f32(gelu_f32(v)).to_f32()
                })
                .collect()
        });
        table[half::f16::from_f32(x).to_bits() as usize] * g
    }
}

/// A 2-D weight matrix stored as a byte range of one of the model's mmaps.
#[derive(Debug, Clone)]
struct QMatrix {
    dtype: GgmlType,
    /// Which file of a split model holds the data (index into `Engine::mmaps`)
    shard: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    /// LoRA terms `(weight, factor)` added to every product with this matrix
    lora: Vec<(Arc<LoraWeight>, f32)>,
}

impl QMatrix {
    fn bytes<'a>(&self, map: &'a [u8]) -> &'a [u8] {
        &map[self.offset..self.offset + self.rows * self.row_bytes]
    }

    fn row<'a>(&self, map: &'a [u8], r: usize) -> &'a [u8] {
        let start = self.offset + r * self.row_bytes;
        &map[start..start + self.row_bytes]
    }

    /// `out[t * rows + r] = dot(W[r], x[t])` for `t` input vectors.
    fn matmul(&self, map: &[u8], x: &[f32], t: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), t * self.cols);
        debug_assert_eq!(out.len(), t * self.rows);
        let (rows, cols) = (self.rows, self.cols);
        let data = self.bytes(map);
        let f32_rows = aligned_f32(self.dtype, data);

        // Enough rows per task that scheduling overhead stays negligible.
        let rows_per_task = (32_768 / cols.max(1)).clamp(1, 256);

        if t == 1 && qdot::supported(self.dtype) {
            // Fused decode + dot: the row is never written out as f32.
            let mut sums = Vec::with_capacity(cols / 32);
            qdot::group_sums(x, &mut sums);
            let rb = self.row_bytes;
            out.par_chunks_mut(rows_per_task)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    for (i, o) in chunk.iter_mut().enumerate() {
                        let r = r0 + i;
                        *o = qdot::dot_row(self.dtype, &data[r * rb..(r + 1) * rb], x, &sums);
                    }
                });
            return;
        }

        if t == 1 {
            out.par_chunks_mut(rows_per_task).enumerate().for_each_init(
                || vec![0.0f32; cols],
                |scratch, (ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    for (i, o) in chunk.iter_mut().enumerate() {
                        let r = r0 + i;
                        let w = self.row_f32(data, f32_rows, r, scratch);
                        *o = dot(w, x);
                    }
                },
            );
            return;
        }

        // Several tokens: decode a tile of rows to f32 once, multiply it with
        // all tokens as a small matrix product (temp is [rows][t]), then
        // transpose into [t][rows]. Runs on its own pool (see gemm_pool).
        let tile = gemm_tile_rows(rows, cols);
        let mut tmp = vec![0.0f32; rows * t];
        qdot::gemm_pool().install(|| {
            tmp.par_chunks_mut(tile * t).enumerate().for_each_init(
                Vec::new,
                |wbuf: &mut Vec<f32>, (ci, chunk)| {
                    let r0 = ci * tile;
                    let n = chunk.len() / t;
                    let w: &[f32] = match f32_rows {
                        Some(f) => &f[r0 * cols..(r0 + n) * cols],
                        None => {
                            wbuf.resize(n * cols, 0.0);
                            for (i, wr) in wbuf.chunks_exact_mut(cols).enumerate() {
                                let r = r0 + i;
                                let b = &data[r * self.row_bytes..(r + 1) * self.row_bytes];
                                // Types were validated when the model was opened.
                                quant::dequantize(self.dtype, b, wr)
                                    .expect("validated tensor type");
                            }
                            wbuf
                        }
                    };
                    qdot::gemm_nt(n, t, cols, w, x, chunk, t);
                },
            )
        });
        out.par_chunks_mut(rows).enumerate().for_each(|(ti, o)| {
            for (r, v) in o.iter_mut().enumerate() {
                *v = tmp[r * t + ti];
            }
        });
    }

    #[inline]
    fn row_f32<'a>(
        &self,
        data: &[u8],
        f32_rows: Option<&'a [f32]>,
        r: usize,
        scratch: &'a mut [f32],
    ) -> &'a [f32] {
        match f32_rows {
            Some(f) => &f[r * self.cols..(r + 1) * self.cols],
            None => {
                let b = &data[r * self.row_bytes..(r + 1) * self.row_bytes];
                // Types were validated when the model was opened.
                quant::dequantize(self.dtype, b, scratch).expect("validated tensor type");
                scratch
            }
        }
    }

    /// Dequantize one row (used for embedding lookup).
    fn read_row(&self, map: &[u8], r: usize, out: &mut [f32]) -> Result<()> {
        if r >= self.rows {
            bail!("row {} out of range ({} rows)", r, self.rows);
        }
        quant::dequantize(self.dtype, self.row(map, r), out)
    }
}

/// Rows per task when several tokens share each decoded row: about 1 MB of
/// decoded f32 per tile. Measured on an M3 Max with Accelerate (128 prompt
/// tokens, 12 threads), this beat both smaller tiles and fewer, larger
/// matrix products: about 2.3 TFLOPS for an 8192x2048 matrix.
fn gemm_tile_rows(rows: usize, cols: usize) -> usize {
    (262_144 / cols.max(1)).clamp(8, rows.max(8))
}

/// View F32 tensor data as `&[f32]` when the platform and alignment allow it.
fn aligned_f32(dtype: GgmlType, data: &[u8]) -> Option<&[f32]> {
    if dtype != GgmlType::F32 || cfg!(target_endian = "big") {
        return None;
    }
    // SAFETY: any bit pattern is a valid f32; align_to only yields the
    // correctly aligned middle part, and we use it only if it is everything.
    let (pre, mid, post) = unsafe { data.align_to::<f32>() };
    if pre.is_empty() && post.is_empty() {
        Some(mid)
    } else {
        None
    }
}

/// Dot product with 16 independent accumulators so it vectorizes.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 16;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f32; L];
    let ca = a.chunks_exact(L);
    let cb = b.chunks_exact(L);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..L {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = 0.0f32;
    for v in acc {
        s += v;
    }
    for (x, y) in ra.iter().zip(rb.iter()) {
        s += x * y;
    }
    s
}

/// `y += a * x`
#[inline]
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += a * xi;
    }
}

fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let ss: f32 = dot(x, x);
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (v, w) in x.iter_mut().zip(weight.iter()) {
        *v = *v * scale * w;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    wq: QMatrix,
    wk: QMatrix,
    wv: QMatrix,
    wo: QMatrix,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    bo: Option<Vec<f32>>,
    /// Per-head RMS norm on Q and K (Qwen3)
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    /// Norms on the attention / FFN output before the residual (Gemma 2/3)
    post_attn_norm: Option<Vec<f32>>,
    post_ffn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: QMatrix,
    w_up: QMatrix,
    w_down: QMatrix,
    /// Byte ranges `(shard, start, end)` of this layer, for paging hints. A
    /// layer of a split model can straddle two files.
    spans: Vec<(usize, usize, usize)>,
}

impl LayerWeights {
    fn bytes(&self) -> usize {
        self.spans
            .iter()
            .map(|&(_, lo, hi)| hi.saturating_sub(lo))
            .sum()
    }
}

/// Key/value cache of one conversation.
pub struct Session {
    /// Per layer: keys and values, `[position][n_head_kv * head_dim]` flat
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    n_past: usize,
    /// Tokens evaluated so far (for prefix reuse)
    tokens: Vec<u32>,
}

impl Session {
    /// Number of positions evaluated so far.
    pub fn n_past(&self) -> usize {
        self.n_past
    }

    /// Tokens evaluated so far.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Bytes held by the KV cache.
    pub fn kv_bytes(&self) -> usize {
        self.keys
            .iter()
            .chain(self.values.iter())
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum()
    }
}

/// What `eval` should return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// Logits of the last token: `[n_vocab]`
    LastLogits,
    /// Logits of every token: `[n_tokens][n_vocab]`
    AllLogits,
    /// Final normalized hidden state of the last token: `[n_embd]`
    LastHidden,
    /// Nothing (only fill the KV cache)
    None,
}

pub struct Engine {
    gguf: GgufFile,
    /// One mapping per file (several for a split model)
    mmaps: Vec<Mmap>,
    params: ModelParams,
    tokenizer: Tokenizer,
    token_embd: QMatrix,
    output: QMatrix,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    /// Layers `< n_pinned` stay resident; later ones are paged in ahead of use
    /// and released after use. Equals `n_layer` when the model fits the budget.
    n_pinned: usize,
}

/// Size the global thread pool once: performance cores only on Apple Silicon
/// (efficiency cores slow a memory-bound matmul down), overridable with
/// `SSD_LLM_THREADS`.
fn init_thread_pool() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let n = std::env::var("SSD_LLM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .or_else(performance_cores)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            });
        // Fails only if a pool already exists; that pool is fine too.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("ssd-llm-{}", i))
            .build_global();
        debug!("thread pool: {} threads", rayon::current_num_threads());
    });
}

#[cfg(target_os = "macos")]
fn performance_cores() -> Option<usize> {
    let mut n: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    let name = b"hw.perflevel0.physicalcpu\0";
    // SAFETY: valid NUL-terminated name, output buffer of the stated size.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr() as *const libc::c_char,
            &mut n as *mut i32 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && n > 0).then_some(n as usize)
}

#[cfg(not(target_os = "macos"))]
fn performance_cores() -> Option<usize> {
    None
}

impl Engine {
    /// Open a model. `memory_budget` (bytes) decides how many layers stay
    /// resident; the rest are streamed from SSD on every pass.
    pub fn open(path: &Path, memory_budget: usize) -> Result<Self> {
        Self::open_with_lora(path, memory_budget, &[])
    }

    /// Open a model with LoRA adapters applied (llama.cpp semantics: each
    /// adapted matrix computes `W x + scale * alpha / rank * B (A x)`).
    pub fn open_with_lora(
        path: &Path,
        memory_budget: usize,
        adapters: &[LoraAdapter],
    ) -> Result<Self> {
        init_thread_pool();
        let gguf = GgufFile::open(path)?;
        let mut mmaps = Vec::with_capacity(gguf.shards.len());
        for shard in &gguf.shards {
            let file = File::open(&shard.path)
                .with_context(|| format!("Failed to open model file {}", shard.path.display()))?;
            // SAFETY: the file is opened read-only and mapped privately; we
            // never write through the mapping. External truncation of the
            // file while mapped is outside what this process can guard against.
            let mmap = unsafe { Mmap::map(&file)? };
            if mmap.len() as u64 != shard.file_size {
                bail!("{} changed while it was being opened", shard.path.display());
            }
            mmaps.push(mmap);
        }
        Self::from_parts(gguf, mmaps, memory_budget, adapters)
            .with_context(|| format!("Cannot run model {}", path.display()))
    }

    fn from_parts(
        gguf: GgufFile,
        mmaps: Vec<Mmap>,
        memory_budget: usize,
        adapters: &[LoraAdapter],
    ) -> Result<Self> {
        let arch = gguf.architecture().to_string();
        for a in adapters {
            if a.arch != arch {
                bail!(
                    "LoRA adapter {} is for architecture '{}', the model is '{}'",
                    a.path.display(),
                    a.arch,
                    arch
                );
            }
        }
        // (adapter, base tensor) pairs attached so far
        let mut lora_used: HashSet<(usize, &str)> = HashSet::new();
        let rope_kind = match arch.as_str() {
            "llama" => RopeKind::Norm,
            "qwen2" | "qwen3" | "gemma2" | "phi3" => RopeKind::Neox,
            // The forward pass is implemented (see `arch_spec`), but on some
            // inputs it differs from llama.cpp by up to ~1.7e-2 in
            // log-probability, more than the verification tolerance; so does
            // an independent f64 evaluation of the same graph. Refused until
            // it is verified.
            "gemma3" => bail!(
                "model architecture 'gemma3' is not supported yet: its output is \
                 not yet verified against llama.cpp"
            ),
            other => bail!(
                "model architecture '{}' is not supported yet \
                 (supported: llama, qwen2, qwen3, gemma2, phi3)",
                other
            ),
        };
        if gguf.is_moe() {
            bail!("mixture-of-experts models are not supported yet");
        }

        let n_layer = gguf.n_layers() as usize;
        let n_embd = gguf.n_embd() as usize;
        let n_head = gguf.n_head() as usize;
        let n_head_kv = gguf.n_head_kv() as usize;
        if n_layer == 0 || n_embd == 0 || n_head == 0 || n_head_kv == 0 {
            bail!(
                "invalid model metadata: layers={}, embd={}, heads={}/{}",
                n_layer,
                n_embd,
                n_head,
                n_head_kv
            );
        }
        if !n_head.is_multiple_of(n_head_kv) {
            bail!(
                "head_count {} is not a multiple of head_count_kv {}",
                n_head,
                n_head_kv
            );
        }
        let head_dim = gguf
            .arch_usize("attention.key_length")
            .unwrap_or(n_embd / n_head);
        if let Some(vl) = gguf.arch_usize("attention.value_length") {
            if vl != head_dim {
                bail!("attention.value_length != attention.key_length is not supported");
            }
        }
        let rope_dims = gguf.arch_usize("rope.dimension_count").unwrap_or(head_dim);
        if rope_dims == 0 || rope_dims > head_dim || !rope_dims.is_multiple_of(2) {
            bail!(
                "invalid rope.dimension_count {} for head size {}",
                rope_dims,
                head_dim
            );
        }
        let rope_freq_scale = match gguf.get_str(&format!("{}.rope.scaling.type", arch)) {
            None | Some("none") => 1.0,
            Some("linear") => 1.0 / gguf.arch_f32("rope.scaling.factor").unwrap_or(1.0),
            Some(other) => bail!("rope scaling type '{}' is not supported yet", other),
        };
        let rope_attn_factor = gguf.arch_f32("rope.scaling.attn_factor").unwrap_or(1.0);
        let rope_base = gguf.arch_f32("rope.freq_base").unwrap_or(10000.0);
        let arch_spec = arch_spec(
            &gguf,
            &arch,
            n_layer,
            n_embd,
            n_head,
            head_dim,
            rope_base,
            rope_freq_scale,
        )?;
        let mut n_ctx = gguf.n_ctx() as usize;

        // Where a tensor's data lives: its file's mapping and data offset.
        let loc = |t: &TensorInfo| -> (&[u8], usize) {
            (&mmaps[t.shard], gguf.shards[t.shard].data_offset as usize)
        };
        let mut used: HashSet<&str> = HashSet::new();

        let mut matrix =
            |name: &str, rows: Option<usize>, cols: Option<usize>| -> Result<QMatrix> {
                let t = gguf
                    .find_tensor(name)
                    .ok_or_else(|| anyhow::anyhow!("missing tensor '{}'", name))?;
                used.insert(t.name.as_str());
                let (map, data_offset) = loc(t);
                let mut m = make_matrix(t, data_offset, map.len(), rows, cols)?;
                attach_lora(&mut m, &t.name, adapters, &mut lora_used)?;
                Ok(m)
            };

        let token_embd = matrix("token_embd.weight", None, Some(n_embd))?;
        let n_vocab = token_embd.rows;
        // Tied embeddings: models without output.weight reuse token_embd.
        let output = if gguf.find_tensor("output.weight").is_some() {
            matrix("output.weight", Some(n_vocab), Some(n_embd))?
        } else {
            token_embd.clone()
        };

        let mut used_vec: HashSet<&str> = HashSet::new();
        let mut vector = |name: &str, len: usize| -> Result<Vec<f32>> {
            let t = gguf
                .find_tensor(name)
                .ok_or_else(|| anyhow::anyhow!("missing tensor '{}'", name))?;
            used_vec.insert(t.name.as_str());
            let (map, data_offset) = loc(t);
            read_vector(t, map, data_offset, len)
        };
        let output_norm = vector("output_norm.weight", n_embd)?;

        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{}.{}", l, s);
            let has = |s: &str| gguf.find_tensor(&p(s)).is_some();
            let opt_vec = |vector: &mut dyn FnMut(&str, usize) -> Result<Vec<f32>>,
                           s: &str,
                           len: usize|
             -> Result<Option<Vec<f32>>> {
                if has(s) {
                    Ok(Some(vector(&p(s), len)?))
                } else {
                    Ok(None)
                }
            };

            // Q, K and V are either separate or one fused matrix (Phi-3)
            // whose rows are [Q; K; V].
            let (wq, wk, wv) = if has("attn_qkv.weight") {
                let qkv = matrix(
                    &p("attn_qkv.weight"),
                    Some(q_dim + 2 * kv_dim),
                    Some(n_embd),
                )?;
                (
                    row_range(&qkv, 0, q_dim),
                    row_range(&qkv, q_dim, kv_dim),
                    row_range(&qkv, q_dim + kv_dim, kv_dim),
                )
            } else {
                (
                    matrix(&p("attn_q.weight"), Some(q_dim), Some(n_embd))?,
                    matrix(&p("attn_k.weight"), Some(kv_dim), Some(n_embd))?,
                    matrix(&p("attn_v.weight"), Some(kv_dim), Some(n_embd))?,
                )
            };
            let wo = matrix(&p("attn_output.weight"), Some(n_embd), Some(q_dim))?;
            // The gate is either its own matrix or (Phi-3) the first half of
            // a fused up matrix: ggml's swiglu activates rows [0, n_ff) and
            // multiplies by rows [n_ff, 2 n_ff).
            let (w_gate, w_up) = if has("ffn_gate.weight") || arch != "phi3" {
                let w_gate = matrix(&p("ffn_gate.weight"), None, Some(n_embd))?;
                let n_ff = w_gate.rows;
                let w_up = matrix(&p("ffn_up.weight"), Some(n_ff), Some(n_embd))?;
                (w_gate, w_up)
            } else {
                let up = matrix(&p("ffn_up.weight"), None, Some(n_embd))?;
                if !up.rows.is_multiple_of(2) {
                    bail!("fused ffn_up of layer {} has an odd number of rows", l);
                }
                let n_ff = up.rows / 2;
                (row_range(&up, 0, n_ff), row_range(&up, n_ff, n_ff))
            };
            let n_ff = w_gate.rows;
            let w_down = matrix(&p("ffn_down.weight"), Some(n_embd), Some(n_ff))?;

            let attn_norm = vector(&p("attn_norm.weight"), n_embd)?;
            let ffn_norm = vector(&p("ffn_norm.weight"), n_embd)?;
            // Only architectures that apply post-norms load them; anywhere
            // else they stay unused and the model is refused below.
            let (post_attn_norm, post_ffn_norm) = if arch_spec.post_norms {
                (
                    Some(vector(&p("post_attention_norm.weight"), n_embd)?),
                    Some(vector(&p("post_ffw_norm.weight"), n_embd)?),
                )
            } else {
                (None, None)
            };
            let bq = opt_vec(&mut vector, "attn_q.bias", q_dim)?;
            let bk = opt_vec(&mut vector, "attn_k.bias", kv_dim)?;
            let bv = opt_vec(&mut vector, "attn_v.bias", kv_dim)?;
            let bo = opt_vec(&mut vector, "attn_output.bias", n_embd)?;
            let q_norm = opt_vec(&mut vector, "attn_q_norm.weight", head_dim)?;
            let k_norm = opt_vec(&mut vector, "attn_k_norm.weight", head_dim)?;

            let prefix = format!("blk.{}.", l);
            let mut spans: Vec<(usize, usize, usize)> = Vec::new();
            for t in gguf.tensors.iter().filter(|t| t.name.starts_with(&prefix)) {
                let s = loc(t).1 + t.offset as usize;
                let e = s + t.size_bytes as usize;
                match spans.iter_mut().find(|sp| sp.0 == t.shard) {
                    Some(sp) => {
                        sp.1 = sp.1.min(s);
                        sp.2 = sp.2.max(e);
                    }
                    None => spans.push((t.shard, s, e)),
                }
            }

            layers.push(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                bo,
                q_norm,
                k_norm,
                post_attn_norm,
                post_ffn_norm,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
                spans,
            });
        }

        // Per-frequency RoPE divisors: Llama 3.1+ stores one set
        // (`rope_freqs`). Phi-3 LongRoPE stores a short and a long set;
        // llama.cpp uses the long one only when the context is longer than
        // `rope.scaling.original_context_length`, so the context is capped
        // there and the short set is used.
        let read_factors = |name: &str| -> Result<Option<Vec<f32>>> {
            let Some(t) = gguf.find_tensor(name) else {
                return Ok(None);
            };
            let (map, data_offset) = loc(t);
            let f = read_vector(t, map, data_offset, rope_dims / 2)?;
            if f.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                bail!("{} contains non-positive or non-finite factors", name);
            }
            Ok(Some(f))
        };
        let mut rope_tensors = vec!["rope_freqs.weight"];
        let rope_freq_factors = if let Some(f) = read_factors("rope_freqs.weight")? {
            f
        } else if let Some(short) = read_factors("rope_factors_short.weight")? {
            if arch != "phi3" {
                bail!("rope_factors_short.weight is only supported for phi3 models");
            }
            read_factors("rope_factors_long.weight")?
                .context("model has rope_factors_short.weight but no rope_factors_long.weight")?;
            let orig = gguf
                .arch_usize("rope.scaling.original_context_length")
                .context("LongRoPE model without rope.scaling.original_context_length")?;
            if orig < n_ctx {
                info!(
                    "context limited to {} tokens (the long-context RoPE factors of this \
                     model are not supported)",
                    orig
                );
                n_ctx = orig;
            }
            rope_tensors.extend(["rope_factors_short.weight", "rope_factors_long.weight"]);
            short
        } else {
            Vec::new()
        };

        // Every adapter matrix must have found its base matrix.
        for (ai, a) in adapters.iter().enumerate() {
            for name in a.weights.keys() {
                if !lora_used.contains(&(ai, name.as_str())) {
                    if gguf.find_tensor(name).is_some() {
                        bail!(
                            "LoRA adapter {} modifies '{}', which this engine does not \
                             apply adapters to",
                            a.path.display(),
                            name
                        );
                    }
                    bail!(
                        "LoRA tensor '{}' of {} does not exist in the base model \
                         (wrong base model?)",
                        name,
                        a.path.display()
                    );
                }
            }
        }

        // Refuse to run when the file has tensors this engine does not apply:
        // ignoring them would produce plausible-looking but wrong output.
        let unused: Vec<&str> = gguf
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .filter(|n| !used.contains(n) && !used_vec.contains(n))
            .filter(|n| !rope_tensors.contains(n))
            .collect();
        if !unused.is_empty() {
            bail!(
                "model has {} tensor(s) this engine does not implement (e.g. '{}'); \
                 refusing to run rather than ignore them",
                unused.len(),
                unused[0]
            );
        }

        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        if tokenizer.vocab_size() != n_vocab {
            bail!(
                "tokenizer has {} tokens but the embedding table has {} rows",
                tokenizer.vocab_size(),
                n_vocab
            );
        }

        let params = ModelParams {
            arch,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ctx,
            n_vocab,
            norm_eps: gguf
                .arch_f32("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            rope_kind,
            rope_base,
            rope_freq_scale,
            rope_dims,
            rope_freq_factors,
            rope_attn_factor,
            arch_spec,
        };

        // Residency plan: the embedding/output tables are always needed, then
        // as many leading layers as fit the budget are pinned.
        let fixed = token_embd.rows * token_embd.row_bytes
            + if (output.shard, output.offset) == (token_embd.shard, token_embd.offset) {
                0
            } else {
                output.rows * output.row_bytes
            };
        let mut remaining = memory_budget.saturating_sub(fixed);
        let mut n_pinned = 0;
        for layer in &layers {
            let size = layer.bytes();
            if size > remaining {
                break;
            }
            remaining -= size;
            n_pinned += 1;
        }

        info!(
            "Model: arch={}, layers={}, embd={}, heads={}/{}x{}, vocab={}, ctx={}, \
             rope={:?}@{}, resident layers={}/{}",
            params.arch,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            params.n_ctx,
            rope_kind,
            params.rope_base,
            n_pinned,
            n_layer
        );

        Ok(Self {
            gguf,
            mmaps,
            params,
            tokenizer,
            token_embd,
            output,
            output_norm,
            layers,
            n_pinned,
        })
    }

    pub fn params(&self) -> &ModelParams {
        &self.params
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Number of layers kept resident (the rest are streamed every pass).
    pub fn resident_layers(&self) -> usize {
        self.n_pinned
    }

    /// Bytes of layer weights that must be read from SSD on every pass.
    pub fn streamed_bytes_per_pass(&self) -> usize {
        self.layers[self.n_pinned..]
            .iter()
            .map(LayerWeights::bytes)
            .sum()
    }

    /// The mapped file holding a matrix.
    fn map_of(&self, m: &QMatrix) -> &[u8] {
        &self.mmaps[m.shard]
    }

    /// `out = m · x` for `t` input vectors. Every weight-matrix product of
    /// the forward pass goes through here.
    fn mm(&self, m: &QMatrix, x: &[f32], t: usize, out: &mut [f32]) {
        m.matmul(self.map_of(m), x, t, out);
        for (w, factor) in &m.lora {
            w.apply(*factor, x, t, out);
        }
    }

    pub fn new_session(&self) -> Session {
        Session {
            keys: vec![Vec::new(); self.params.n_layer],
            values: vec![Vec::new(); self.params.n_layer],
            n_past: 0,
            tokens: Vec::new(),
        }
    }

    /// Drop everything after the first `n` positions (for prefix reuse and
    /// speculative rollback).
    pub fn truncate(&self, session: &mut Session, n: usize) {
        let n = n.min(session.n_past);
        let kv_dim = self.params.n_head_kv * self.params.head_dim;
        for v in session.keys.iter_mut().chain(session.values.iter_mut()) {
            v.truncate(n * kv_dim);
        }
        session.n_past = n;
        session.tokens.truncate(n);
    }

    /// Advise the OS about a layer's pages.
    fn advise(&self, layer: usize, advice: libc::c_int) {
        #[cfg(unix)]
        for &(shard, lo, hi) in &self.layers[layer].spans {
            let mmap = &self.mmaps[shard];
            if hi <= lo || hi > mmap.len() {
                continue;
            }
            // madvise needs a page-aligned start.
            // SAFETY: sysconf has no preconditions.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
            let start = lo / page * page;
            // SAFETY: [start, hi) lies inside this live mapping (checked
            // above) and the advice values used here never invalidate it.
            unsafe {
                libc::madvise(
                    mmap.as_ptr().add(start) as *mut libc::c_void,
                    hi - start,
                    advice,
                );
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (layer, advice);
        }
    }

    /// Evaluate `tokens` after the session's current context.
    ///
    /// Tokens are processed in chunks so memory stays bounded for long
    /// prompts; each chunk walks the layers once.
    pub fn eval(&self, session: &mut Session, tokens: &[u32], output: Output) -> Result<Vec<f32>> {
        const CHUNK: usize = 256;
        if tokens.is_empty() {
            bail!("eval called with no tokens");
        }
        if session.n_past + tokens.len() > self.params.n_ctx {
            bail!(
                "context overflow: {} tokens already evaluated + {} new > context size {}",
                session.n_past,
                tokens.len(),
                self.params.n_ctx
            );
        }
        let mut result = Vec::new();
        let n_chunks = tokens.len().div_ceil(CHUNK);
        for (ci, chunk) in tokens.chunks(CHUNK).enumerate() {
            let last = ci + 1 == n_chunks;
            let want = match output {
                Output::AllLogits => Output::AllLogits,
                o if last => o,
                _ => Output::None,
            };
            let r = self.eval_chunk(session, chunk, want)?;
            if output == Output::AllLogits {
                result.extend(r);
            } else if last {
                result = r;
            }
        }
        Ok(result)
    }

    fn eval_chunk(
        &self,
        session: &mut Session,
        tokens: &[u32],
        output: Output,
    ) -> Result<Vec<f32>> {
        let p = &self.params;
        let t = tokens.len();
        let n_embd = p.n_embd;
        let head_dim = p.head_dim;
        let q_dim = p.n_head * head_dim;
        let kv_dim = p.n_head_kv * head_dim;
        let group = p.n_head / p.n_head_kv;
        let pos0 = session.n_past;
        let streaming = self.n_pinned < p.n_layer;

        // Token embeddings
        let mut x = vec![0.0f32; t * n_embd];
        for (ti, &tok) in tokens.iter().enumerate() {
            self.token_embd
                .read_row(
                    self.map_of(&self.token_embd),
                    tok as usize,
                    &mut x[ti * n_embd..(ti + 1) * n_embd],
                )
                .with_context(|| format!("invalid token id {}", tok))?;
        }

        let spec = &p.arch_spec;
        if let Some(s) = spec.embd_scale {
            x.iter_mut().for_each(|v| *v *= s);
        }

        let rope = RopeTable::new(
            p,
            p.rope_base,
            p.rope_freq_scale,
            &p.rope_freq_factors,
            pos0,
            t,
        );
        // Local-attention layers may rotate with a different base (Gemma 3).
        let rope_swa = (!spec.swa_layers.is_empty()).then(|| {
            RopeTable::new(
                p,
                spec.rope_base_swa,
                spec.rope_freq_scale_swa,
                &p.rope_freq_factors,
                pos0,
                t,
            )
        });
        // Models that pre-scale Q (Gemma, Phi-3) use a score scale of 1.
        let attn_scale = match spec.q_scale {
            Some(_) => 1.0,
            None => 1.0 / (head_dim as f32).sqrt(),
        };

        let mut xn = vec![0.0f32; t * n_embd];
        let mut q = vec![0.0f32; t * q_dim];
        let mut k = vec![0.0f32; t * kv_dim];
        let mut v = vec![0.0f32; t * kv_dim];
        let mut attn = vec![0.0f32; t * q_dim];
        let mut proj = vec![0.0f32; t * n_embd];

        for (li, layer) in self.layers.iter().enumerate() {
            if streaming {
                // Start reading the next streamed layer while this one computes.
                let next = li + 1;
                if next < p.n_layer && next >= self.n_pinned {
                    self.advise(next, libc::MADV_WILLNEED);
                }
            }

            // ---- attention ----
            xn.copy_from_slice(&x);
            xn.par_chunks_mut(n_embd)
                .for_each(|c| rms_norm(c, &layer.attn_norm, p.norm_eps));

            self.mm(&layer.wq, &xn, t, &mut q);
            self.mm(&layer.wk, &xn, t, &mut k);
            self.mm(&layer.wv, &xn, t, &mut v);
            add_bias(&mut q, layer.bq.as_deref());
            add_bias(&mut k, layer.bk.as_deref());
            add_bias(&mut v, layer.bv.as_deref());

            if let Some(w) = &layer.q_norm {
                q.chunks_exact_mut(head_dim)
                    .for_each(|h| rms_norm(h, w, p.norm_eps));
            }
            if let Some(w) = &layer.k_norm {
                k.chunks_exact_mut(head_dim)
                    .for_each(|h| rms_norm(h, w, p.norm_eps));
            }

            let is_swa = spec.is_swa(li);
            let rope = match (&rope_swa, is_swa) {
                (Some(r), true) => r,
                _ => &rope,
            };
            let window = is_swa.then_some(spec.swa_window);
            for ti in 0..t {
                for h in q[ti * q_dim..(ti + 1) * q_dim].chunks_exact_mut(head_dim) {
                    rope.apply(h, ti);
                }
                for h in k[ti * kv_dim..(ti + 1) * kv_dim].chunks_exact_mut(head_dim) {
                    rope.apply(h, ti);
                }
            }
            if let Some(s) = spec.q_scale {
                q.iter_mut().for_each(|v| *v *= s);
            }

            session.keys[li].extend_from_slice(&k);
            session.values[li].extend_from_slice(&v);
            let keys = &session.keys[li];
            let values = &session.values[li];

            // One task per (token, head). Token `ti` sees positions
            // first..=pos0+ti, where `first` is 0 unless the layer uses a
            // sliding window.
            let cap = spec.attn_softcap;
            attn.par_chunks_mut(head_dim).enumerate().for_each_init(
                Vec::new,
                |scores: &mut Vec<f32>, (idx, out)| {
                    let ti = idx / p.n_head;
                    let h = idx % p.n_head;
                    let kvh = h / group;
                    let n_pos = pos0 + ti + 1;
                    let first = attn_window_start(pos0 + ti, window);
                    let qh = &q[ti * q_dim + h * head_dim..ti * q_dim + (h + 1) * head_dim];

                    scores.clear();
                    let mut max = f32::NEG_INFINITY;
                    for pos in first..n_pos {
                        let o = pos * kv_dim + kvh * head_dim;
                        let mut s = dot(qh, &keys[o..o + head_dim]);
                        if let Some(c) = cap {
                            s = softcap(s, c);
                        }
                        s *= attn_scale;
                        max = max.max(s);
                        scores.push(s);
                    }
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    out.fill(0.0);
                    for (i, &w) in scores.iter().enumerate() {
                        let o = (first + i) * kv_dim + kvh * head_dim;
                        axpy(out, w * inv, &values[o..o + head_dim]);
                    }
                },
            );

            self.mm(&layer.wo, &attn, t, &mut proj);
            add_bias(&mut proj, layer.bo.as_deref());
            if let Some(w) = &layer.post_attn_norm {
                proj.par_chunks_mut(n_embd)
                    .for_each(|c| rms_norm(c, w, p.norm_eps));
            }
            for (xi, pi) in x.iter_mut().zip(proj.iter()) {
                *xi += pi;
            }

            // ---- feed-forward (gated: SwiGLU or GeGLU) ----
            xn.copy_from_slice(&x);
            xn.par_chunks_mut(n_embd)
                .for_each(|c| rms_norm(c, &layer.ffn_norm, p.norm_eps));

            let n_ff = layer.w_gate.rows;
            let mut gate = vec![0.0f32; t * n_ff];
            let mut up = vec![0.0f32; t * n_ff];
            self.mm(&layer.w_gate, &xn, t, &mut gate);
            self.mm(&layer.w_up, &xn, t, &mut up);
            match spec.activation {
                Activation::SiLU => {
                    for (g, u) in gate.iter_mut().zip(up.iter()) {
                        *g = silu(*g) * u;
                    }
                }
                Activation::GeluF16 => {
                    for (g, u) in gate.iter_mut().zip(up.iter()) {
                        *g = geglu(*g, *u);
                    }
                }
            }
            self.mm(&layer.w_down, &gate, t, &mut proj);
            if let Some(w) = &layer.post_ffn_norm {
                proj.par_chunks_mut(n_embd)
                    .for_each(|c| rms_norm(c, w, p.norm_eps));
            }
            for (xi, pi) in x.iter_mut().zip(proj.iter()) {
                *xi += pi;
            }

            if streaming && li >= self.n_pinned {
                // Let the OS drop this layer's pages before the next ones arrive.
                self.advise(li, libc::MADV_DONTNEED);
            }
        }

        session.n_past += t;
        session.tokens.extend_from_slice(tokens);

        match output {
            Output::None => Ok(Vec::new()),
            Output::LastHidden => {
                let mut h = x[(t - 1) * n_embd..].to_vec();
                rms_norm(&mut h, &self.output_norm, p.norm_eps);
                Ok(h)
            }
            Output::LastLogits => {
                let mut h = x[(t - 1) * n_embd..].to_vec();
                rms_norm(&mut h, &self.output_norm, p.norm_eps);
                let mut logits = vec![0.0f32; p.n_vocab];
                self.mm(&self.output, &h, 1, &mut logits);
                apply_final_softcap(&mut logits, spec.final_softcap);
                Ok(logits)
            }
            Output::AllLogits => {
                x.par_chunks_mut(n_embd)
                    .for_each(|c| rms_norm(c, &self.output_norm, p.norm_eps));
                let mut logits = vec![0.0f32; t * p.n_vocab];
                self.mm(&self.output, &x, t, &mut logits);
                apply_final_softcap(&mut logits, spec.final_softcap);
                Ok(logits)
            }
        }
    }
}

fn apply_final_softcap(logits: &mut [f32], cap: Option<f32>) {
    if let Some(c) = cap {
        logits.par_iter_mut().for_each(|v| *v = softcap(*v, c));
    }
}

/// Rows `[r0, r0 + n)` of a matrix, as a matrix of its own (used to split
/// fused QKV and gate/up tensors without copying).
fn row_range(m: &QMatrix, r0: usize, n: usize) -> QMatrix {
    debug_assert!(r0 + n <= m.rows);
    let mut s = m.clone();
    s.offset += r0 * m.row_bytes;
    s.rows = n;
    s
}

/// Read the architecture-specific settings from metadata, mirroring
/// llama.cpp's `load_arch_hparams` for each architecture.
#[allow(clippy::too_many_arguments)]
fn arch_spec(
    gguf: &GgufFile,
    arch: &str,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    head_dim: usize,
    rope_base: f32,
    rope_freq_scale: f32,
) -> Result<ArchSpec> {
    let mut s = ArchSpec::llama();
    // Gemma 2/3 use 1/sqrt(n_embd / n_head) for the 27B model and
    // 1/sqrt(head_dim) otherwise; llama.cpp picks by layer count.
    let gemma_q_scale = |is_27b: bool| {
        if is_27b {
            1.0 / ((n_embd / n_head) as f32).sqrt()
        } else {
            1.0 / (head_dim as f32).sqrt()
        }
    };
    let swa_period = |default: usize| -> Result<usize> {
        let key = format!("{}.attention.sliding_window_pattern", arch);
        match gguf.metadata.get(&key) {
            None => Ok(default),
            Some(v) => v
                .as_u32()
                .map(|n| n as usize)
                .with_context(|| format!("unsupported form of {}", key)),
        }
    };
    match arch {
        "llama" | "qwen2" | "qwen3" => {}
        "phi3" => {
            // llama.cpp disables Phi-3's sliding window (see its
            // load_arch_hparams), so it is ignored here as well.
            s.q_scale = Some(1.0 / (head_dim as f32).sqrt());
        }
        "gemma2" => {
            s.embd_scale = Some((n_embd as f32).sqrt());
            s.q_scale = Some(gemma_q_scale(n_layer == 46));
            s.activation = Activation::GeluF16;
            s.post_norms = true;
            s.attn_softcap = Some(gguf.arch_f32("attn_logit_softcapping").unwrap_or(50.0));
            s.final_softcap = Some(gguf.arch_f32("final_logit_softcapping").unwrap_or(30.0));
            s.swa_window = gguf.arch_usize("attention.sliding_window").unwrap_or(4096);
            if s.swa_window == 0 {
                bail!("gemma2 model with a sliding window of 0");
            }
            s.swa_layers = swa_pattern(n_layer, swa_period(2)?);
            s.rope_base_swa = gguf.arch_f32("rope.freq_base_swa").unwrap_or(rope_base);
            s.rope_freq_scale_swa = rope_freq_scale;
        }
        "gemma3" => {
            s.embd_scale = Some((n_embd as f32).sqrt());
            s.q_scale = Some(gemma_q_scale(n_layer == 62));
            s.activation = Activation::GeluF16;
            s.post_norms = true;
            s.final_softcap = gguf
                .arch_f32("final_logit_softcapping")
                .filter(|&c| c != 0.0);
            if let Some(w) = gguf
                .arch_usize("attention.sliding_window")
                .filter(|&w| w > 0)
            {
                s.swa_window = w;
                s.swa_layers = swa_pattern(n_layer, swa_period(6)?);
                s.rope_base_swa = gguf.arch_f32("rope.freq_base_swa").unwrap_or(10000.0);
                s.rope_freq_scale_swa = 1.0;
            }
        }
        other => bail!("no architecture description for '{}'", other),
    }
    for cap in [s.attn_softcap, s.final_softcap].into_iter().flatten() {
        if !(cap.is_finite() && cap > 0.0) {
            bail!("invalid logit soft-capping value {}", cap);
        }
    }
    Ok(s)
}

fn add_bias(x: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for row in x.chunks_exact_mut(b.len()) {
            for (v, bi) in row.iter_mut().zip(b.iter()) {
                *v += bi;
            }
        }
    }
}

/// Precomputed rotation angles for the positions of one eval chunk.
struct RopeTable {
    kind: RopeKind,
    n_dims: usize,
    /// `[token][n_dims / 2]` (cos, sin)
    cos_sin: Vec<(f32, f32)>,
}

impl RopeTable {
    fn new(
        p: &ModelParams,
        base: f32,
        freq_scale: f32,
        freq_factors: &[f32],
        pos0: usize,
        t: usize,
    ) -> Self {
        let half = p.rope_dims / 2;
        // Same recurrence as ggml (`theta *= theta_scale` in f32), so angles
        // match the reference bit-for-bit.
        let theta_scale = base.powf(-2.0 / p.rope_dims as f32);
        let mscale = p.rope_attn_factor;
        let mut cos_sin = Vec::with_capacity(t * half);
        for ti in 0..t {
            let mut theta = (pos0 + ti) as f32;
            for i in 0..half {
                // (theta / factor) * scale, in ggml's order of operations
                let ff = freq_factors.get(i).copied().unwrap_or(1.0);
                let a = freq_scale * (theta / ff);
                cos_sin.push((a.cos() * mscale, a.sin() * mscale));
                theta *= theta_scale;
            }
        }
        Self {
            kind: p.rope_kind,
            n_dims: p.rope_dims,
            cos_sin,
        }
    }

    #[inline]
    fn apply(&self, head: &mut [f32], ti: usize) {
        let half = self.n_dims / 2;
        let cs = &self.cos_sin[ti * half..(ti + 1) * half];
        match self.kind {
            RopeKind::Norm => {
                for (i, &(c, s)) in cs.iter().enumerate() {
                    let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                    head[2 * i] = x0 * c - x1 * s;
                    head[2 * i + 1] = x0 * s + x1 * c;
                }
            }
            RopeKind::Neox => {
                for (i, &(c, s)) in cs.iter().enumerate() {
                    let (x0, x1) = (head[i], head[i + half]);
                    head[i] = x0 * c - x1 * s;
                    head[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

fn tensor_range(t: &TensorInfo, data_offset: usize, map_len: usize) -> Result<(usize, usize)> {
    let start = data_offset
        .checked_add(t.offset as usize)
        .ok_or_else(|| anyhow::anyhow!("tensor '{}' offset overflows", t.name))?;
    let end = start
        .checked_add(t.size_bytes as usize)
        .ok_or_else(|| anyhow::anyhow!("tensor '{}' size overflows", t.name))?;
    if end > map_len {
        bail!("tensor '{}' extends past the end of the file", t.name);
    }
    Ok((start, end))
}

fn make_matrix(
    t: &TensorInfo,
    data_offset: usize,
    map_len: usize,
    rows: Option<usize>,
    cols: Option<usize>,
) -> Result<QMatrix> {
    if t.dimensions.len() != 2 {
        bail!(
            "tensor '{}' is not a matrix (shape {:?})",
            t.name,
            t.dimensions
        );
    }
    // GGUF lists the innermost dimension first: [cols, rows].
    let (c, r) = (t.dimensions[0] as usize, t.dimensions[1] as usize);
    if let Some(rows) = rows {
        if r != rows {
            bail!("tensor '{}' has {} rows, expected {}", t.name, r, rows);
        }
    }
    if let Some(cols) = cols {
        if c != cols {
            bail!("tensor '{}' has {} columns, expected {}", t.name, c, cols);
        }
    }
    if !quant::is_supported(t.dtype) {
        bail!(
            "tensor '{}' uses quantization {:?}, which is not supported yet",
            t.name,
            t.dtype
        );
    }
    // Rows are quantized independently, so a row is a whole number of blocks.
    let row_bytes = quant::byte_len(t.dtype, c)
        .with_context(|| format!("tensor '{}' has a row size the engine cannot index", t.name))?;
    let (start, end) = tensor_range(t, data_offset, map_len)?;
    if r.checked_mul(row_bytes) != Some(end - start) {
        bail!("tensor '{}' has an inconsistent byte size", t.name);
    }
    Ok(QMatrix {
        dtype: t.dtype,
        shard: t.shard,
        offset: start,
        rows: r,
        cols: c,
        row_bytes,
        lora: Vec::new(),
    })
}

/// Attach the LoRA terms of every adapter that targets `name` to `m`,
/// checking shapes like llama.cpp does.
fn attach_lora<'a>(
    m: &mut QMatrix,
    name: &'a str,
    adapters: &[LoraAdapter],
    used: &mut HashSet<(usize, &'a str)>,
) -> Result<()> {
    for (ai, a) in adapters.iter().enumerate() {
        let Some(w) = a.weights.get(name) else {
            continue;
        };
        if name == "token_embd.weight" {
            // llama.cpp applies embedding adapters through a separate lookup
            // path with a transposed layout; not implemented here.
            bail!(
                "LoRA adapter {}: adapters for token_embd.weight are not supported",
                a.path.display()
            );
        }
        if w.n_in != m.cols || w.n_out != m.rows {
            bail!(
                "LoRA adapter {}: tensor '{}' has incorrect shape (adapter {}x{}, model {}x{})",
                a.path.display(),
                name,
                w.n_out,
                w.n_in,
                m.rows,
                m.cols
            );
        }
        m.lora.push((w.clone(), w.factor(a.alpha, a.scale)));
        used.insert((ai, name));
    }
    Ok(())
}

fn read_vector(t: &TensorInfo, map: &[u8], data_offset: usize, len: usize) -> Result<Vec<f32>> {
    let n: u64 = t.dimensions.iter().product();
    if n as usize != len {
        bail!("tensor '{}' has {} elements, expected {}", t.name, n, len);
    }
    let (start, end) = tensor_range(t, data_offset, map.len())?;
    quant::dequantize_vec(t.dtype, &map[start..end], len)
        .with_context(|| format!("cannot read tensor '{}'", t.name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..100).map(|i| i as f32 * 0.25 - 3.0).collect();
        let b: Vec<f32> = (0..100).map(|i| 1.0 - i as f32 * 0.125).collect();
        let naive: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-2 * naive.abs().max(1.0));
    }

    #[test]
    fn rope_position_zero_is_identity() {
        let p = ModelParams {
            arch: "llama".into(),
            n_layer: 1,
            n_embd: 8,
            n_head: 2,
            n_head_kv: 2,
            head_dim: 4,
            n_ctx: 8,
            n_vocab: 4,
            norm_eps: 1e-5,
            rope_kind: RopeKind::Norm,
            rope_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_dims: 4,
            rope_freq_factors: Vec::new(),
            rope_attn_factor: 1.0,
            arch_spec: ArchSpec::llama(),
        };
        let table = RopeTable::new(&p, p.rope_base, 1.0, &[], 0, 2);
        let mut h = [1.0f32, 2.0, 3.0, 4.0];
        table.apply(&mut h, 0);
        assert_eq!(h, [1.0, 2.0, 3.0, 4.0]);
        // Position 1 rotates the first pair by 1 radian.
        table.apply(&mut h, 1);
        let (c, s) = (1.0f32.cos(), 1.0f32.sin());
        assert!((h[0] - (1.0 * c - 2.0 * s)).abs() < 1e-6);
        assert!((h[1] - (1.0 * s + 2.0 * c)).abs() < 1e-6);
    }

    #[test]
    fn rope_neox_pairs_are_offset_by_half() {
        let mut p = ModelParams {
            arch: "qwen2".into(),
            n_layer: 1,
            n_embd: 8,
            n_head: 2,
            n_head_kv: 2,
            head_dim: 4,
            n_ctx: 8,
            n_vocab: 4,
            norm_eps: 1e-6,
            rope_kind: RopeKind::Neox,
            rope_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_dims: 4,
            rope_freq_factors: Vec::new(),
            rope_attn_factor: 1.0,
            arch_spec: ArchSpec::llama(),
        };
        let mut h = [1.0f32, 0.0, 0.0, 0.0];
        RopeTable::new(&p, p.rope_base, 1.0, &[], 1, 1).apply(&mut h, 0);
        // Element 0 pairs with element 2, not element 1.
        assert!((h[0] - 1.0f32.cos()).abs() < 1e-6);
        assert_eq!(h[1], 0.0);
        assert!((h[2] - 1.0f32.sin()).abs() < 1e-6);
        p.rope_kind = RopeKind::Norm;
        let mut h = [1.0f32, 0.0, 0.0, 0.0];
        RopeTable::new(&p, p.rope_base, 1.0, &[], 1, 1).apply(&mut h, 0);
        assert!((h[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn swa_pattern_marks_every_nth_layer_global() {
        // Gemma 3: period 6, layers 5 and 11 are global.
        let p = swa_pattern(12, 6);
        let global: Vec<usize> = (0..12).filter(|&i| !p[i]).collect();
        assert_eq!(global, vec![5, 11]);
        // Gemma 2: period 2, odd layers are global.
        assert_eq!(swa_pattern(4, 2), vec![true, false, true, false]);
        // Period 1: no local layers; period 0: all local.
        assert_eq!(swa_pattern(3, 1), vec![false; 3]);
        assert_eq!(swa_pattern(3, 0), vec![true; 3]);
    }

    #[test]
    fn sliding_window_masks_keys_at_distance_window() {
        // Without a window every earlier position is visible.
        assert_eq!(attn_window_start(100, None), 0);
        // Key p is masked when q - p >= window: with window 4, query 10 sees
        // keys 7..=10.
        assert_eq!(attn_window_start(10, Some(4)), 7);
        assert_eq!(attn_window_start(3, Some(4)), 0);
        assert_eq!(attn_window_start(4, Some(4)), 1);
        // A query always sees at least itself.
        assert_eq!(attn_window_start(9, Some(1)), 9);
    }

    #[test]
    fn softcap_bounds_values() {
        assert_eq!(softcap(0.0, 30.0), 0.0);
        assert!((softcap(1.0, 50.0) - 50.0 * (1.0f32 / 50.0).tanh()).abs() < 1e-6);
        assert!(softcap(1e6, 30.0) <= 30.0);
        assert!(softcap(-1e6, 30.0) >= -30.0);
        // Near zero it is (almost) the identity.
        assert!((softcap(0.01, 30.0) - 0.01).abs() < 1e-7);
    }

    #[test]
    fn geglu_matches_ggml_table_semantics() {
        // Outside (-10, 10) the table is bypassed.
        assert_eq!(geglu(-10.0, 3.0), 0.0);
        assert_eq!(geglu(-50.0, 3.0), 0.0);
        assert_eq!(geglu(10.0, 0.5), 5.0);
        assert_eq!(geglu(0.0, 7.0), 0.0);
        // Inside, the result is gelu(f16(x)) rounded to f16, times g.
        for &x in &[-3.7f32, -0.3, 0.1234, 1.0, 2.5, 9.99] {
            let xh = half::f16::from_f32(x).to_f32();
            let expect = half::f16::from_f32(gelu_f32(xh)).to_f32() * 2.0;
            assert_eq!(geglu(x, 2.0), expect);
            // and close to the exact tanh-GELU
            assert!((geglu(x, 1.0) - gelu_f32(x)).abs() < 1e-2 * x.abs().max(1.0));
        }
        assert!((gelu_f32(1.0) - 0.841_192).abs() < 1e-5);
    }

    #[test]
    fn rope_attn_factor_scales_rotation() {
        let mut p = ModelParams {
            arch: "phi3".into(),
            n_layer: 1,
            n_embd: 4,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 4,
            n_ctx: 8,
            n_vocab: 4,
            norm_eps: 1e-5,
            rope_kind: RopeKind::Neox,
            rope_base: 10000.0,
            rope_freq_scale: 1.0,
            rope_dims: 4,
            rope_freq_factors: Vec::new(),
            rope_attn_factor: 2.0,
            arch_spec: ArchSpec::llama(),
        };
        let mut h = [1.0f32, 0.0, 0.0, 0.0];
        RopeTable::new(&p, p.rope_base, 1.0, &[], 0, 1).apply(&mut h, 0);
        assert_eq!(h, [2.0, 0.0, 0.0, 0.0]);
        // Frequency factors divide the angle.
        p.rope_attn_factor = 1.0;
        let mut h = [1.0f32, 0.0, 0.0, 0.0];
        RopeTable::new(&p, p.rope_base, 1.0, &[2.0, 1.0], 1, 1).apply(&mut h, 0);
        assert!((h[0] - 0.5f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_normalizes() {
        let mut x = vec![3.0f32, 4.0];
        rms_norm(&mut x, &[1.0, 1.0], 0.0);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 2.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-6);
    }
}
