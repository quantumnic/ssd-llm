//! Inference engine: a transformer forward pass that computes directly on the
//! memory-mapped, still-quantized GGUF weights.
//!
//! Design points:
//!
//! * Weights are never copied into f32 caches. A tensor is a byte range of the
//!   mmap; each matrix row is dequantized into a small per-thread scratch
//!   buffer right before its dot product. Resident memory is therefore the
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
use crate::model::quant;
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
    /// (Llama 3.1+ long-context scaling). Empty when the model has none.
    pub rope_freq_factors: Vec<f32>,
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

        // Row-major temp [rows][t], then transpose into [t][rows].
        let mut tmp = vec![0.0f32; rows * t];
        tmp.par_chunks_mut(rows_per_task * t)
            .enumerate()
            .for_each_init(
                || vec![0.0f32; cols],
                |scratch, (ci, chunk)| {
                    let r0 = ci * rows_per_task;
                    for (i, o) in chunk.chunks_exact_mut(t).enumerate() {
                        let w = self.row_f32(data, f32_rows, r0 + i, scratch);
                        for (ti, ot) in o.iter_mut().enumerate() {
                            *ot = dot(w, &x[ti * cols..(ti + 1) * cols]);
                        }
                    }
                },
            );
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
            "qwen2" | "qwen3" => RopeKind::Neox,
            other => bail!(
                "model architecture '{}' is not supported yet (supported: llama, qwen2, qwen3)",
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

            let wq = matrix(&p("attn_q.weight"), Some(q_dim), Some(n_embd))?;
            let wk = matrix(&p("attn_k.weight"), Some(kv_dim), Some(n_embd))?;
            let wv = matrix(&p("attn_v.weight"), Some(kv_dim), Some(n_embd))?;
            let wo = matrix(&p("attn_output.weight"), Some(n_embd), Some(q_dim))?;
            let w_gate = matrix(&p("ffn_gate.weight"), None, Some(n_embd))?;
            let n_ff = w_gate.rows;
            let w_up = matrix(&p("ffn_up.weight"), Some(n_ff), Some(n_embd))?;
            let w_down = matrix(&p("ffn_down.weight"), Some(n_embd), Some(n_ff))?;

            let attn_norm = vector(&p("attn_norm.weight"), n_embd)?;
            let ffn_norm = vector(&p("ffn_norm.weight"), n_embd)?;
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
                ffn_norm,
                w_gate,
                w_up,
                w_down,
                spans,
            });
        }

        // Llama 3.1+ stores per-frequency RoPE divisors as a tensor.
        let rope_freq_factors = match gguf.find_tensor("rope_freqs.weight") {
            Some(t) => {
                let (map, data_offset) = loc(t);
                let f = read_vector(t, map, data_offset, rope_dims / 2)?;
                if f.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                    bail!("rope_freqs.weight contains non-positive or non-finite factors");
                }
                f
            }
            None => Vec::new(),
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
            .filter(|n| *n != "rope_freqs.weight")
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
            n_ctx: gguf.n_ctx() as usize,
            n_vocab,
            norm_eps: gguf
                .arch_f32("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-5),
            rope_kind,
            rope_base: gguf.arch_f32("rope.freq_base").unwrap_or(10000.0),
            rope_freq_scale,
            rope_dims,
            rope_freq_factors,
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

        let rope = RopeTable::new(p, pos0, t);
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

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

            for ti in 0..t {
                for h in q[ti * q_dim..(ti + 1) * q_dim].chunks_exact_mut(head_dim) {
                    rope.apply(h, ti);
                }
                for h in k[ti * kv_dim..(ti + 1) * kv_dim].chunks_exact_mut(head_dim) {
                    rope.apply(h, ti);
                }
            }

            session.keys[li].extend_from_slice(&k);
            session.values[li].extend_from_slice(&v);
            let keys = &session.keys[li];
            let values = &session.values[li];

            // One task per (token, head). Token `ti` sees positions 0..=pos0+ti.
            attn.par_chunks_mut(head_dim).enumerate().for_each_init(
                Vec::new,
                |scores: &mut Vec<f32>, (idx, out)| {
                    let ti = idx / p.n_head;
                    let h = idx % p.n_head;
                    let kvh = h / group;
                    let n_pos = pos0 + ti + 1;
                    let qh = &q[ti * q_dim + h * head_dim..ti * q_dim + (h + 1) * head_dim];

                    scores.clear();
                    let mut max = f32::NEG_INFINITY;
                    for pos in 0..n_pos {
                        let o = pos * kv_dim + kvh * head_dim;
                        let s = dot(qh, &keys[o..o + head_dim]) * attn_scale;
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
                    for (pos, &w) in scores.iter().enumerate() {
                        let o = pos * kv_dim + kvh * head_dim;
                        axpy(out, w * inv, &values[o..o + head_dim]);
                    }
                },
            );

            self.mm(&layer.wo, &attn, t, &mut proj);
            add_bias(&mut proj, layer.bo.as_deref());
            for (xi, pi) in x.iter_mut().zip(proj.iter()) {
                *xi += pi;
            }

            // ---- feed-forward (SwiGLU) ----
            xn.copy_from_slice(&x);
            xn.par_chunks_mut(n_embd)
                .for_each(|c| rms_norm(c, &layer.ffn_norm, p.norm_eps));

            let n_ff = layer.w_gate.rows;
            let mut gate = vec![0.0f32; t * n_ff];
            let mut up = vec![0.0f32; t * n_ff];
            self.mm(&layer.w_gate, &xn, t, &mut gate);
            self.mm(&layer.w_up, &xn, t, &mut up);
            for (g, u) in gate.iter_mut().zip(up.iter()) {
                *g = silu(*g) * u;
            }
            self.mm(&layer.w_down, &gate, t, &mut proj);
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
                Ok(logits)
            }
            Output::AllLogits => {
                x.par_chunks_mut(n_embd)
                    .for_each(|c| rms_norm(c, &self.output_norm, p.norm_eps));
                let mut logits = vec![0.0f32; t * p.n_vocab];
                self.mm(&self.output, &x, t, &mut logits);
                Ok(logits)
            }
        }
    }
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
    fn new(p: &ModelParams, pos0: usize, t: usize) -> Self {
        let half = p.rope_dims / 2;
        // Same recurrence as ggml (`theta *= theta_scale` in f32), so angles
        // match the reference bit-for-bit.
        let theta_scale = p.rope_base.powf(-2.0 / p.rope_dims as f32);
        let mut cos_sin = Vec::with_capacity(t * half);
        for ti in 0..t {
            let mut theta = (pos0 + ti) as f32;
            for i in 0..half {
                // (theta / factor) * scale, in ggml's order of operations
                let ff = p.rope_freq_factors.get(i).copied().unwrap_or(1.0);
                let a = theta / ff * p.rope_freq_scale;
                cos_sin.push((a.cos(), a.sin()));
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
        };
        let table = RopeTable::new(&p, 0, 2);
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
        };
        let mut h = [1.0f32, 0.0, 0.0, 0.0];
        RopeTable::new(&p, 1, 1).apply(&mut h, 0);
        // Element 0 pairs with element 2, not element 1.
        assert!((h[0] - 1.0f32.cos()).abs() < 1e-6);
        assert_eq!(h[1], 0.0);
        assert!((h[2] - 1.0f32.sin()).abs() < 1e-6);
        p.rope_kind = RopeKind::Norm;
        let mut h = [1.0f32, 0.0, 0.0, 0.0];
        RopeTable::new(&p, 1, 1).apply(&mut h, 0);
        assert!((h[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_normalizes() {
        let mut x = vec![3.0f32, 4.0];
        rms_norm(&mut x, &[1.0, 1.0], 0.0);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 2.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-6);
    }
}
