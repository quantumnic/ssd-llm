//! LoRA (low-rank adaptation) adapters in llama.cpp's GGUF format.
//!
//! An adapter holds, for some weight matrices `W` of a base model, a pair
//! `<name>.lora_a` / `<name>.lora_b`. The adapted model computes
//! `y = W x + s * B (A x)` with `s = scale * alpha / rank` (or just `scale`
//! when the adapter's alpha is 0), exactly like llama.cpp's runtime LoRA. The
//! quantized base weights are never modified; the engine adds the low-rank
//! term after each affected matrix product.
//!
//! GGUF shapes (innermost dimension first): `lora_a` is `[n_in, rank]`, so its
//! memory holds `rank` rows of `n_in`; `lora_b` is `[rank, n_out]`, `n_out`
//! rows of `rank`.

use crate::inference::engine::dot;
use crate::model::gguf::GgufFile;
use crate::model::quant;
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{info, warn};

/// The low-rank pair for one base matrix.
#[derive(Debug)]
pub struct LoraWeight {
    /// `[rank][n_in]`, row-major
    pub a: Vec<f32>,
    /// `[n_out][rank]`, row-major
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
    pub rank: usize,
}

impl LoraWeight {
    /// Factor applied to `B (A x)`, as llama.cpp's
    /// `llama_adapter_lora_weight::get_scale`.
    pub fn factor(&self, alpha: f32, scale: f32) -> f32 {
        if alpha != 0.0 {
            scale * alpha / self.rank as f32
        } else {
            scale
        }
    }

    /// `out[t] += factor * B (A x[t])` for `t` input vectors of `n_in`
    /// (`out` holds `t` vectors of `n_out`).
    pub fn apply(&self, factor: f32, x: &[f32], t: usize, out: &mut [f32]) {
        let (r, n_in, n_out) = (self.rank, self.n_in, self.n_out);
        debug_assert_eq!(x.len(), t * n_in);
        debug_assert_eq!(out.len(), t * n_out);
        let mut ax = vec![0.0f32; t * r];
        ax.par_chunks_mut(r).enumerate().for_each(|(ti, o)| {
            let xt = &x[ti * n_in..(ti + 1) * n_in];
            for (k, v) in o.iter_mut().enumerate() {
                *v = dot(&self.a[k * n_in..(k + 1) * n_in], xt);
            }
        });
        let rows_per_task = 1024;
        for (ti, o) in out.chunks_exact_mut(n_out).enumerate() {
            let axt = &ax[ti * r..(ti + 1) * r];
            o.par_chunks_mut(rows_per_task)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    for (i, v) in chunk.iter_mut().enumerate() {
                        let row = ci * rows_per_task + i;
                        *v += factor * dot(&self.b[row * r..(row + 1) * r], axt);
                    }
                });
        }
    }
}

/// A LoRA adapter loaded from a GGUF file.
pub struct LoraAdapter {
    pub path: PathBuf,
    /// `general.architecture` of the adapter; must equal the base model's
    pub arch: String,
    /// `adapter.lora.alpha` (0 when absent: the factor is then just `scale`)
    pub alpha: f32,
    /// User multiplier (`--lora-scale`)
    pub scale: f32,
    /// Base tensor name → low-rank pair
    pub weights: BTreeMap<String, Arc<LoraWeight>>,
}

impl LoraAdapter {
    /// Load and validate an adapter the way llama.cpp's
    /// `llama_adapter_lora_init` does. Shapes against the base model are
    /// checked when the engine attaches it.
    pub fn load(path: &Path, scale: f32) -> Result<Self> {
        Self::load_inner(path, scale)
            .with_context(|| format!("Cannot load LoRA adapter {}", path.display()))
    }

    fn load_inner(path: &Path, scale: f32) -> Result<Self> {
        if !scale.is_finite() {
            bail!("invalid LoRA scale {}", scale);
        }
        let gguf = GgufFile::open(path)?;
        if gguf.shard_count() > 1 {
            bail!("split adapter files are not supported");
        }
        match gguf.get_str("general.type") {
            Some("adapter") => {}
            other => bail!(
                "expected general.type to be 'adapter', but got: {}",
                other.unwrap_or("(none)")
            ),
        }
        match gguf.get_str("adapter.type") {
            Some("lora") => {}
            other => bail!(
                "expected adapter.type to be 'lora', but got: {}",
                other.unwrap_or("(none)")
            ),
        }
        if gguf
            .metadata
            .contains_key("adapter.alora.invocation_tokens")
        {
            bail!("activated LoRA (aLoRA) adapters are not supported");
        }
        let arch = gguf
            .get_str("general.architecture")
            .ok_or_else(|| anyhow::anyhow!("adapter has no general.architecture"))?
            .to_string();
        let alpha = gguf.get_f32("adapter.lora.alpha").unwrap_or(0.0);
        if !alpha.is_finite() {
            bail!("invalid adapter.lora.alpha {}", alpha);
        }

        // Pair up tensors by base name, with llama.cpp's naming rules.
        let mut pairs: BTreeMap<String, (Option<usize>, Option<usize>)> = BTreeMap::new();
        for (i, t) in gguf.tensors.iter().enumerate() {
            if let Some(base) = t.name.strip_suffix(".lora_a") {
                pairs.entry(base.to_string()).or_default().0 = Some(i);
            } else if let Some(base) = t.name.strip_suffix(".lora_b") {
                pairs.entry(base.to_string()).or_default().1 = Some(i);
            } else if t.name.ends_with("_norm.weight") {
                // llama.cpp ignores norm vectors in adapters too.
                warn!("LoRA adapter: ignoring tensor '{}'", t.name);
            } else {
                bail!("LoRA tensor '{}' has unexpected suffix", t.name);
            }
        }

        let mut file = File::open(path)?;
        let mut read = |i: usize| -> Result<Vec<f32>> {
            let t = &gguf.tensors[i];
            if t.dimensions.len() != 2 {
                bail!(
                    "LoRA tensor '{}' is not a matrix (shape {:?})",
                    t.name,
                    t.dimensions
                );
            }
            if !quant::is_supported(t.dtype) {
                bail!(
                    "LoRA tensor '{}' has unsupported type {:?}",
                    t.name,
                    t.dtype
                );
            }
            let n = (t.dimensions[0] * t.dimensions[1]) as usize;
            let mut bytes = vec![0u8; t.size_bytes as usize];
            file.seek(SeekFrom::Start(gguf.data_offset + t.offset))?;
            file.read_exact(&mut bytes)?;
            quant::dequantize_vec(t.dtype, &bytes, n)
                .with_context(|| format!("cannot read LoRA tensor '{}'", t.name))
        };

        let mut weights = BTreeMap::new();
        for (base, pair) in pairs {
            let (Some(ia), Some(ib)) = pair else {
                bail!("LoRA tensor pair for '{}' is missing one component", base);
            };
            let (ta, tb) = (&gguf.tensors[ia], &gguf.tensors[ib]);
            let a = read(ia)?;
            let b = read(ib)?;
            // a: [n_in, rank], b: [rank, n_out]
            let (n_in, rank) = (ta.dimensions[0] as usize, ta.dimensions[1] as usize);
            let (b_rank, n_out) = (tb.dimensions[0] as usize, tb.dimensions[1] as usize);
            if rank != b_rank {
                bail!(
                    "lora_a tensor of '{}' is not transposed (rank {} vs {})",
                    base,
                    rank,
                    b_rank
                );
            }
            if rank == 0 {
                bail!("LoRA tensor pair for '{}' has rank 0", base);
            }
            weights.insert(
                base,
                Arc::new(LoraWeight {
                    a,
                    b,
                    n_in,
                    n_out,
                    rank,
                }),
            );
        }
        if weights.is_empty() {
            bail!("adapter contains no lora_a/lora_b tensor pairs");
        }
        info!(
            "LoRA adapter {}: {} matrices, alpha {}, scale {}",
            path.display(),
            weights.len(),
            alpha,
            scale
        );
        Ok(Self {
            path: path.to_path_buf(),
            arch,
            alpha,
            scale,
            weights,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_matches_llama_cpp() {
        let w = LoraWeight {
            a: vec![0.0; 4],
            b: vec![0.0; 4],
            n_in: 2,
            n_out: 2,
            rank: 2,
        };
        assert_eq!(w.factor(8.0, 0.5), 2.0);
        // alpha 0 means "use the scale as is"
        assert_eq!(w.factor(0.0, 0.5), 0.5);
    }

    #[test]
    fn apply_adds_scaled_low_rank_product() {
        // A = [[1, 0, 0], [0, 1, 0]] (rank 2, n_in 3); B = [[2, 0], [0, 3]]
        let w = LoraWeight {
            a: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            b: vec![2.0, 0.0, 0.0, 3.0],
            n_in: 3,
            n_out: 2,
            rank: 2,
        };
        let x = [1.0, 2.0, 5.0, -1.0, 0.5, 7.0];
        let mut out = [10.0, 20.0, 30.0, 40.0];
        w.apply(0.5, &x, 2, &mut out);
        // token 0: A x = [1, 2], B A x = [2, 6]; token 1: [-1, 0.5] → [-2, 1.5]
        assert_eq!(out, [11.0, 23.0, 29.0, 40.75]);
    }
}
