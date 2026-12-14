//! Async SSD → RAM streaming engine with prefetching

use crate::model::cache::CachedLayer;
use crate::model::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::model::loader::MmapLoader;
use anyhow::Result;
use std::collections::HashMap;
use std::path::Path;

use tracing::{debug, info};

/// SSD streaming engine that loads tensor data on-demand via mmap
pub struct SsdStreamer {
    loader: MmapLoader,
    budget: usize,
}

impl SsdStreamer {
    pub fn new(path: &Path, budget: usize) -> Result<Self> {
        // We need to parse the GGUF header to get data_offset
        let gguf = GgufFile::open(path)?;
        if gguf.shard_count() > 1 {
            anyhow::bail!(
                "{} is a split model; the SSD streamer reads single files only",
                path.display()
            );
        }
        let loader = MmapLoader::new(path, gguf.data_offset)?;

        info!(
            "SSD Streamer initialized: file={:.2}GB, budget={:.2}GB",
            loader.file_size() as f64 / (1024.0 * 1024.0 * 1024.0),
            budget as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self { loader, budget })
    }

    /// Load a specific tensor's data and dequantize to f32
    pub fn load_tensor_f32(&self, tensor: &TensorInfo) -> Result<Vec<f32>> {
        let data = self
            .loader
            .get_tensor_data(tensor.offset, tensor.size_bytes)?;
        let n_elements: u64 = tensor.dimensions.iter().product();
        dequantize_to_f32(data, &tensor.dtype, n_elements as usize)
    }

    /// Load all tensors for a given layer
    pub fn load_layer(&self, gguf: &GgufFile, layer_idx: u32) -> Result<CachedLayer> {
        let tensors_info = gguf.layer_tensors(layer_idx);
        let mut tensors = HashMap::new();
        let mut total_size = 0usize;

        for ti in &tensors_info {
            let data = self.load_tensor_f32(ti)?;
            total_size += data.len() * std::mem::size_of::<f32>();
            tensors.insert(ti.name.clone(), data);
        }

        debug!(
            "Loaded layer {} ({} tensors, {:.2} MB)",
            layer_idx,
            tensors.len(),
            total_size as f64 / (1024.0 * 1024.0)
        );

        Ok(CachedLayer {
            layer_idx,
            tensors,
            size_bytes: total_size,
        })
    }

    /// Prefetch a layer — issue madvise WILLNEED for all its tensors
    pub fn prefetch_layer(&self, gguf: &GgufFile, layer_idx: u32) {
        for tensor in gguf.layer_tensors(layer_idx) {
            self.loader.prefetch(tensor.offset, tensor.size_bytes);
        }
        debug!("Prefetched layer {} from SSD", layer_idx);
    }

    /// Evict a layer's pages from OS cache
    pub fn evict_layer(&self, gguf: &GgufFile, layer_idx: u32) {
        for tensor in gguf.layer_tensors(layer_idx) {
            self.loader.evict(tensor.offset, tensor.size_bytes);
        }
    }

    /// Load a named tensor directly
    pub fn load_named_tensor_f32(&self, gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
        let tensor = gguf
            .find_tensor(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found: {}", name))?;
        self.load_tensor_f32(tensor)
    }
}

/// Dequantize raw bytes to f32. Unsupported types are an error.
fn dequantize_to_f32(data: &[u8], dtype: &GgmlType, n_elements: usize) -> Result<Vec<f32>> {
    crate::model::quant::dequantize_vec(*dtype, data, n_elements)
}
