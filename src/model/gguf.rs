//! GGUF file format parser
//! Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md

use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian

/// GGUF tensor types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ1S,
    IQ4NL,
    IQ3S,
    IQ2S,
    IQ4XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1M,
    BF16,
    TQ1_0,
    TQ2_0,
    MXFP4,
    Unknown(u32),
}

impl GgmlType {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            x => Self::Unknown(x),
        }
    }

    /// `(elements per block, bytes per block)` for this type, or `None` when
    /// the type id is unknown. Values match the `static_assert`s on the block
    /// structs in ggml's `ggml-common.h`.
    pub fn block_layout(&self) -> Option<(usize, usize)> {
        Some(match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::BF16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ3XXS => (256, 98),
            Self::IQ1S => (256, 50),
            Self::IQ4NL => (32, 18),
            Self::IQ3S => (256, 110),
            Self::IQ2S => (256, 82),
            Self::IQ4XS => (256, 136),
            Self::IQ1M => (256, 56),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::MXFP4 => (32, 17),
            Self::Unknown(_) => return None,
        })
    }

    /// Elements per block (1 for unknown types).
    pub fn block_size(&self) -> usize {
        self.block_layout().map(|l| l.0).unwrap_or(1)
    }

    /// Bytes per block (0 for unknown types).
    pub fn type_size(&self) -> usize {
        self.block_layout().map(|l| l.1).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
    Array(Vec<MetadataValue>),
}

impl fmt::Display for MetadataValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UInt8(v) => write!(f, "{}", v),
            Self::Int8(v) => write!(f, "{}", v),
            Self::UInt16(v) => write!(f, "{}", v),
            Self::Int16(v) => write!(f, "{}", v),
            Self::UInt32(v) => write!(f, "{}", v),
            Self::Int32(v) => write!(f, "{}", v),
            Self::Float32(v) => write!(f, "{}", v),
            Self::Bool(v) => write!(f, "{}", v),
            Self::String(v) => write!(f, "{}", v),
            Self::UInt64(v) => write!(f, "{}", v),
            Self::Int64(v) => write!(f, "{}", v),
            Self::Float64(v) => write!(f, "{}", v),
            Self::Array(v) => write!(f, "[array of {} elements]", v.len()),
        }
    }
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::UInt32(v) => Some(*v),
            Self::Int32(v) => Some(*v as u32),
            Self::UInt64(v) => Some(*v as u32),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt64(v) => Some(*v),
            Self::UInt32(v) => Some(*v as u64),
            Self::UInt16(v) => Some(*v as u64),
            Self::UInt8(v) => Some(*v as u64),
            Self::Int32(v) if *v >= 0 => Some(*v as u64),
            Self::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(v) => Some(*v),
            Self::Float64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_string(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64, // offset from start of data section
    pub size_bytes: u64,
}

pub struct GgufFile {
    pub header: GgufHeader,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64, // absolute file offset where tensor data begins
    pub file_size: u64,
    /// tensor name → index into `tensors`
    tensor_index: HashMap<String, usize>,
}

/// Upper bounds that keep a corrupt or hostile header from driving huge
/// allocations. Real models are far below all of them.
const MAX_TENSORS: u64 = 1 << 20;
const MAX_METADATA_KVS: u64 = 1 << 20;
const MAX_DIMS: u32 = 8;
const MAX_STRING_LEN: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_DEPTH: u32 = 4;

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).context("Failed to open GGUF file")?;
        let file_size = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        Self::parse(&mut reader, file_size)
            .with_context(|| format!("Failed to parse GGUF file {}", path.display()))
    }

    /// Parse a GGUF header from any seekable reader. `file_size` bounds every
    /// length and offset read from the (untrusted) header.
    pub fn parse<R: Read + Seek>(reader: &mut R, file_size: u64) -> Result<Self> {
        let magic = reader.read_u32::<LittleEndian>()?;
        if magic != GGUF_MAGIC {
            bail!(
                "Not a GGUF file (magic: {:#x}, expected {:#x})",
                magic,
                GGUF_MAGIC
            );
        }

        let version = reader.read_u32::<LittleEndian>()?;
        if !(2..=3).contains(&version) {
            bail!("Unsupported GGUF version: {} (supported: 2-3)", version);
        }

        let tensor_count = reader.read_u64::<LittleEndian>()?;
        let metadata_kv_count = reader.read_u64::<LittleEndian>()?;
        if tensor_count > MAX_TENSORS {
            bail!("Implausible tensor count: {}", tensor_count);
        }
        if metadata_kv_count > MAX_METADATA_KVS {
            bail!("Implausible metadata count: {}", metadata_kv_count);
        }

        let header = GgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
        };

        let mut metadata = HashMap::new();
        for _ in 0..metadata_kv_count {
            let key = read_gguf_string(reader, file_size)?;
            let value = read_metadata_value(reader, file_size)?;
            metadata.insert(key, value);
        }

        if let Some(n) = metadata.get("split.count").and_then(|v| v.as_u64()) {
            if n > 1 {
                bail!(
                    "Split GGUF files ({} parts) are not supported yet; merge them with \
                     `llama-gguf-split --merge` first",
                    n
                );
            }
        }

        // Do not pre-allocate from the untrusted count: grow as entries parse.
        let mut tensors = Vec::new();
        let mut tensor_index = HashMap::new();
        for _ in 0..tensor_count {
            let name = read_gguf_string(reader, file_size)?;
            let n_dims = reader.read_u32::<LittleEndian>()?;
            if n_dims > MAX_DIMS {
                bail!(
                    "Tensor '{}' has {} dimensions (max {})",
                    name,
                    n_dims,
                    MAX_DIMS
                );
            }
            let mut dimensions = Vec::with_capacity(n_dims as usize);
            let mut n_elements: u64 = 1;
            for _ in 0..n_dims {
                let d = reader.read_u64::<LittleEndian>()?;
                n_elements = n_elements
                    .checked_mul(d)
                    .ok_or_else(|| anyhow::anyhow!("Tensor '{}' element count overflows", name))?;
                dimensions.push(d);
            }
            let type_id = reader.read_u32::<LittleEndian>()?;
            let dtype = GgmlType::from_u32(type_id);
            let offset = reader.read_u64::<LittleEndian>()?;

            let (block_size, type_size) = dtype.block_layout().ok_or_else(|| {
                anyhow::anyhow!("Tensor '{}' has unknown tensor type id {}", name, type_id)
            })?;
            let n_blocks = n_elements.div_ceil(block_size as u64);
            let size_bytes = n_blocks
                .checked_mul(type_size as u64)
                .ok_or_else(|| anyhow::anyhow!("Tensor '{}' byte size overflows", name))?;

            tensor_index.insert(name.clone(), tensors.len());
            tensors.push(TensorInfo {
                name,
                dimensions,
                dtype,
                offset,
                size_bytes,
            });
        }

        // Data section starts at aligned position after header
        let current_pos = reader.stream_position()?;
        let alignment = match metadata.get("general.alignment") {
            Some(v) => v
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("general.alignment is not an integer"))?,
            None => 32,
        };
        if alignment == 0 || alignment > (1 << 30) {
            bail!("Invalid general.alignment: {}", alignment);
        }
        let data_offset = current_pos
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| anyhow::anyhow!("Data offset overflows"))?;
        // A file with no tensors need not be padded out to the data section.
        if tensor_count > 0 && data_offset > file_size {
            bail!(
                "Data section offset {} is beyond the end of the file ({} bytes)",
                data_offset,
                file_size
            );
        }

        for t in &tensors {
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|v| v.checked_add(t.size_bytes));
            match end {
                Some(end) if end <= file_size => {}
                _ => bail!(
                    "Tensor '{}' (offset {}, {} bytes) extends past the end of the file \
                     ({} bytes); the file is truncated or corrupt",
                    t.name,
                    t.offset,
                    t.size_bytes,
                    file_size
                ),
            }
        }

        Ok(GgufFile {
            header,
            metadata,
            tensors,
            data_offset,
            file_size,
            tensor_index,
        })
    }

    /// Get model architecture name
    pub fn architecture(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_string())
            .unwrap_or("unknown")
    }

    fn arch_u32(&self, suffix: &str) -> Option<u32> {
        self.metadata
            .get(&format!("{}.{}", self.architecture(), suffix))
            .and_then(|v| v.as_u32())
    }

    /// Architecture-scoped float metadata, e.g. `arch_f32("rope.freq_base")`.
    pub fn arch_f32(&self, suffix: &str) -> Option<f32> {
        self.metadata
            .get(&format!("{}.{}", self.architecture(), suffix))
            .and_then(|v| v.as_f32())
    }

    /// Architecture-scoped integer metadata, e.g. `arch_usize("rope.dimension_count")`.
    pub fn arch_usize(&self, suffix: &str) -> Option<usize> {
        self.arch_u32(suffix).map(|v| v as usize)
    }

    /// Get number of layers
    pub fn n_layers(&self) -> u32 {
        self.arch_u32("block_count").unwrap_or(0)
    }

    /// Get embedding dimension
    pub fn n_embd(&self) -> u32 {
        self.arch_u32("embedding_length").unwrap_or(0)
    }

    /// Get number of attention heads
    pub fn n_head(&self) -> u32 {
        self.arch_u32("attention.head_count").unwrap_or(0)
    }

    /// Get number of KV heads
    pub fn n_head_kv(&self) -> u32 {
        self.arch_u32("attention.head_count_kv")
            .unwrap_or(self.n_head())
    }

    /// Get context length
    pub fn n_ctx(&self) -> u32 {
        self.arch_u32("context_length").unwrap_or(2048)
    }

    /// Get vocab size
    pub fn vocab_size(&self) -> u32 {
        self.metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                MetadataValue::Array(arr) => Some(arr.len() as u32),
                _ => None,
            })
            .unwrap_or(0)
    }

    /// Get number of experts (0 if not a MoE model)
    pub fn n_experts(&self) -> u32 {
        self.arch_u32("expert_count").unwrap_or(0)
    }

    /// Get number of experts used per token (0 if not MoE)
    pub fn n_experts_used(&self) -> u32 {
        self.arch_u32("expert_used_count").unwrap_or(0)
    }

    /// Check if this is a Mixture of Experts model
    pub fn is_moe(&self) -> bool {
        self.n_experts() > 0 && self.n_experts_used() > 0
    }

    /// Find tensor by name
    pub fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Get tensors for a specific layer
    pub fn layer_tensors(&self, layer_idx: u32) -> Vec<&TensorInfo> {
        let prefix = format!("blk.{}.", layer_idx);
        self.tensors
            .iter()
            .filter(|t| t.name.starts_with(&prefix))
            .collect()
    }

    /// Calculate total size of a layer's tensors
    pub fn layer_size(&self, layer_idx: u32) -> u64 {
        self.layer_tensors(layer_idx)
            .iter()
            .map(|t| t.size_bytes)
            .sum()
    }

    /// Get a u32 metadata value by key
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }

    /// Get a f32 metadata value by key
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    /// Get a string metadata value by key
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_string())
    }

    /// Get a bool metadata value by key
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key) {
            Some(MetadataValue::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    /// Get all tensor names
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.iter().map(|t| t.name.clone()).collect()
    }
}

fn read_gguf_string<R: Read>(reader: &mut R, file_size: u64) -> Result<String> {
    let len = reader.read_u64::<LittleEndian>()?;
    if len > MAX_STRING_LEN || len > file_size {
        bail!("String too long: {} bytes", len);
    }
    let mut buf = vec![0u8; len as usize];
    reader.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_metadata_value<R: Read>(reader: &mut R, file_size: u64) -> Result<MetadataValue> {
    let value_type = reader.read_u32::<LittleEndian>()?;
    read_metadata_value_typed(reader, value_type, file_size, 0)
}

fn read_metadata_value_typed<R: Read>(
    reader: &mut R,
    value_type: u32,
    file_size: u64,
    depth: u32,
) -> Result<MetadataValue> {
    match value_type {
        0 => Ok(MetadataValue::UInt8(reader.read_u8()?)),
        1 => Ok(MetadataValue::Int8(reader.read_i8()?)),
        2 => Ok(MetadataValue::UInt16(reader.read_u16::<LittleEndian>()?)),
        3 => Ok(MetadataValue::Int16(reader.read_i16::<LittleEndian>()?)),
        4 => Ok(MetadataValue::UInt32(reader.read_u32::<LittleEndian>()?)),
        5 => Ok(MetadataValue::Int32(reader.read_i32::<LittleEndian>()?)),
        6 => Ok(MetadataValue::Float32(reader.read_f32::<LittleEndian>()?)),
        7 => Ok(MetadataValue::Bool(reader.read_u8()? != 0)),
        8 => Ok(MetadataValue::String(read_gguf_string(reader, file_size)?)),
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                bail!("Metadata arrays nested too deeply");
            }
            let elem_type = reader.read_u32::<LittleEndian>()?;
            let count = reader.read_u64::<LittleEndian>()?;
            // Every element takes at least one byte, so a count larger than
            // the file is corrupt. Do not pre-allocate from it either.
            if count > file_size {
                bail!("Implausible metadata array length: {}", count);
            }
            let mut values = Vec::new();
            for _ in 0..count {
                values.push(read_metadata_value_typed(
                    reader,
                    elem_type,
                    file_size,
                    depth + 1,
                )?);
            }
            Ok(MetadataValue::Array(values))
        }
        10 => Ok(MetadataValue::UInt64(reader.read_u64::<LittleEndian>()?)),
        11 => Ok(MetadataValue::Int64(reader.read_i64::<LittleEndian>()?)),
        12 => Ok(MetadataValue::Float64(reader.read_f64::<LittleEndian>()?)),
        _ => bail!("Unknown metadata value type: {}", value_type),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn header(tensors: u64, kvs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&tensors.to_le_bytes());
        b.extend_from_slice(&kvs.to_le_bytes());
        b
    }

    fn push_str(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    fn parse(bytes: &[u8]) -> Result<GgufFile> {
        GgufFile::parse(&mut Cursor::new(bytes), bytes.len() as u64)
    }

    #[test]
    fn block_sizes_match_ggml() {
        assert_eq!(GgmlType::Q3K.block_layout(), Some((256, 110)));
        assert_eq!(GgmlType::IQ4XS.block_layout(), Some((256, 136)));
        assert_eq!(GgmlType::Q8_1.block_layout(), Some((32, 36)));
        assert_eq!(GgmlType::Q4K.block_layout(), Some((256, 144)));
        assert_eq!(GgmlType::Q5K.block_layout(), Some((256, 176)));
        assert_eq!(GgmlType::Q6K.block_layout(), Some((256, 210)));
        assert_eq!(GgmlType::IQ1S.block_layout(), Some((256, 50)));
        assert_eq!(GgmlType::IQ1M.block_layout(), Some((256, 56)));
        assert_eq!(GgmlType::Unknown(77).block_layout(), None);
    }

    #[test]
    fn empty_file_parses() {
        let g = parse(&header(0, 0)).unwrap();
        assert_eq!(g.tensors.len(), 0);
    }

    #[test]
    fn huge_counts_are_rejected_without_allocating() {
        assert!(parse(&header(u64::MAX, 0)).is_err());
        assert!(parse(&header(0, u64::MAX)).is_err());
    }

    #[test]
    fn zero_alignment_is_rejected() {
        let mut b = header(0, 1);
        push_str(&mut b, "general.alignment");
        b.extend_from_slice(&4u32.to_le_bytes()); // u32
        b.extend_from_slice(&0u32.to_le_bytes());
        assert!(parse(&b).is_err());
    }

    #[test]
    fn huge_array_length_is_rejected() {
        let mut b = header(0, 1);
        push_str(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes()); // array
        b.extend_from_slice(&0u32.to_le_bytes()); // of u8
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse(&b).is_err());
    }

    #[test]
    fn tensor_past_end_of_file_is_rejected() {
        let mut b = header(1, 0);
        push_str(&mut b, "w");
        b.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        b.extend_from_slice(&1024u64.to_le_bytes()); // dim
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
        assert!(parse(&b).is_err());
    }

    #[test]
    fn dimension_overflow_is_rejected() {
        let mut b = header(1, 0);
        push_str(&mut b, "w");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        assert!(parse(&b).is_err());
    }

    #[test]
    fn unknown_tensor_type_is_rejected() {
        let mut b = header(1, 0);
        push_str(&mut b, "w");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&999u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        assert!(parse(&b).is_err());
    }
}
