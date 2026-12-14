//! GGUF file format parser
//! Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md

use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};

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
    pub offset: u64, // offset from start of the data section of its shard
    pub size_bytes: u64,
    /// Index into `GgufFile::shards` of the file holding this tensor's data
    /// (always 0 for an unsplit model).
    pub shard: usize,
}

/// One file of a (possibly split) GGUF model.
#[derive(Debug, Clone)]
pub struct GgufShard {
    /// Empty when the header was parsed from a reader rather than a file.
    pub path: PathBuf,
    /// Absolute offset in this file where its tensor data begins
    pub data_offset: u64,
    pub file_size: u64,
}

pub struct GgufFile {
    pub header: GgufHeader,
    pub metadata: HashMap<String, MetadataValue>,
    /// Tensors of all shards, in file order
    pub tensors: Vec<TensorInfo>,
    /// Data offset of the first shard. Tensors of other shards are relative
    /// to their own shard's `data_offset`; see `shards`.
    pub data_offset: u64,
    /// Total size of all shards in bytes
    pub file_size: u64,
    /// The files making up the model: one, or every part of a split model
    /// written by `llama-gguf-split`, in order.
    pub shards: Vec<GgufShard>,
    /// tensor name → index into `tensors`
    tensor_index: HashMap<String, usize>,
}

/// Metadata keys written by `llama-gguf-split`.
const KEY_SPLIT_NO: &str = "split.no";
const KEY_SPLIT_COUNT: &str = "split.count";
const KEY_SPLIT_TENSORS: &str = "split.tensors.count";
/// llama.cpp limits a split to this many files (`LLAMA_MAX_SPLITS` analog;
/// the file name format has five digits).
const MAX_SPLITS: u64 = 99_999;

/// `PREFIX-00002-of-00005.gguf` → `("PREFIX", 2, 5)`, as `llama_split_path`
/// writes them (1-based part numbers, five digits).
fn parse_split_name(file_name: &str) -> Option<(&str, u64, u64)> {
    let stem = file_name.strip_suffix(".gguf")?;
    // "-NNNNN-of-NNNNN" is 15 bytes
    if stem.len() < 16 || !stem.is_char_boundary(stem.len() - 15) {
        return None;
    }
    let (prefix, tail) = stem.split_at(stem.len() - 15);
    let b = tail.as_bytes();
    let digits = |s: &[u8]| s.iter().all(u8::is_ascii_digit);
    if b[0] != b'-' || &b[6..10] != b"-of-" || !digits(&b[1..6]) || !digits(&b[10..15]) {
        return None;
    }
    let no = tail[1..6].parse().ok()?;
    let count = tail[10..15].parse().ok()?;
    Some((prefix, no, count))
}

/// 0-based part number of one file of a split model.
fn split_no(g: &GgufFile, path: &Path) -> Result<u64> {
    g.metadata
        .get(KEY_SPLIT_NO)
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{}: part of a split model without a valid {}",
                path.display(),
                KEY_SPLIT_NO
            )
        })
}

/// File name of part `no` (1-based) of `count`.
fn split_file_name(prefix: &str, no: u64, count: u64) -> String {
    format!("{}-{:05}-of-{:05}.gguf", prefix, no, count)
}

/// Upper bounds that keep a corrupt or hostile header from driving huge
/// allocations. Real models are far below all of them.
const MAX_TENSORS: u64 = 1 << 20;
const MAX_METADATA_KVS: u64 = 1 << 20;
const MAX_DIMS: u32 = 8;
const MAX_STRING_LEN: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_DEPTH: u32 = 4;

impl GgufFile {
    /// Open a GGUF model. When the file is one part of a split model
    /// (`split.count` > 1, written by `llama-gguf-split`), every part is
    /// located from the file name (`PREFIX-00001-of-0000N.gguf`; a symlink to
    /// a part works too) and the result describes the whole model: metadata
    /// of the first part, tensors of all parts.
    pub fn open(path: &Path) -> Result<Self> {
        let opened = Self::open_single(path)?;
        let count = match opened.metadata.get(KEY_SPLIT_COUNT) {
            None => return Ok(opened),
            Some(v) => v
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("{} is not an integer", KEY_SPLIT_COUNT))?,
        };
        if count == 0 || count > MAX_SPLITS {
            bail!("{}: invalid {} {}", path.display(), KEY_SPLIT_COUNT, count);
        }
        if count == 1 {
            return Ok(opened);
        }
        let this_no = split_no(&opened, path)?;

        // Find the other parts next to the file, or next to the target of a
        // symlink whose own name does not follow the pattern.
        let locate = |p: &Path| -> Option<(PathBuf, String, u64, u64)> {
            let name = p.file_name()?.to_str()?;
            let (prefix, no, cnt) = parse_split_name(name)?;
            let dir = p.parent().map(Path::to_path_buf).unwrap_or_default();
            Some((dir, prefix.to_string(), no, cnt))
        };
        let (dir, prefix, name_no, name_count) = locate(path)
            .or_else(|| std::fs::canonicalize(path).ok().and_then(|p| locate(&p)))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{} is part {} of a split model with {} parts, but its file name does not \
                     follow the llama-gguf-split pattern PREFIX-{:05}-of-{:05}.gguf, so the \
                     other parts cannot be found",
                    path.display(),
                    this_no + 1,
                    count,
                    this_no + 1,
                    count
                )
            })?;
        if name_count != count || name_no != this_no + 1 {
            bail!(
                "{}: file name says part {} of {}, but its metadata says part {} of {}",
                path.display(),
                name_no,
                name_count,
                this_no + 1,
                count
            );
        }

        let mut opened = Some(opened);
        let mut parts = Vec::with_capacity(count as usize);
        for i in 0..count {
            let part = if i == this_no {
                opened.take().expect("opened part used once")
            } else {
                let p = dir.join(split_file_name(&prefix, i + 1, count));
                if !p.exists() {
                    bail!(
                        "split model is missing part {} of {}: {} does not exist",
                        i + 1,
                        count,
                        p.display()
                    );
                }
                let g = Self::open_single(&p)?;
                let c = g.metadata.get(KEY_SPLIT_COUNT).and_then(|v| v.as_u64());
                if c != Some(count) {
                    bail!(
                        "{}: {} is {:?}, expected {} like the other parts",
                        p.display(),
                        KEY_SPLIT_COUNT,
                        c,
                        count
                    );
                }
                if split_no(&g, &p)? != i {
                    bail!(
                        "{}: {} is {}, expected {} (0-based) for part {} of {}",
                        p.display(),
                        KEY_SPLIT_NO,
                        split_no(&g, &p)?,
                        i,
                        i + 1,
                        count
                    );
                }
                g
            };
            parts.push(part);
        }
        Self::merge(parts)
    }

    /// Combine the parts of a split model (in order) into one description.
    fn merge(parts: Vec<GgufFile>) -> Result<Self> {
        let mut parts = parts.into_iter();
        let mut model = parts.next().expect("at least one part");
        let expected = model
            .metadata
            .get(KEY_SPLIT_TENSORS)
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "first part of the split model has no valid {}",
                    KEY_SPLIT_TENSORS
                )
            })?;
        for part in parts {
            let shard = model.shards.len();
            let path = part.shards[0].path.clone();
            model.file_size += part.file_size;
            model.shards.push(part.shards[0].clone());
            for mut t in part.tensors {
                if model.tensor_index.contains_key(&t.name) {
                    bail!(
                        "tensor '{}' appears in more than one part of the split model \
                         (again in {})",
                        t.name,
                        path.display()
                    );
                }
                t.shard = shard;
                model
                    .tensor_index
                    .insert(t.name.clone(), model.tensors.len());
                model.tensors.push(t);
            }
        }
        if model.tensors.len() as u64 != expected {
            bail!(
                "split model has {} tensors in {} parts, but {} says {}",
                model.tensors.len(),
                model.shards.len(),
                KEY_SPLIT_TENSORS,
                expected
            );
        }
        model.header.tensor_count = model.tensors.len() as u64;
        Ok(model)
    }

    /// Parse one file, without looking for other parts.
    fn open_single(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open GGUF file {}", path.display()))?;
        let file_size = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        let mut g = Self::parse(&mut reader, file_size)
            .with_context(|| format!("Failed to parse GGUF file {}", path.display()))?;
        g.shards[0].path = path.to_path_buf();
        Ok(g)
    }

    /// Number of files the model is stored in.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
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
                shard: 0,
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
            shards: vec![GgufShard {
                path: PathBuf::new(),
                data_offset,
                file_size,
            }],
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
    fn split_file_names() {
        assert_eq!(parse_split_name("m-00002-of-00005.gguf"), Some(("m", 2, 5)));
        assert_eq!(
            parse_split_name("a-b-00001-of-00012.gguf"),
            Some(("a-b", 1, 12))
        );
        assert_eq!(parse_split_name("-00001-of-00002.gguf"), None);
        assert_eq!(parse_split_name("m-0001-of-00002.gguf"), None);
        assert_eq!(parse_split_name("m-00001-of-00002.bin"), None);
        assert_eq!(parse_split_name("model.gguf"), None);
        assert_eq!(split_file_name("m", 3, 10), "m-00003-of-00010.gguf");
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
