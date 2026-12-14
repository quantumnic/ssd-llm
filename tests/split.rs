//! Split GGUF models (`llama-gguf-split` format): a model stored in several
//! files must give exactly the same results as the single file.
//!
//! The shards are written here from the checked-in `stories260K.gguf`, with
//! the same layout `llama-gguf-split` produces: all metadata in the first
//! part, only `split.*` keys in the others, each part with its own tensor
//! infos and data section.

use ssd_llm::inference::engine::{Engine, Output};
use ssd_llm::model::gguf::{GgmlType, GgufFile, MetadataValue};
use std::ops::Range;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models/stories260K.gguf")
}

/// A fresh, empty scratch directory for one test.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ssd-llm-split-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const ALIGN: usize = 32;

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn type_id(v: &MetadataValue) -> u32 {
    match v {
        MetadataValue::UInt8(_) => 0,
        MetadataValue::Int8(_) => 1,
        MetadataValue::UInt16(_) => 2,
        MetadataValue::Int16(_) => 3,
        MetadataValue::UInt32(_) => 4,
        MetadataValue::Int32(_) => 5,
        MetadataValue::Float32(_) => 6,
        MetadataValue::Bool(_) => 7,
        MetadataValue::String(_) => 8,
        MetadataValue::Array(_) => 9,
        MetadataValue::UInt64(_) => 10,
        MetadataValue::Int64(_) => 11,
        MetadataValue::Float64(_) => 12,
    }
}

fn push_value(b: &mut Vec<u8>, v: &MetadataValue) {
    match v {
        MetadataValue::UInt8(x) => b.push(*x),
        MetadataValue::Int8(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::UInt16(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Int16(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::UInt32(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Int32(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Float32(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Bool(x) => b.push(*x as u8),
        MetadataValue::String(s) => push_str(b, s),
        MetadataValue::UInt64(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Int64(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Float64(x) => b.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Array(items) => {
            let elem = items.first().map(type_id).unwrap_or(0);
            b.extend_from_slice(&elem.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                push_value(b, item);
            }
        }
    }
}

fn pad(b: &mut Vec<u8>) {
    while !b.len().is_multiple_of(ALIGN) {
        b.push(0);
    }
}

/// Write one GGUF file holding `kvs` and the source tensors `tensors`.
fn write_gguf(
    path: &Path,
    src: &GgufFile,
    src_bytes: &[u8],
    kvs: &[(String, MetadataValue)],
    tensors: &[usize],
) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut b, k);
        b.extend_from_slice(&type_id(v).to_le_bytes());
        push_value(&mut b, v);
    }
    let mut offset = 0usize;
    for &i in tensors {
        let t = &src.tensors[i];
        assert_eq!(
            t.dtype,
            GgmlType::F32,
            "test writer handles F32 tensors only"
        );
        push_str(&mut b, &t.name);
        b.extend_from_slice(&(t.dimensions.len() as u32).to_le_bytes());
        for d in &t.dimensions {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += (t.size_bytes as usize).next_multiple_of(ALIGN);
    }
    pad(&mut b);
    for &i in tensors {
        let t = &src.tensors[i];
        let start = (src.data_offset + t.offset) as usize;
        b.extend_from_slice(&src_bytes[start..start + t.size_bytes as usize]);
        pad(&mut b);
    }
    std::fs::write(path, b).unwrap();
}

/// How to damage a split for the error tests: `(part, kvs)` for parts after
/// they were filled in.
type Tamper<'a> = &'a dyn Fn(usize, &mut Vec<(String, MetadataValue)>);

/// Split the fixture into `groups` of tensor indices, written as
/// `dir/PREFIX-0000i-of-0000n.gguf`. Returns the part paths.
fn write_split(dir: &Path, prefix: &str, groups: &[Range<usize>], tamper: Tamper) -> Vec<PathBuf> {
    let src = GgufFile::open(&fixture()).unwrap();
    let bytes = std::fs::read(fixture()).unwrap();
    let n = groups.len();
    let total: usize = groups.iter().map(|g| g.len()).sum();
    let mut paths = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        let mut kvs: Vec<(String, MetadataValue)> = Vec::new();
        if i == 0 {
            let mut keys: Vec<&String> = src.metadata.keys().collect();
            keys.sort();
            for k in keys {
                kvs.push((k.clone(), src.metadata[k].clone()));
            }
        }
        kvs.push(("split.no".into(), MetadataValue::UInt16(i as u16)));
        kvs.push(("split.count".into(), MetadataValue::UInt16(n as u16)));
        kvs.push((
            "split.tensors.count".into(),
            MetadataValue::Int32(total as i32),
        ));
        tamper(i, &mut kvs);
        let p = dir.join(format!("{}-{:05}-of-{:05}.gguf", prefix, i + 1, n));
        write_gguf(&p, &src, &bytes, &kvs, &g.clone().collect::<Vec<_>>());
        paths.push(p);
    }
    paths
}

fn no_tamper(_: usize, _: &mut Vec<(String, MetadataValue)>) {}

/// Three parts; blk.1 and blk.3 each straddle two files (tensors 3..12 are
/// blk.0, 12..21 blk.1, ...).
const GROUPS: [Range<usize>; 3] = [0..13, 13..34, 34..48];

fn all_logits(engine: &Engine) -> Vec<f32> {
    let tokens = engine
        .tokenizer()
        .encode("Once upon a time there was a little cat");
    engine
        .eval(&mut engine.new_session(), &tokens, Output::AllLogits)
        .unwrap()
}

fn open_err(path: &Path) -> String {
    match Engine::open(path, usize::MAX) {
        Ok(_) => panic!("{} opened but should have failed", path.display()),
        Err(e) => format!("{:#}", e),
    }
}

#[test]
fn split_model_gives_identical_logits() {
    let dir = TempDir::new("identical");
    let parts = write_split(&dir.0, "stories", &GROUPS, &no_tamper);

    let whole = Engine::open(&fixture(), usize::MAX).unwrap();
    let expected = all_logits(&whole);
    let whole_streamed = Engine::open(&fixture(), 0).unwrap();

    let g = GgufFile::open(&parts[0]).unwrap();
    assert_eq!(g.shard_count(), 3);
    assert_eq!(g.tensors.len(), 48);
    assert!(g.tensors.iter().any(|t| t.shard == 2));

    // Any part opens the whole model, resident or streamed.
    for p in &parts {
        for budget in [usize::MAX, 0] {
            let engine = Engine::open(p, budget).unwrap();
            assert_eq!(
                all_logits(&engine),
                expected,
                "{} budget {}",
                p.display(),
                budget
            );
            if budget == 0 {
                assert_eq!(engine.resident_layers(), 0);
                assert_eq!(
                    engine.streamed_bytes_per_pass(),
                    whole_streamed.streamed_bytes_per_pass()
                );
            }
        }
    }

    // A symlink with another name finds the parts next to its target.
    #[cfg(unix)]
    {
        let link_dir = dir.0.join("links");
        std::fs::create_dir(&link_dir).unwrap();
        let link = link_dir.join("model.gguf");
        std::os::unix::fs::symlink(&parts[0], &link).unwrap();
        let engine = Engine::open(&link, usize::MAX).unwrap();
        assert_eq!(all_logits(&engine), expected);
    }
}

/// `SSD_LLM_SPLIT_PAIR=WHOLE.gguf:PART.gguf` compares a real model with its
/// `llama-gguf-split` output (bit-exact logits). Does nothing when unset.
#[test]
fn local_split_model_matches_whole_file() {
    let Ok(pair) = std::env::var("SSD_LLM_SPLIT_PAIR") else {
        return;
    };
    let (whole, part) = pair.split_once(':').expect("WHOLE.gguf:PART.gguf");
    let a = Engine::open(Path::new(whole), usize::MAX).unwrap();
    let b = Engine::open(Path::new(part), usize::MAX).unwrap();
    assert!(b.gguf().shard_count() > 1, "{} is not a split model", part);
    for prompt in ["Once upon a time", "def fib(n):\n    return"] {
        let tokens = a.tokenizer().encode(prompt);
        assert_eq!(tokens, b.tokenizer().encode(prompt));
        let la = a
            .eval(&mut a.new_session(), &tokens, Output::AllLogits)
            .unwrap();
        let lb = b
            .eval(&mut b.new_session(), &tokens, Output::AllLogits)
            .unwrap();
        assert_eq!(la, lb, "logits differ for {:?}", prompt);
    }
    println!(
        "{} ({} parts) == {}: identical logits",
        part,
        b.gguf().shard_count(),
        whole
    );
}

#[test]
fn missing_part_is_an_error() {
    let dir = TempDir::new("missing");
    let parts = write_split(&dir.0, "m", &GROUPS, &no_tamper);
    std::fs::remove_file(&parts[2]).unwrap();
    let e = open_err(&parts[0]);
    assert!(e.contains("missing part 3 of 3"), "{}", e);
}

#[test]
fn unrecognized_file_name_is_an_error() {
    let dir = TempDir::new("name");
    let parts = write_split(&dir.0, "m", &GROUPS, &no_tamper);
    let renamed = dir.0.join("model.gguf");
    std::fs::copy(&parts[0], &renamed).unwrap();
    let e = open_err(&renamed);
    assert!(
        e.contains("does not follow the llama-gguf-split pattern"),
        "{}",
        e
    );
}

#[test]
fn file_name_disagreeing_with_metadata_is_an_error() {
    let dir = TempDir::new("disagree");
    let parts = write_split(&dir.0, "m", &GROUPS, &no_tamper);
    let renamed = dir.0.join("m-00002-of-00003.gguf.tmp");
    std::fs::rename(&parts[1], &renamed).unwrap();
    std::fs::copy(&parts[0], &parts[1]).unwrap();
    // parts[1] now carries split.no = 0 under the name of part 2
    let e = open_err(&parts[1]);
    assert!(e.contains("file name says part 2 of 3"), "{}", e);
}

#[test]
fn wrong_part_number_is_an_error() {
    let dir = TempDir::new("partno");
    let parts = write_split(&dir.0, "m", &GROUPS, &|i, kvs| {
        if i == 2 {
            kvs.retain(|(k, _)| k != "split.no");
            kvs.push(("split.no".into(), MetadataValue::UInt16(1)));
        }
    });
    let e = open_err(&parts[0]);
    assert!(e.contains("split.no is 1, expected 2"), "{}", e);
}

#[test]
fn wrong_part_count_is_an_error() {
    let dir = TempDir::new("count");
    let parts = write_split(&dir.0, "m", &GROUPS, &|i, kvs| {
        if i == 1 {
            kvs.retain(|(k, _)| k != "split.count");
            kvs.push(("split.count".into(), MetadataValue::UInt16(4)));
        }
    });
    let e = open_err(&parts[0]);
    assert!(e.contains("split.count is Some(4), expected 3"), "{}", e);
}

#[test]
fn wrong_total_tensor_count_is_an_error() {
    let dir = TempDir::new("total");
    let parts = write_split(&dir.0, "m", &GROUPS, &|i, kvs| {
        if i == 0 {
            kvs.retain(|(k, _)| k != "split.tensors.count");
            kvs.push(("split.tensors.count".into(), MetadataValue::Int32(47)));
        }
    });
    let e = open_err(&parts[0]);
    assert!(
        e.contains("has 48 tensors in 3 parts, but split.tensors.count says 47"),
        "{}",
        e
    );
}

#[test]
fn tensor_in_two_parts_is_an_error() {
    let dir = TempDir::new("dup");
    let parts = write_split(&dir.0, "m", &[0..13, 12..34, 34..48], &no_tamper);
    let e = open_err(&parts[0]);
    assert!(e.contains("appears in more than one part"), "{}", e);
}
