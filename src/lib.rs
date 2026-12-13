//! ssd-llm: run large GGUF language models on Apple Silicon by streaming
//! weights from SSD.
//!
//! The binary in `main.rs` is a thin CLI over this library.
// Several modules predate the current engine and are not wired into every
// code path yet.
#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]
// These modules were private to the binary before the library split; their
// public-API shape (missing `Default`, `is_empty`, ...) is unchanged.
#![allow(clippy::new_without_default)]
#![allow(clippy::len_without_is_empty)]
#![allow(clippy::should_implement_trait)]
// The block decoders read fixed-size quantization blocks with `chunks_exact`;
// that reads closer to the reference implementation than `as_chunks`.
// (`unknown_lints` keeps toolchains that predate the lint building.)
#![allow(unknown_lints)]
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod api;
pub mod benchmark;
pub mod config;
pub mod inference;
pub mod metal;
pub mod model;
pub mod pull;
pub mod ssd;
