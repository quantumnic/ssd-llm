//! Tokenizer for GGUF models.
//!
//! Implements the two vocabulary types that cover nearly all text-generation
//! GGUF files, following llama.cpp's `llama-vocab.cpp`:
//!
//! * `llama` — SentencePiece BPE (score-driven merges, `▁` whitespace, byte
//!   fallback tokens). Used by Llama 2, Mistral, TinyLlama, Gemma, ...
//! * `gpt2` — byte-level BPE (rank-driven merges over GPT-2 byte symbols with a
//!   model-specific pre-tokenizer). Used by Llama 3, Qwen, SmolLM, ...
//!
//! Special (control / user-defined) tokens are matched in the input text before
//! tokenization, so chat markers such as `<|im_start|>` become single tokens.

use crate::model::gguf::{GgufFile, MetadataValue};
use anyhow::{bail, Result};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

const TOKEN_TYPE_UNKNOWN: i32 = 2;
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;
const TOKEN_TYPE_UNUSED: i32 = 5;
const TOKEN_TYPE_BYTE: i32 = 6;

/// Vocabulary algorithm, from `tokenizer.ggml.model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VocabKind {
    /// SentencePiece BPE (`llama`)
    Spm,
    /// Byte-level BPE (`gpt2`)
    Bpe,
}

/// Pre-tokenizer family for byte-level BPE, from `tokenizer.ggml.pre`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// llama.cpp's default expression set
    Default,
    /// Plain GPT-2
    Gpt2,
    /// Llama 3 family: case-insensitive contractions, digit groups of up to 3
    Llama3,
    /// Qwen2 family: like Llama 3 but every digit is its own piece
    Qwen2,
    /// SmolLM / StarCoder family: single digits, then GPT-2
    SmolLm,
    /// GPT-4o / Phi-4 family: case-aware words with trailing contractions,
    /// digit groups of up to 3
    Gpt4o,
}

pub struct Tokenizer {
    tokens: Vec<String>,
    scores: Vec<f32>,
    types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    kind: VocabKind,
    pre: PreTokenizer,
    /// "left right" → merge rank (BPE only)
    merge_ranks: HashMap<String, u32>,
    /// Special tokens, longest text first
    special: Vec<(String, u32)>,
    /// With llama3-style vocabularies a word that is itself a token is emitted
    /// directly, without running merges.
    ignore_merges: bool,
    add_space_prefix: bool,
    /// End-of-generation tokens (EOS, EOT, end-of-turn markers)
    eog: HashSet<u32>,
    pub bos_id: u32,
    pub eos_id: u32,
    pub unk_id: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
}

/// Kept as an alias: most of the crate still refers to the old name.
pub type SimpleTokenizer = Tokenizer;

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model {
            "llama" => VocabKind::Spm,
            "gpt2" => VocabKind::Bpe,
            other => bail!(
                "tokenizer model '{}' is not supported (supported: llama, gpt2)",
                other
            ),
        };

        let tokens: Vec<String> = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .enumerate()
                .map(|(i, t)| match t {
                    MetadataValue::String(s) => s.clone(),
                    _ => format!("[token_{}]", i),
                })
                .collect(),
            _ => bail!("model has no tokenizer.ggml.tokens"),
        };
        if tokens.is_empty() {
            bail!("model vocabulary is empty");
        }

        let scores: Vec<f32> = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(MetadataValue::Array(arr)) => {
                arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect()
            }
            _ => Vec::new(),
        };
        let types: Vec<i32> = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .map(|v| v.as_u32().map(|x| x as i32).unwrap_or(1))
                .collect(),
            _ => Vec::new(),
        };
        let merges: Vec<String> = match gguf.metadata.get("tokenizer.ggml.merges") {
            Some(MetadataValue::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_string().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        };
        if kind == VocabKind::Bpe && merges.is_empty() {
            bail!("gpt2 tokenizer has no tokenizer.ggml.merges");
        }

        let pre_name = gguf.get_str("tokenizer.ggml.pre").unwrap_or("default");
        let (pre, ignore_merges) = match pre_name {
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral"
            | "midm-2.0" | "lfm2" => (PreTokenizer::Llama3, true),
            "dbrx" | "smaug-bpe" => (PreTokenizer::Llama3, false),
            "qwen2" | "deepseek-r1-qwen" | "megrez" | "stablelm2" | "hunyuan" | "qwen35" => {
                (PreTokenizer::Qwen2, false)
            }
            "smollm" | "starcoder" | "refact" | "command-r" | "codeshell" | "exaone"
            | "minerva-7b" => (PreTokenizer::SmolLm, false),
            "gpt-2" | "gpt2" | "mpt" | "olmo" | "jais" | "trillion" | "granite-docling"
            | "phi-2" | "roberta-bpe" | "gigachat" => (PreTokenizer::Gpt2, false),
            "gpt-4o" | "minimax-m2" => (PreTokenizer::Gpt4o, false),
            "default" => (PreTokenizer::Default, false),
            other => {
                if kind == VocabKind::Bpe {
                    tracing::warn!(
                        "pre-tokenizer '{}' is not implemented; using the default one. \
                         Token boundaries may differ from llama.cpp on some inputs.",
                        other
                    );
                }
                (PreTokenizer::Default, false)
            }
        };

        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(1);
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let unk_id = gguf.get_u32("tokenizer.ggml.unknown_token_id");
        let add_bos = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            // llama.cpp turns BOS on for SentencePiece and for the Llama 3
            // family of BPE vocabularies when the file does not say.
            .unwrap_or(kind == VocabKind::Spm || ignore_merges);
        let add_eos = gguf
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(false);
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(true);

        let mut tok = Self::from_parts(kind, pre, tokens, scores, types, &merges);
        tok.ignore_merges = ignore_merges;
        tok.bos_id = bos_id;
        tok.eos_id = eos_id;
        tok.unk_id = unk_id;
        tok.add_bos = add_bos;
        tok.add_eos = add_eos;
        tok.add_space_prefix = add_space_prefix;

        tok.eog.clear();
        tok.eog.insert(eos_id);
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(id) = gguf.get_u32(key) {
                tok.eog.insert(id);
            }
        }
        tok.add_named_eog_tokens();
        Ok(tok)
    }

    /// Build a tokenizer from raw vocabulary data (used by tests).
    pub fn from_parts(
        kind: VocabKind,
        pre: PreTokenizer,
        tokens: Vec<String>,
        scores: Vec<f32>,
        types: Vec<i32>,
        merges: &[String],
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            merge_ranks.entry(m.clone()).or_insert(rank as u32);
        }
        let mut special: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                !t.is_empty()
                    && matches!(
                        types.get(*i).copied().unwrap_or(1),
                        TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED
                    )
            })
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let mut tok = Self {
            tokens,
            scores,
            types,
            token_to_id,
            kind,
            pre,
            merge_ranks,
            special,
            ignore_merges: false,
            add_space_prefix: true,
            eog: HashSet::new(),
            bos_id: 1,
            eos_id: 2,
            unk_id: None,
            add_bos: kind == VocabKind::Spm,
            add_eos: false,
        };
        tok.eog.insert(tok.eos_id);
        tok
    }

    fn add_named_eog_tokens(&mut self) {
        // Same list llama.cpp uses to recover end-of-turn tokens that the
        // converter did not record in the metadata.
        const NAMES: [&str; 10] = [
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|eom_id|>",
            "<EOT>",
            "_<EOT>",
            "<｜end▁of▁sentence｜>",
            "<|return|>",
        ];
        for name in NAMES {
            if let Some(&id) = self.token_to_id.get(name) {
                if self.token_type(id) == TOKEN_TYPE_CONTROL
                    || self.token_type(id) == TOKEN_TYPE_USER_DEFINED
                {
                    self.eog.insert(id);
                }
            }
        }
    }

    fn token_type(&self, id: u32) -> i32 {
        self.types.get(id as usize).copied().unwrap_or(1)
    }

    pub fn kind(&self) -> VocabKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Look up a token by its exact vocabulary text.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    /// Raw vocabulary text of a token (not decoded).
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Whether `id` ends generation (EOS, end-of-turn, ...).
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.contains(&id)
    }

    /// Check if a token ID is a control token (BOS, EOS, chat markers, ...).
    pub fn is_special(&self, id: u32) -> bool {
        id == self.bos_id
            || id == self.eos_id
            || self.eog.contains(&id)
            || self.token_type(id) == TOKEN_TYPE_CONTROL
    }

    /// Encode text, adding BOS/EOS as the model's metadata requests and
    /// recognising special tokens in the text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, true, true)
    }

    /// Encode text.
    ///
    /// * `add_special` — add BOS/EOS when the vocabulary asks for them
    /// * `parse_special` — match control/user-defined tokens inside `text`
    pub fn encode_with(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.push(self.bos_id);
        }

        let mut is_prev_special = true;
        for frag in self.partition_special(text, parse_special) {
            match frag {
                Fragment::Token(id) => {
                    out.push(id);
                    is_prev_special = true;
                }
                Fragment::Text(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    match self.kind {
                        VocabKind::Spm => {
                            let mut s = String::with_capacity(t.len() + 3);
                            if self.add_space_prefix && is_prev_special {
                                s.push(' ');
                            }
                            s.push_str(t);
                            self.encode_spm(&s.replace(' ', "\u{2581}"), &mut out);
                        }
                        VocabKind::Bpe => self.encode_bpe(t, &mut out),
                    }
                    is_prev_special = false;
                }
            }
        }

        if add_special && self.add_eos {
            out.push(self.eos_id);
        }
        out
    }

    /// Split `text` into raw text and special-token fragments.
    fn partition_special<'a>(&self, text: &'a str, parse_special: bool) -> Vec<Fragment<'a>> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut frags = vec![Fragment::Text(text)];
        for (special, id) in &self.special {
            // User-defined tokens are always matched; control tokens only when
            // the caller asks for special-token parsing.
            if !parse_special && self.token_type(*id) == TOKEN_TYPE_CONTROL {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for frag in frags {
                match frag {
                    Fragment::Token(_) => next.push(frag),
                    Fragment::Text(mut rest) => {
                        while let Some(pos) = rest.find(special.as_str()) {
                            if pos > 0 {
                                next.push(Fragment::Text(&rest[..pos]));
                            }
                            next.push(Fragment::Token(*id));
                            rest = &rest[pos + special.len()..];
                        }
                        if !rest.is_empty() {
                            next.push(Fragment::Text(rest));
                        }
                    }
                }
            }
            frags = next;
        }
        frags
    }

    // ---- SentencePiece -----------------------------------------------------

    fn encode_spm(&self, text: &str, out: &mut Vec<u32>) {
        // Symbols are byte ranges of `text`, linked into a list.
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }
        struct Bigram {
            left: usize,
            right: usize,
            score: f32,
            size: usize,
        }
        impl PartialEq for Bigram {
            fn eq(&self, o: &Self) -> bool {
                self.cmp(o) == Ordering::Equal
            }
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            // Max-heap: highest score first, then the leftmost pair.
            fn cmp(&self, o: &Self) -> Ordering {
                self.score
                    .partial_cmp(&o.score)
                    .unwrap_or(Ordering::Equal)
                    .then(o.left.cmp(&self.left))
            }
        }

        let mut syms: Vec<Sym> = Vec::new();
        for (i, (start, ch)) in text.char_indices().enumerate() {
            syms.push(Sym {
                start,
                len: ch.len_utf8(),
                prev: i as isize - 1,
                next: i as isize + 1,
            });
        }
        if syms.is_empty() {
            return;
        }
        let n = syms.len();
        syms[n - 1].next = -1;

        let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
        let try_add = |syms: &Vec<Sym>, queue: &mut BinaryHeap<Bigram>, l: isize, r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            let s = &text[syms[l].start..syms[l].start + syms[l].len + syms[r].len];
            if let Some(&id) = self.token_to_id.get(s) {
                queue.push(Bigram {
                    left: l,
                    right: r,
                    score: self.scores.get(id as usize).copied().unwrap_or(0.0),
                    size: s.len(),
                });
            }
        };

        for i in 1..n {
            try_add(&syms, &mut queue, i as isize - 1, i as isize);
        }

        while let Some(b) = queue.pop() {
            let (ll, rl) = (syms[b.left].len, syms[b.right].len);
            // Skip pairs made stale by an earlier merge.
            if ll == 0 || rl == 0 || ll + rl != b.size {
                continue;
            }
            syms[b.left].len += rl;
            syms[b.right].len = 0;
            let next = syms[b.right].next;
            syms[b.left].next = next;
            if next >= 0 {
                syms[next as usize].prev = b.left as isize;
            }
            try_add(&syms, &mut queue, syms[b.left].prev, b.left as isize);
            try_add(&syms, &mut queue, b.left as isize, syms[b.left].next);
        }

        let mut i: isize = 0;
        while i >= 0 {
            let s = &syms[i as usize];
            let piece = &text[s.start..s.start + s.len];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                for &byte in piece.as_bytes() {
                    if let Some(id) = self.spm_byte_token(byte) {
                        out.push(id);
                    } else if let Some(unk) = self.unk_id {
                        out.push(unk);
                    }
                }
            }
            i = s.next;
        }
    }

    fn spm_byte_token(&self, byte: u8) -> Option<u32> {
        self.token_to_id
            .get(&format!("<0x{:02X}>", byte))
            .copied()
            .or_else(|| {
                std::str::from_utf8(&[byte])
                    .ok()
                    .and_then(|s| self.token_to_id.get(s).copied())
            })
    }

    // ---- byte-level BPE ----------------------------------------------------

    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        for word in pretokenize(self.pre, text) {
            let encoded: String = word.bytes().map(byte_to_symbol).collect();
            if self.ignore_merges {
                if let Some(&id) = self.token_to_id.get(&encoded) {
                    out.push(id);
                    continue;
                }
            }
            self.bpe_word(&encoded, out);
        }
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        struct Bigram {
            left: usize,
            right: usize,
            rank: u32,
            size: usize,
        }
        impl PartialEq for Bigram {
            fn eq(&self, o: &Self) -> bool {
                self.cmp(o) == Ordering::Equal
            }
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            // Max-heap: lowest rank first, then the leftmost pair.
            fn cmp(&self, o: &Self) -> Ordering {
                o.rank.cmp(&self.rank).then(o.left.cmp(&self.left))
            }
        }

        // (start, len, prev, next) over `word`
        let mut syms: Vec<(usize, usize, isize, isize)> = word
            .char_indices()
            .enumerate()
            .map(|(i, (start, ch))| (start, ch.len_utf8(), i as isize - 1, i as isize + 1))
            .collect();
        if syms.is_empty() {
            return;
        }
        let n = syms.len();
        syms[n - 1].3 = -1;

        let mut key = String::new();
        let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
        let mut try_add = |syms: &Vec<(usize, usize, isize, isize)>,
                           queue: &mut BinaryHeap<Bigram>,
                           l: isize,
                           r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            let left = &word[syms[l].0..syms[l].0 + syms[l].1];
            let right = &word[syms[r].0..syms[r].0 + syms[r].1];
            key.clear();
            key.push_str(left);
            key.push(' ');
            key.push_str(right);
            if let Some(&rank) = self.merge_ranks.get(&key) {
                queue.push(Bigram {
                    left: l,
                    right: r,
                    rank,
                    size: left.len() + right.len(),
                });
            }
        };

        for i in 1..n {
            try_add(&syms, &mut queue, i as isize - 1, i as isize);
        }

        while let Some(b) = queue.pop() {
            let (ll, rl) = (syms[b.left].1, syms[b.right].1);
            if ll == 0 || rl == 0 || ll + rl != b.size || syms[b.left].3 != b.right as isize {
                continue;
            }
            syms[b.left].1 += rl;
            syms[b.right].1 = 0;
            let next = syms[b.right].3;
            syms[b.left].3 = next;
            if next >= 0 {
                syms[next as usize].2 = b.left as isize;
            }
            try_add(&syms, &mut queue, syms[b.left].2, b.left as isize);
            try_add(&syms, &mut queue, b.left as isize, syms[b.left].3);
        }

        let mut i: isize = 0;
        while i >= 0 {
            let (start, len, _, next) = syms[i as usize];
            let piece = &word[start..start + len];
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
            } else {
                // Fall back to one token per byte symbol.
                let mut buf = [0u8; 4];
                for ch in piece.chars() {
                    if let Some(&id) = self.token_to_id.get(ch.encode_utf8(&mut buf) as &str) {
                        out.push(id);
                    } else if let Some(unk) = self.unk_id {
                        out.push(unk);
                    }
                }
            }
            i = next;
        }
    }

    // ---- decoding ----------------------------------------------------------

    /// Bytes a token contributes to the output text. Control tokens contribute
    /// nothing unless `render_special` is set.
    pub fn token_bytes(&self, id: u32, render_special: bool) -> Vec<u8> {
        let Some(text) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        match self.token_type(id) {
            TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_UNUSED => {
                if render_special {
                    text.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            TOKEN_TYPE_USER_DEFINED => text.as_bytes().to_vec(),
            TOKEN_TYPE_BYTE => {
                // "<0xNN>"
                let hex = text.trim_start_matches("<0x").trim_end_matches('>');
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => vec![b],
                    Err(_) => text.as_bytes().to_vec(),
                }
            }
            _ => match self.kind {
                VocabKind::Spm => text.replace('\u{2581}', " ").into_bytes(),
                VocabKind::Bpe => text.chars().flat_map(symbol_to_bytes).collect(),
            },
        }
    }

    /// Decode token IDs back to text (control tokens are not rendered).
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            bytes.extend(self.token_bytes(id, false));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token. A token that holds only part of a multi-byte
    /// character decodes lossily; use [`TokenDecoder`] when streaming.
    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.token_bytes(id, false)).into_owned()
    }
}

enum Fragment<'a> {
    Text(&'a str),
    Token(u32),
}

/// Incremental detokenizer: buffers bytes until they form complete UTF-8, so a
/// character split across tokens is emitted whole.
#[derive(Default)]
pub struct TokenDecoder {
    pending: Vec<u8>,
}

impl TokenDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one token; returns the text that became complete.
    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> String {
        self.pending.extend(tokenizer.token_bytes(id, false));
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap_or(""));
                    match e.error_len() {
                        // Invalid sequence: replace it and keep going.
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad);
                        }
                        // Incomplete sequence at the end: wait for more bytes.
                        None => {
                            self.pending.drain(..valid);
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// Flush whatever is left (lossily) at the end of generation.
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

// ---- GPT-2 byte <-> symbol mapping ------------------------------------------

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the rest to
/// code points from U+0100 upwards.
fn byte_to_symbol(b: u8) -> char {
    const fn is_direct(b: u8) -> bool {
        (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174
    }
    if is_direct(b) {
        return b as char;
    }
    let mut n = 0u32;
    let mut i = 0u8;
    while i < b {
        if !is_direct(i) {
            n += 1;
        }
        i += 1;
    }
    char::from_u32(256 + n).unwrap_or('\u{FFFD}')
}

fn symbol_to_bytes(c: char) -> Vec<u8> {
    use std::sync::OnceLock;
    static MAP: OnceLock<HashMap<char, u8>> = OnceLock::new();
    let map = MAP.get_or_init(|| (0..=255u8).map(|b| (byte_to_symbol(b), b)).collect());
    match map.get(&c) {
        Some(&b) => vec![b],
        // Not a byte symbol (e.g. text of an added token): keep it as UTF-8.
        None => c.to_string().into_bytes(),
    }
}

// ---- pre-tokenization -------------------------------------------------------

fn is_letter(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Letter
}
fn is_number(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Number
}
fn is_punct(c: char) -> bool {
    c.general_category_group() == GeneralCategoryGroup::Punctuation
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}
fn is_other(c: char) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// A matcher returns the length (in chars) of a match starting at `pos`, or 0.
type Matcher = fn(&[char], usize) -> usize;

fn run(s: &[char], mut i: usize, pred: fn(char) -> bool) -> usize {
    let start = i;
    while i < s.len() && pred(s[i]) {
        i += 1;
    }
    i - start
}

/// `\s+(?!\S)`: a whitespace run that is not followed by a non-space.
fn ws_not_before_nonspace(s: &[char], pos: usize) -> usize {
    let n = run(s, pos, is_space);
    if n == 0 {
        0
    } else if pos + n == s.len() {
        n
    } else {
        n - 1
    }
}

fn contraction(s: &[char], pos: usize, case_insensitive: bool) -> usize {
    if s[pos] != '\'' {
        return 0;
    }
    let at = |i: usize| -> Option<char> {
        s.get(pos + i).map(|c| {
            if case_insensitive {
                c.to_ascii_lowercase()
            } else {
                *c
            }
        })
    };
    match (at(1), at(2)) {
        (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => 3,
        (Some('s'), _) | (Some('t'), _) | (Some('m'), _) | (Some('d'), _) => 2,
        _ => 0,
    }
}

/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`
fn m_gpt2(s: &[char], pos: usize) -> usize {
    let c = contraction(s, pos, false);
    if c > 0 {
        return c;
    }
    let sp = usize::from(s[pos] == ' ');
    for pred in [is_letter as fn(char) -> bool, is_number, is_other] {
        let n = run(s, pos + sp, pred);
        if n > 0 {
            return sp + n;
        }
    }
    ws_not_before_nonspace(s, pos)
}

/// Llama 3 / Qwen2 expression with digit groups of at most `max_digits`.
fn m_llama3_like(s: &[char], pos: usize, max_digits: usize) -> usize {
    let c = contraction(s, pos, true);
    if c > 0 {
        return c;
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    let ch = s[pos];
    if ch != '\r' && ch != '\n' && !is_letter(ch) && !is_number(ch) {
        let n = run(s, pos + 1, is_letter);
        if n > 0 {
            return 1 + n;
        }
    }
    let n = run(s, pos, is_letter);
    if n > 0 {
        return n;
    }
    // \p{N}{1,k}
    let n = run(s, pos, is_number);
    if n > 0 {
        return n.min(max_digits);
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    let sp = usize::from(ch == ' ');
    let n = run(s, pos + sp, is_other);
    if n > 0 {
        let tail = run(s, pos + sp + n, |c| c == '\r' || c == '\n');
        return sp + n + tail;
    }
    // \s*[\r\n]+
    let ws = run(s, pos, is_space);
    if ws > 0 {
        if let Some(last) = (0..ws).rev().find(|&i| matches!(s[pos + i], '\r' | '\n')) {
            return last + 1;
        }
        // \s+(?!\S) | \s+
        let n = ws_not_before_nonspace(s, pos);
        return if n > 0 { n } else { ws };
    }
    0
}

fn m_llama3(s: &[char], pos: usize) -> usize {
    m_llama3_like(s, pos, 3)
}
fn m_qwen2(s: &[char], pos: usize) -> usize {
    m_llama3_like(s, pos, 1)
}
/// Letter that is not ASCII lowercase (`(?=\p{L})[^a-z]` in llama.cpp's
/// collapsed regex, where every non-ASCII letter counts as both cases).
fn is_upperish(c: char) -> bool {
    is_letter(c) && !c.is_ascii_lowercase()
}
/// Letter that is not ASCII uppercase (`(?=\p{L})[^A-Z]`).
fn is_lowerish(c: char) -> bool {
    is_letter(c) && !c.is_ascii_uppercase()
}

/// `[^\r\n\p{L}\p{N}]?` prefix of the GPT-4o word expressions: the
/// length of an optional prefix at `pos` (0 or 1).
fn gpt4o_prefix(s: &[char], pos: usize) -> usize {
    let c = s[pos];
    usize::from(c != '\r' && c != '\n' && !is_letter(c) && !is_number(c))
}

/// GPT-4o expression (llama.cpp `LLAMA_VOCAB_PRE_TYPE_GPT4O`), with the
/// backtracking of `std::regex` spelled out:
///
/// ```text
/// [^\r\n\p{L}\p{N}]?U*L+(?:'s|'t|'re|'ve|'m|'ll|'d)?
/// | [^\r\n\p{L}\p{N}]?U+L*(?:'s|'t|'re|'ve|'m|'ll|'d)?
/// | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
/// ```
///
/// where U is a letter other than a-z and L a letter other than A-Z;
/// contractions are case-insensitive.
fn m_gpt4o(s: &[char], pos: usize) -> usize {
    let n = s.len();
    let word = |start: usize, upper_min: usize| -> usize {
        // U{upper_min,} greedy, then L+ (or L* when U+ matched), backtracking
        // the U run until the rest matches.
        let u = run(s, start, is_upperish);
        let mut k = u;
        loop {
            if k < upper_min {
                return 0;
            }
            let l = run(s, start + k, is_lowerish);
            if l >= 1 || (upper_min >= 1 && k >= 1) {
                let end = start + k + l;
                let c = if end < n {
                    contraction(s, end, true)
                } else {
                    0
                };
                return k + l + c;
            }
            if k == 0 {
                return 0;
            }
            k -= 1;
        }
    };
    let pre = gpt4o_prefix(s, pos);
    // A prefix character is never a letter, so the word must follow it.
    for upper_min in [0, 1] {
        if pos + pre < n {
            let w = word(pos + pre, upper_min);
            if w > 0 {
                return pre + w;
            }
        }
    }
    let nd = run(s, pos, is_number);
    if nd > 0 {
        return nd.min(3);
    }
    let sp = usize::from(s[pos] == ' ');
    let other = run(s, pos + sp, is_other);
    if other > 0 {
        let tail = run(s, pos + sp + other, |c| c == '\r' || c == '\n' || c == '/');
        return sp + other + tail;
    }
    let ws = run(s, pos, is_space);
    if ws > 0 {
        if let Some(last) = (0..ws).rev().find(|&i| matches!(s[pos + i], '\r' | '\n')) {
            return last + 1;
        }
        let n = ws_not_before_nonspace(s, pos);
        return if n > 0 { n } else { ws };
    }
    0
}

fn m_single_number(s: &[char], pos: usize) -> usize {
    usize::from(is_number(s[pos]))
}
fn m_numbers(s: &[char], pos: usize) -> usize {
    run(s, pos, is_number)
}
fn m_three_ascii_digits(s: &[char], pos: usize) -> usize {
    if pos + 3 <= s.len() && s[pos..pos + 3].iter().all(|c| c.is_ascii_digit()) {
        3
    } else {
        0
    }
}
/// `[\p{P}\$\+<=>\^~\|]+`
fn m_default_punct(s: &[char], pos: usize) -> usize {
    run(s, pos, |c| {
        is_punct(c) || matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|')
    })
}

/// Split every piece on the matcher: matches and the gaps between them both
/// become pieces, in order.
fn split_pieces(pieces: Vec<Vec<char>>, m: Matcher) -> Vec<Vec<char>> {
    let mut out = Vec::new();
    for piece in pieces {
        let mut pos = 0;
        let mut gap_start = 0;
        while pos < piece.len() {
            let n = m(&piece, pos);
            if n > 0 {
                if gap_start < pos {
                    out.push(piece[gap_start..pos].to_vec());
                }
                out.push(piece[pos..pos + n].to_vec());
                pos += n;
                gap_start = pos;
            } else {
                pos += 1;
            }
        }
        if gap_start < piece.len() {
            out.push(piece[gap_start..].to_vec());
        }
    }
    out
}

fn pretokenize(pre: PreTokenizer, text: &str) -> Vec<String> {
    let matchers: &[Matcher] = match pre {
        PreTokenizer::Default => &[m_default_punct, m_gpt2, m_numbers, m_three_ascii_digits],
        PreTokenizer::Gpt2 => &[m_gpt2],
        PreTokenizer::Llama3 => &[m_llama3],
        PreTokenizer::Qwen2 => &[m_qwen2],
        PreTokenizer::SmolLm => &[m_single_number, m_gpt2],
        PreTokenizer::Gpt4o => &[m_gpt4o],
    };
    let mut pieces = vec![text.chars().collect::<Vec<char>>()];
    for m in matchers {
        pieces = split_pieces(pieces, *m);
    }
    pieces
        .into_iter()
        .map(|p| p.into_iter().collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spm() -> Tokenizer {
        let tokens: Vec<String> = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "h",
            "e",
            "l",
            "o",
            "\u{2581}he",
            "ll",
            "\u{2581}hello",
            "<0xC3>",
            "<0xA9>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores = vec![
            0.0, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0, -2.0, -0.5, -0.5, 0.5, 0.0, 0.0,
        ];
        let types = vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 6, 6];
        let mut t = Tokenizer::from_parts(
            VocabKind::Spm,
            PreTokenizer::Default,
            tokens,
            scores,
            types,
            &[],
        );
        t.unk_id = Some(0);
        t
    }

    #[test]
    fn spm_merges_by_score() {
        let tok = spm();
        // " hello" -> ▁ h e l l o; the only adjacent pair that is itself a
        // token is "ll", so "▁he" and "▁hello" are never reached.
        assert_eq!(tok.encode("hello"), vec![1, 3, 4, 5, 9, 7]);
    }

    #[test]
    fn spm_byte_fallback_and_decode() {
        let tok = spm();
        let ids = tok.encode_with("é", false, false);
        assert_eq!(ids, vec![3, 11, 12]);
        assert_eq!(tok.decode(&ids), " é");
    }

    #[test]
    fn spm_special_tokens_are_parsed() {
        let tok = spm();
        assert_eq!(tok.encode_with("</s>", false, true), vec![2]);
        // Without special parsing the marker is ordinary text.
        assert_ne!(tok.encode_with("</s>", false, false), vec![2]);
    }

    #[test]
    fn control_tokens_are_not_rendered() {
        let tok = spm();
        assert_eq!(tok.decode_token(1), "");
        assert_eq!(tok.decode(&[10]), " hello");
        assert!(tok.is_eog(2));
        assert!(!tok.is_eog(0));
    }

    #[test]
    fn stream_decoder_joins_split_characters() {
        let tok = spm();
        let mut dec = TokenDecoder::new();
        assert_eq!(dec.push(&tok, 11), "");
        assert_eq!(dec.push(&tok, 12), "é");
        assert_eq!(dec.finish(), "");
    }

    #[test]
    fn byte_symbol_mapping_roundtrips() {
        assert_eq!(byte_to_symbol(b' '), 'Ġ');
        assert_eq!(byte_to_symbol(b'\n'), 'Ċ');
        assert_eq!(byte_to_symbol(b'a'), 'a');
        for b in 0..=255u8 {
            assert_eq!(symbol_to_bytes(byte_to_symbol(b)), vec![b]);
        }
    }

    fn words(pre: PreTokenizer, s: &str) -> Vec<String> {
        pretokenize(pre, s)
    }

    #[test]
    fn gpt2_pretokenizer() {
        assert_eq!(
            words(PreTokenizer::Gpt2, "Hello world, it's 42!"),
            vec!["Hello", " world", ",", " it", "'s", " 42", "!"]
        );
        assert_eq!(words(PreTokenizer::Gpt2, "a  b"), vec!["a", " ", " b"]);
    }

    #[test]
    fn llama3_pretokenizer() {
        assert_eq!(
            words(PreTokenizer::Llama3, "Hello world 12345"),
            vec!["Hello", " world", " ", "123", "45"]
        );
        assert_eq!(
            words(PreTokenizer::Llama3, "a\n\nb"),
            vec!["a", "\n\n", "b"]
        );
        assert_eq!(words(PreTokenizer::Llama3, "I'M"), vec!["I", "'M"]);
    }

    #[test]
    fn gpt4o_pretokenizer() {
        assert_eq!(
            words(PreTokenizer::Gpt4o, "Hello World's HTTPServer 12345"),
            vec!["Hello", " World's", " HTTPServer", " ", "123", "45"]
        );
        assert_eq!(
            words(PreTokenizer::Gpt4o, "a/b\n\n  c"),
            vec!["a", "/b", "\n\n", " ", " c"]
        );
        assert_eq!(
            words(PreTokenizer::Gpt4o, "x.//\ny"),
            vec!["x", ".//\n", "y"]
        );
        assert_eq!(
            words(PreTokenizer::Gpt4o, "naïve CAFÉs"),
            vec!["naïve", " CAFÉs"]
        );
    }

    #[test]
    fn qwen2_pretokenizer_splits_digits() {
        assert_eq!(
            words(PreTokenizer::Qwen2, "x 123"),
            vec!["x", " ", "1", "2", "3"]
        );
    }

    #[test]
    fn bpe_encode_decode() {
        let tokens: Vec<String> = ["h", "i", "Ġ", "hi", "Ġhi", "<|end|>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let merges = vec!["h i".to_string(), "Ġ hi".to_string()];
        let tok = Tokenizer::from_parts(
            VocabKind::Bpe,
            PreTokenizer::Gpt2,
            tokens,
            vec![],
            vec![1, 1, 1, 1, 1, 3],
            &merges,
        );
        let ids = tok.encode("hi hi<|end|>");
        assert_eq!(ids, vec![3, 4, 5]);
        assert_eq!(tok.decode(&ids), "hi hi");
    }
}
