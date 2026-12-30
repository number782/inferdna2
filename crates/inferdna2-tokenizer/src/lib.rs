//! Byte-level BPE tokenizer built from GGUF tokenizer metadata (Qwen2/Qwen3 style,
//! plus Pixtral/Tekken for Dory 2.0).
//!
//! Verified against the reference `tokenizer.json` (see `inferdna2 tok` / tests). Special
//! tokens (GGUF token_type 3 = control, 4 = user_defined) are matched directly in the
//! input before BPE; normal text is regex-split with the model's pre-tokenizer pattern,
//! byte-level mapped, then merged with the GGUF merge ranks.

use fancy_regex::Regex;
use inferdna2_gguf::Gguf;
use std::collections::HashMap;

mod spm;

/// Qwen2/Qwen3 pre-tokenizer pattern (from tokenizer.json / llama.cpp "qwen2" pre).
pub const QWEN2_PRETOKENIZER: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 / Qwen4 pre-tokenizer (llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35`):
/// case-explicit contractions, Unicode marks in words, and numbers split one
/// digit at a time. Used by `tokenizer.ggml.pre = "qwen35"` (Qwen3.5 dense,
/// qwen35moe, Qwen4).
pub const QWEN35_PRETOKENIZER: &str =
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama 4 / Muse-Glimmer pre-tokenizer (llama.cpp `LLAMA_VOCAB_PRE_TYPE_GPT4O`
/// for `tokenizer.ggml.pre = "llama4"`): letter-case run splitting with
/// optional contractions, 1-3 digit groups, punctuation runs including `/`
/// and line breaks.
pub const LLAMA4_PRETOKENIZER: &str =
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pixtral / Tekken pre-tokenizer for `tokenizer.ggml.pre = "pixtral"` (Dory 2.0).
///
/// llama.cpp maps `pixtral` to `LLAMA_VOCAB_PRE_TYPE_TEKKEN`; the pattern below
/// is the fork reference's (`shan18/llama.cpp` `nemotron-academia`) adapted
/// tokenizer.json regex. It splits letter runs at case boundaries (the
/// `[^a-z]`/`[^A-Z]` lookahead trick is the collapsed-Unicode form of
/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`, etc.),
/// numbers one digit at a time, punctuation runs (including trailing `/` and
/// newlines), and whitespace. Unlike `llama4` there are no contraction rules.
pub const PIXTRAL_PRETOKENIZER: &str =
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;
pub const TOKEN_TYPE_BYTE: i32 = 6;

fn build_byte_encoder() -> [char; 256] {
    let mut present = [false; 256];
    for b in (0x21u16..=0x7E).chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        present[b as usize] = true;
    }
    let mut enc = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256usize {
        if present[b] {
            enc[b] = char::from_u32(b as u32).unwrap();
        } else {
            enc[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    enc
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub n_vocab: usize,
    tok_to_id: HashMap<String, u32>,
    /// merge key is "left right" (space-separated mapped strings) -> rank.
    merges: HashMap<String, u32>,
    /// (special string, id), sorted by byte length descending.
    specials: Vec<(String, u32)>,
    pub eos_id: u32,
    pub eot_id: u32,
    pub bos_id: Option<u32>,
    /// GPT-2-style tokenizers: prepend BOS in `encode` when GGUF
    /// `tokenizer.ggml.add_bos_token` is true (Muse-Glimmer; Qwen sets false).
    add_bos: bool,
    pub pad_id: Option<u32>,
    pub pre: String,
    /// `tokenizer.chat_template` from the GGUF (Jinja), if present.
    chat_template: Option<String>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    re: Regex,
    /// SPM (`tokenizer.ggml.model = "llama"`, ERNIE-4.5) mode.
    spm: bool,
    /// `inkling2` pre-tokenizer: if a pre-tokenized word is exactly one vocab
    /// token, emit it without running BPE merges (llama.cpp `ignore_merges`).
    ignore_merges: bool,
    spm_scores: Vec<f32>,
    byte_tokens: [u32; 256],
    spm_add_bos: bool,
    spm_add_space_prefix: bool,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let model = g
            .get_str("tokenizer.ggml.model")
            .ok_or("tokenizer.ggml.model missing")?
            .to_string();
        let spm = match model.as_str() {
            "gpt2" => false,
            "llama" => true,
            other => {
                return Err(format!(
                    "unsupported tokenizer.ggml.model '{other}' (gpt2 and llama/SPM implemented)"
                ));
            }
        };
        let pre = g
            .get_str("tokenizer.ggml.pre")
            .unwrap_or(if spm { "default" } else { "qwen2" })
            .to_string();
        if spm {
            if pre != "default" {
                return Err(format!(
                    "unsupported tokenizer.ggml.pre '{pre}' for SPM (expected default)"
                ));
            }
        } else if pre != "qwen2"
            && pre != "qwen3"
            && pre != "qwen35"
            && pre != "qwen4"
            && pre != "llama4"
            && pre != "inkling2"
            && pre != "pixtral"
            && pre != "joyai-llm"
        {
            return Err(format!(
                "unsupported tokenizer.ggml.pre '{pre}' (expected qwen2, qwen3, qwen35, qwen4, llama4, inkling2, pixtral or joyai-llm)"
            ));
        }
        let ignore_merges = pre == "inkling2" || pre == "pixtral";

        let tokens = g
            .get_string_array("tokenizer.ggml.tokens")
            .ok_or("tokenizer.ggml.tokens missing")?;
        let type_values = g
            .get_array("tokenizer.ggml.token_type")
            .ok_or("tokenizer.ggml.token_type missing")?;
        if type_values.len() != tokens.len() {
            return Err(format!(
                "token_type length {} != tokens length {}",
                type_values.len(),
                tokens.len()
            ));
        }
        let token_types: Vec<i32> = type_values
            .iter()
            .map(|v| v.as_i64().unwrap_or(TOKEN_TYPE_NORMAL as i64) as i32)
            .collect();

        let mut merges = HashMap::new();
        if !spm {
            let merge_strings = g
                .get_string_array("tokenizer.ggml.merges")
                .ok_or("tokenizer.ggml.merges missing")?;
            merges.reserve(merge_strings.len());
            for (rank, m) in merge_strings.iter().enumerate() {
                let Some((a, b)) = m.split_once(' ') else {
                    return Err(format!("malformed merge entry #{rank}: {m:?}"));
                };
                merges.insert(format!("{a} {b}"), rank as u32);
            }
        }

        let mut tok_to_id = HashMap::with_capacity(tokens.len());
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (i, tok) in tokens.iter().enumerate() {
            let ty = token_types[i];
            match ty {
                TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED => {
                    specials.push((tok.clone(), i as u32));
                }
                TOKEN_TYPE_UNUSED => {}
                _ => {
                    tok_to_id.insert(tok.clone(), i as u32);
                }
            }
        }
        // Longest first so overlapping specials match the longest; stable by id.
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let byte_encoder = build_byte_encoder();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &c) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(c, b as u8);
        }

        let mut spm_scores: Vec<f32> = Vec::new();
        let mut byte_tokens = [0u32; 256];
        if spm {
            let sv = g
                .get_array("tokenizer.ggml.scores")
                .ok_or("tokenizer.ggml.scores missing (SPM tokenizer)")?;
            if sv.len() != tokens.len() {
                return Err(format!(
                    "tokenizer.ggml.scores length {} != tokens length {}",
                    sv.len(),
                    tokens.len()
                ));
            }
            spm_scores = sv.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect();
            let mut seen = [false; 256];
            for (i, tok) in tokens.iter().enumerate() {
                if token_types[i] == TOKEN_TYPE_BYTE && tok.len() == 6 {
                    let b = tok.as_bytes();
                    if &b[..3] == b"<0x" && b[5] == b'>' {
                        if let Ok(v) = u8::from_str_radix(&tok[3..5], 16) {
                            byte_tokens[v as usize] = i as u32;
                            seen[v as usize] = true;
                        }
                    }
                }
            }
            if !seen.iter().all(|&x| x) {
                return Err("SPM tokenizer: incomplete <0xXX> byte token table".into());
            }
        }

        let mut eos_id = g.get_u32("tokenizer.ggml.eos_token_id").unwrap_or_else(|| {
            tokens
                .iter()
                .position(|s| s == "<|im_end|>" || s == "</s>")
                .unwrap_or(if spm { 2 } else { 151645 }) as u32
        });
        if spm && g.get_u32("tokenizer.ggml.eos_token_id").is_none() {
            if let Some(i) = tokens.iter().position(|s| s == "</s>") {
                eos_id = i as u32;
            }
        }
        let eot_id = g
            .get_u32("tokenizer.ggml.eot_token_id")
            .or_else(|| {
                tokens
                    .iter()
                    .position(|s| s == "<|im_end|>")
                    .map(|i| i as u32)
            })
            .unwrap_or(eos_id);
        let mut bos_id = g.get_u32("tokenizer.ggml.bos_token_id");
        if spm && bos_id.is_none() {
            bos_id = Some(tokens.iter().position(|s| s == "<s>").unwrap_or(1) as u32);
        }
        let add_bos = if spm || (ignore_merges && pre != "pixtral") {
            false
        } else if pre == "pixtral" {
            // llama.cpp maps `pixtral` to TEKKEN, whose pre-type default is
            // add_bos=true, then lets `tokenizer.ggml.add_bos_token` override it.
            // Dory 2.0 writes add_bos_token=false, so no BOS is prepended.
            g.metadata
                .get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(true)
        } else {
            g.metadata
                .get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        };
        let pad_id = g.get_u32("tokenizer.ggml.padding_token_id");
        let re = Regex::new(if pre == "qwen35" || pre == "qwen4" {
            QWEN35_PRETOKENIZER
        } else if pre == "llama4" || pre == "inkling2" {
            LLAMA4_PRETOKENIZER
        } else if pre == "pixtral" {
            PIXTRAL_PRETOKENIZER
        } else {
            QWEN2_PRETOKENIZER
        })
            .map_err(|e| format!("pre-tokenizer regex compile failed: {e}"))?;
        let chat_template = g
            .get_str("tokenizer.chat_template")
            .map(|s| s.to_string());
        let spm_add_bos = if spm {
            g.metadata
                .get("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(true)
        } else {
            false
        };
        let spm_add_space_prefix = if spm {
            g.metadata
                .get("tokenizer.ggml.add_space_prefix")
                .and_then(|v| v.as_bool())
                .unwrap_or(true)
        } else {
            false
        };

        Ok(Self {
            tokens,
            token_types,
            n_vocab: type_values.len(),
            tok_to_id,
            merges,
            specials,
            eos_id,
            eot_id,
            bos_id,
            add_bos,
            pad_id,
            pre,
            chat_template,
            byte_encoder,
            byte_decoder,
            re,
            spm,
            ignore_merges,
            spm_scores,
            byte_tokens,
            spm_add_bos,
            spm_add_space_prefix,
        })
    }

    pub fn specials(&self) -> &[(String, u32)] {
        &self.specials
    }

    pub fn token_to_id(&self, s: &str) -> Option<u32> {
        self.tok_to_id.get(s).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    /// True for SentencePiece tokenizers (JSON grammar decoding is BPE-only).
    pub fn is_spm(&self) -> bool {
        self.spm
    }

    /// Raw byte expansion of one token id (inverse byte-encoder for normal
    /// tokens; literal UTF-8 bytes for control/user-defined tokens). Used by
    /// the constrained-decoding byte grammar (round 123).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let Some(tok) = self.tokens.get(id as usize) else {
            return out;
        };
        let ty = self
            .token_types
            .get(id as usize)
            .copied()
            .unwrap_or(TOKEN_TYPE_NORMAL);
        if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
            out.extend_from_slice(tok.as_bytes());
            return out;
        }
        for c in tok.chars() {
            if let Some(&b) = self.byte_decoder.get(&c) {
                out.push(b);
            }
        }
        out
    }

    pub fn is_special(&self, id: u32) -> bool {
        matches!(
            self.token_types.get(id as usize).copied().unwrap_or(TOKEN_TYPE_NORMAL),
            TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED
        )
    }

    pub fn is_normal(&self, id: u32) -> bool {
        self.token_types.get(id as usize).copied().unwrap_or(TOKEN_TYPE_NORMAL)
            == TOKEN_TYPE_NORMAL
    }

    fn bpe(&self, mapped: &str) -> Vec<u32> {
        let mut parts: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                let key = format!("{} {}", parts[i], parts[i + 1]);
                if let Some(&r) = self.merges.get(&key) {
                    if best.map(|(_, br)| r < br).unwrap_or(true) {
                        best = Some((i, r));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts[i] = merged;
            parts.remove(i + 1);
        }
        let mut ids = Vec::with_capacity(parts.len());
        for p in parts {
            if let Some(&id) = self.tok_to_id.get(&p) {
                ids.push(id);
            } else {
                // Fallback: per-character tokens (byte-level), else drop.
                for c in p.chars() {
                    let s = c.to_string();
                    if let Some(&id) = self.tok_to_id.get(&s) {
                        ids.push(id);
                    }
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        for m in self.re.find_iter(text) {
            let Ok(m) = m else { continue };
            let piece = m.as_str();
            if piece.is_empty() {
                continue;
            }
            let mapped: String = piece
                .bytes()
                .map(|b| self.byte_encoder[b as usize])
                .collect();
            if self.ignore_merges {
                if let Some(&id) = self.tok_to_id.get(&mapped) {
                    out.push(id);
                    continue;
                }
            }
            out.extend(self.bpe(&mapped));
        }
    }

    fn encode_spm_plain(&self, raw: &str, prepend_space: bool, out: &mut Vec<u32>) {
        if raw.is_empty() {
            return;
        }
        let mut t: String = raw.replace(' ', "\u{2581}");
        if prepend_space {
            t.insert(0, '\u{2581}');
        }
        match spm::tokenize_spm(&t, &self.tok_to_id, &self.spm_scores, &self.byte_tokens) {
            Ok(ids) => out.extend(ids),
            Err(_) => {
                for &b in t.as_bytes() {
                    out.push(self.byte_tokens[b as usize]);
                }
            }
        }
    }

    /// One SPM fragment (specials + plain runs), carrying the `prepend_space`
    /// state across sentinel-split segments: true while the next plain run
    /// starts a fresh fragment (text start or right after a special), false
    /// once text or override ids have already been emitted in this fragment.
    fn encode_spm_fragment(&self, text: &str, out: &mut Vec<u32>, prepend_next: &mut bool) {
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut best: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(i) = rest.find(s.as_str()) {
                    match best {
                        Some((bi, _, _)) if bi <= i => {}
                        _ => best = Some((i, s.len(), *id)),
                    }
                }
            }
            if let Some((i, slen, id)) = best {
                if i > 0 {
                    self.encode_spm_plain(&rest[..i], *prepend_next, out);
                    *prepend_next = false;
                }
                out.push(id);
                pos += i + slen;
                // llama.cpp: prepend_space = add_space_prefix && !prepend_first
                *prepend_next = self.spm_add_space_prefix;
            } else {
                self.encode_spm_plain(rest, *prepend_next, out);
                *prepend_next = false;
                break;
            }
        }
    }

    /// SPM encode: BOS (if add_bos) + fragments split on control/user-defined
    /// tokens; raw fragments are space-escaped, get a leading U+2581 when the
    /// model has add_space_prefix (always for SPM `default`), then merged.
    fn encode_spm(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.spm_add_bos {
            if let Some(b) = self.bos_id {
                out.push(b);
            }
        }
        let mut prepend = self.spm_add_space_prefix;
        self.encode_spm_fragment(text, &mut out, &mut prepend);
        out
    }

    fn decode_spm(&self, ids: &[u32]) -> String {
        const TOKEN_TYPE_UNKNOWN: i32 = 2;
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            let ty = self
                .token_types
                .get(id as usize)
                .copied()
                .unwrap_or(TOKEN_TYPE_NORMAL);
            match ty {
                TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNUSED => {}
                TOKEN_TYPE_USER_DEFINED => bytes.extend_from_slice(tok.as_bytes()),
                TOKEN_TYPE_BYTE => {
                    if tok.len() == 6 {
                        if let Ok(v) = u8::from_str_radix(&tok[3..5], 16) {
                            bytes.push(v);
                        }
                    }
                }
                _ => {
                    for c in tok.chars() {
                        if c == '\u{2581}' {
                            bytes.push(b' ');
                        } else {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// GPT-2/BPE core: specials matched case-sensitively at the earliest byte
    /// offset, plain runs between them mapped through the byte encoder + BPE.
    /// No BOS handling (callers wrap it).
    fn encode_gpt2_core(&self, text: &str, out: &mut Vec<u32>) {
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut best: Option<(usize, usize, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(i) = rest.find(s.as_str()) {
                    match best {
                        Some((bi, _, _)) if bi <= i => {}
                        _ => best = Some((i, s.len(), *id)),
                    }
                }
            }
            if let Some((i, slen, id)) = best {
                if i > 0 {
                    self.encode_plain(&rest[..i], out);
                }
                out.push(id);
                pos += i + slen;
            } else {
                self.encode_plain(rest, out);
                break;
            }
        }
    }

    /// Encode text; special tokens embedded in `text` are emitted as their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.spm {
            return self.encode_spm(text);
        }
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos_id {
                out.push(b);
            }
        }
        self.encode_gpt2_core(text, &mut out);
        // If the text itself started with the BOS special token, do not emit it
        // twice (e.g. a caller passing an already-prefixed Muse chat prompt).
        if self.add_bos {
            if let Some(b) = self.bos_id {
                if out.len() >= 2 && out[0] == b && out[1] == b {
                    out.remove(0);
                }
            }
        }
        out
    }

    /// Encode `text` like [`Tokenizer::encode`], but replace every occurrence of
    /// a `(sentinel, ids)` override's sentinel substring with `ids` verbatim.
    /// Used by the serve crate's assistant token-id history: the chat prompt is
    /// rendered with unique sentinels in place of prior assistant contents and
    /// the exact generated content token ids are spliced back in.
    ///
    /// Determinism / edge cases:
    /// - Empty `overrides` (or none with a non-empty sentinel occurring in
    ///   `text`) returns `encode(text)` exactly.
    /// - Scans left to right for non-empty sentinels; at the same start offset
    ///   the longer sentinel wins, then the earlier override in the slice. Empty
    ///   sentinel strings are ignored. Empty `ids` delete the sentinel (emit no
    ///   tokens); unmatched override entries are ignored.
    /// - Plain segments between sentinels are encoded with the same special
    ///   token / BOS / SPM-space-prefix rules as `encode`: GPT-2 BOS is emitted
    ///   once at the very start and the leading double-BOS dedupe is preserved
    ///   only when the first token after BOS comes from text (not an override);
    ///   SPM carries `prepend_space` across split segments (true at text start
    ///   and after specials, false after text/override ids).
    /// - A sentinel-like string in ordinary text is not special unless it equals
    ///   one of the override sentinels (callers choose sentinels absent from all
    ///   message fields).
    pub fn encode_with_overrides(
        &self,
        text: &str,
        overrides: &[(String, Vec<u32>)],
    ) -> Vec<u32> {
        if overrides.iter().all(|(s, _)| s.is_empty()) {
            return self.encode(text);
        }
        if self.spm {
            let mut out = Vec::new();
            if self.spm_add_bos {
                if let Some(b) = self.bos_id {
                    out.push(b);
                }
            }
            let mut prepend = self.spm_add_space_prefix;
            let mut pos = 0usize;
            while let Some((i, slen, oi)) = next_override(text, pos, overrides) {
                if i > pos {
                    self.encode_spm_fragment(&text[pos..i], &mut out, &mut prepend);
                }
                let ids = &overrides[oi].1;
                if !ids.is_empty() {
                    out.extend_from_slice(ids);
                    prepend = false;
                }
                pos = i + slen;
            }
            if pos < text.len() {
                self.encode_spm_fragment(&text[pos..], &mut out, &mut prepend);
            }
            return out;
        }
        let bos = if self.add_bos { self.bos_id } else { None };
        let mut out = Vec::new();
        if let Some(b) = bos {
            out.push(b);
        }
        // Whether the leading double-BOS dedupe has been decided: it applies
        // only if the first emitted token (besides BOS) comes from text.
        let mut text_started = false;
        let mut pos = 0usize;
        while let Some((i, slen, oi)) = next_override(text, pos, overrides) {
            if i > pos {
                let start = out.len();
                let at_stream_start = start == usize::from(bos.is_some());
                self.encode_gpt2_core(&text[pos..i], &mut out);
                if at_stream_start {
                    text_started = true;
                    if let Some(b) = bos {
                        if out.len() > 1 && out[0] == b && out[1] == b {
                            out.remove(0);
                        }
                    }
                }
            }
            let ids = &overrides[oi].1;
            if !ids.is_empty() {
                out.extend_from_slice(ids);
                if !text_started {
                    text_started = true; // an override, not text, started the stream
                }
            }
            pos = i + slen;
        }
        if pos < text.len() {
            let start = out.len();
            let at_stream_start = start == usize::from(bos.is_some());
            self.encode_gpt2_core(&text[pos..], &mut out);
            if at_stream_start {
                if let Some(b) = bos {
                    if out.len() > 1 && out[0] == b && out[1] == b {
                        out.remove(0);
                    }
                }
            }
        }
        out
    }

    /// Decode token ids to text. Special tokens are emitted as their literal strings.
    pub fn decode(&self, ids: &[u32]) -> String {
        if self.spm {
            return self.decode_spm(ids);
        }
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            let ty = self
                .token_types
                .get(id as usize)
                .copied()
                .unwrap_or(TOKEN_TYPE_NORMAL);
            if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
                bytes.extend_from_slice(tok.as_bytes());
            } else {
                for c in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&c) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Next override sentinel occurrence in `text` at/after byte offset `from`:
/// `(start_byte, sentinel_len, override_index)`. Earliest start wins; ties
/// prefer the longer sentinel, then the earlier override entry. Empty sentinels
/// are ignored; `from` and all returned offsets are UTF-8 char boundaries.
fn next_override(
    text: &str,
    from: usize,
    overrides: &[(String, Vec<u32>)],
) -> Option<(usize, usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    for (oi, (s, _)) in overrides.iter().enumerate() {
        if s.is_empty() {
            continue;
        }
        let Some(rel) = text[from..].find(s.as_str()) else {
            continue;
        };
        let cand = (from + rel, s.len(), oi);
        best = match best {
            None => Some(cand),
            Some(cur) => {
                let better = cand.0 < cur.0
                    || (cand.0 == cur.0
                        && (cand.1 > cur.1 || (cand.1 == cur.1 && cand.2 < cur.2)));
                if better {
                    Some(cand)
                } else {
                    Some(cur)
                }
            }
        };
    }
    best
}

/// OpenAI-style function call carried by a [`ToolCall`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct FunctionCall {
    #[serde(default)]
    pub name: String,
    /// Arguments as a JSON value (normally an object). OpenAI's wire form is a
    /// JSON-encoded string; `inferdna2-serve` parses that string for template
    /// rendering and re-serializes it for responses. Templates accept either a
    /// mapping (Qwen3.5/Qwen4) or a string (Qwen3).
    #[serde(default)]
    pub arguments: serde_json::Value,
}

impl Default for FunctionCall {
    fn default() -> Self {
        Self {
            name: String::new(),
            arguments: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

/// OpenAI-style tool call (`id` / `type:"function"` / `function{name,arguments}`)
/// attached to an assistant [`ChatMessage`] and serialized into the GGUF chat
/// template context so models can see their earlier calls when replaying a
/// tool round-trip.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    #[serde(default)]
    pub function: FunctionCall,
}

fn default_tool_type() -> String {
    "function".to_string()
}

impl Default for ToolCall {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: default_tool_type(),
            function: FunctionCall::default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Number of image placeholders to render before `content` (`<|patch|>`
    /// per image in the Muse template). 0 for text-only messages.
    pub images: usize,
    /// Assistant `tool_calls` to replay in the prompt (empty for normal
    /// text/vision messages).
    pub tool_calls: Vec<ToolCall>,
    /// `role:"tool"` result's matching call id (`tool_call_id`).
    pub tool_call_id: Option<String>,
    /// Optional OpenAI `name` field (e.g. tool/function name on `tool`
    /// messages, or a participant name on user/assistant messages).
    pub name: Option<String>,
}

impl Tokenizer {
    /// The GGUF `tokenizer.chat_template` Jinja source, if the model provides one.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// Render a chat conversation with the model's GGUF `tokenizer.chat_template`
    /// (Jinja via minijinja), with `enable_thinking` controlling Qwen3's thinking
    /// toggle. Falls back to the built-in Qwen3 ChatML formatter if the model has no
    /// template; returns an error if a template is present but cannot be rendered
    /// (so template/version mismatches are visible rather than silently ignored).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
    ) -> Result<String, String> {
        self.render_chat_with_tools(messages, enable_thinking, &[])
    }

    /// Like [`Tokenizer::render_chat`], but also passes OpenAI-style `tools`
    /// (function specs) into the GGUF Jinja template context and serializes
    /// assistant `tool_calls` / `tool` result fields on the messages. With
    /// empty `tools` and no tool fields on `messages` the rendered prompt is
    /// identical to [`Tokenizer::render_chat`] (the tool compatibility helpers
    /// are only installed when tools/tool messages are present).
    pub fn render_chat_with_tools(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
        tools: &[serde_json::Value],
    ) -> Result<String, String> {
        render_chat_template(
            &self.pre,
            self.chat_template.as_deref(),
            messages,
            enable_thinking,
            tools,
        )
    }
}

/// Shared implementation of [`Tokenizer::render_chat_with_tools`]; also used
/// directly by tests with explicit Jinja template fixtures.
fn render_chat_template(
    pre: &str,
    chat_template: Option<&str>,
    messages: &[ChatMessage],
    enable_thinking: bool,
    tools: &[serde_json::Value],
) -> Result<String, String> {
    let Some(tmpl) = chat_template else {
        return Ok(format_chat_qwen3(messages, enable_thinking));
    };
        #[derive(serde::Serialize)]
        struct Part<'a> {
            #[serde(rename = "type")]
            kind: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            text: Option<&'a str>,
        }
        #[derive(serde::Serialize)]
        #[serde(untagged)]
        enum Content<'a> {
            Text(&'a str),
            Parts(Vec<Part<'a>>),
        }
        #[derive(serde::Serialize)]
        struct Msg<'a> {
            role: &'a str,
            content: Content<'a>,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            tool_calls: Vec<&'a ToolCall>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_call_id: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            name: Option<&'a str>,
        }
        let msgs: Vec<Msg> = messages
            .iter()
            .map(|m| {
                let content = if m.images == 0 {
                    Content::Text(m.content.as_str())
                } else {
                    let mut parts: Vec<Part> = Vec::with_capacity(m.images + 1);
                    for _ in 0..m.images {
                        parts.push(Part {
                            kind: "image",
                            text: None,
                        });
                    }
                    if !m.content.is_empty() {
                        parts.push(Part {
                            kind: "text",
                            text: Some(m.content.as_str()),
                        });
                    }
                    Content::Parts(parts)
                };
                Msg {
                    role: m.role.as_str(),
                    content,
                    tool_calls: m.tool_calls.iter().collect(),
                    tool_call_id: m.tool_call_id.as_deref(),
                    name: m.name.as_deref(),
                }
            })
            .collect();
        let tool_mode = !tools.is_empty()
            || messages.iter().any(|m| {
                !m.tool_calls.is_empty() || m.tool_call_id.is_some() || m.role == "tool"
            });
        let mut env = minijinja::Environment::new();
        // ERNIE-4.5 templates call Python-style `str.startswith` / `str.endswith`
        // (only in the multi-step-tool guard); expose them as functions and
        // rewrite the two call sites so minijinja can render the template.
        env.add_function("startswith", |s: String, p: String| s.starts_with(&p));
        env.add_function("endswith", |s: String, p: String| s.ends_with(&p));
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        // Muse's template prepends `Current date: <now>` via
        // `strftime_now('%Y-%m-%d')` (llama.cpp defines it too); without it the
        // date line is dropped and prompts drift from the reference.
        env.add_function("strftime_now", |fmt: String| -> String {
            strftime_now_format(&fmt)
        });
        // Tool templates (Qwen3 / Qwen3.5 / Qwen4 / ...) need two things
        // minijinja lacks or only ships behind its optional `json` feature:
        //  - a `tojson` filter for tool specs and arguments (matching Jinja2's
        //    HTML-safe escaping);
        //  - Python string methods used in tool/assistant branches
        //    (`split`, `strip`/`lstrip`/`rstrip`, `startswith`, ...).
        // Install them when tools or tool messages are present, and for
        // Dory 2.0 (`pixtral`/Tekken): its chat template uses
        // `content.split(' response')[-1]` on plain multi-turn history even
        // without tools (it wraps assistant history in think tags), which
        // minijinja does not implement natively. Other plain text/vision
        // prompts are unchanged.
        if tool_mode || pre == "pixtral" {
            env.add_filter(
                "tojson",
                |v: minijinja::Value| -> Result<minijinja::Value, minijinja::Error> {
                    json_tojs(&v)
                },
            );
            env.set_unknown_method_callback(py_compat_method);
        }
        let tmpl = &rewrite_py_str_methods(tmpl);
        let tmpl = tmpl
            // Transformers' `{% generation %}` assistant-span marker (Muse chat
            // template) has no meaning for prompt rendering; drop it.
            .replace("{%- generation %}", "{#- generation -#}")
            .replace("{% generation %}", "{# generation #}")
            .replace("{%- endgeneration %}", "{#- endgeneration -#}")
            .replace("{% endgeneration %}", "{# endgeneration #}")
            .replace("{%- generation -%}", "{#- generation -#}")
            .replace("{%- endgeneration -%}", "{#- endgeneration -#}")
            // minijinja maps have no `.get(key)` method; rewrite single-arg
            // lookups to item access (undefined when absent, like Jinja).
            .replace(".get('render_timestamp')", "['render_timestamp']")
            .replace(".get('timestamp')", "['timestamp']")
            .replace(".get('name')", "['name']")
            .replace(".get('tool_call_id')", "['tool_call_id']")
            .replace(".get('tool_calls')", "['tool_calls']")
            .replace(".get('reasoning_content')", "['reasoning_content']")
            .replace(".get('reasoning')", "['reasoning']")
            .replace(".get('content')", "['content']")
            .replace(".get('recipient')", "['recipient']")
            .replace(".get('end_turn')", "['end_turn']")
            // Muse content parts (`render_content`): minijinja maps have no
            // `.get(key, default)`; item access + default filter matches Jinja.
            .replace("part.get('type', '')", "part['type'] | default('')")
            .replace("part.get('text', '')", "part['text'] | default('')")
            .replace("part.get('type')", "part['type']")
            .replace("part.get('text')", "part['text']")
            .replace(
                "message.content.startswith('<tool_output>')",
                "startswith(message.content, '<tool_output>')",
            )
            .replace(
                "message.content.endswith('</tool_output>')",
                "endswith(message.content, '</tool_output>')",
            )
            // Qwen3.5's template guards the multi-step-tool detection with the
            // same Python-style str methods on a rendered content string.
            .replace(
                "content.startswith('<tool_response>')",
                "startswith(content, '<tool_response>')",
            )
            .replace(
                "content.endswith('</tool_response>')",
                "endswith(content, '</tool_response>')",
            )
            // Inkling-2 templates render JSON with Python-Jinja kwargs
            // minijinja's `tojson` does not accept (only `indent` is
            // supported); strip them. `sort_keys=true` is honoured for the
            // tool spec (already built in sorted key order) and for object
            // argument values via `dictsort`; nested `tojson` values of
            // arbitrary objects are emitted in minijinja's map order.
            .replace(
                "tojson(sort_keys=true, separators=(\",\", \":\"))",
                "tojson",
            )
            .replace("tojson(separators=(\",\", \":\"))", "tojson");
        // Remaining Python-dict lookups (`message.get('role')`, `.get('key', default)`)
        // become minijinja item access / default filters (Qwen4's template uses
        // `message.get`, `call.get`, `tool_call.function.get`, ...).
        let tmpl = rewrite_py_map_get(&tmpl);
        env.add_template("chat", &tmpl)
            .map_err(|e| format!("chat template parse error: {e}"))?;
        let tpl = env
            .get_template("chat")
            .map_err(|e| format!("chat template lookup error: {e}"))?;
        // `reasoning_effort` is only injected for Inkling-2; see
        // `chat_template_context` (Muse's template validates a string enum and
        // defaults to `xhigh` when the variable is absent).
        let ctx = chat_template_context(pre, msgs, enable_thinking, tools);
        match tpl.render(ctx) {
            Ok(s) => Ok(s),
            // The Qwen3.5 template also uses Python str.split/rstrip/lstrip for
            // assistant messages containing </think>; minijinja has no string
            // methods. Fall back to the built-in Qwen3 ChatML formatter for
            // this family instead of failing the whole request. Never fall
            // back when tools/tool messages are present: the ChatML fallback
            // cannot render tool specs/calls, so surface the error instead of
            // silently dropping them from the prompt.
            Err(e) if !tool_mode && (pre == "qwen35" || pre == "qwen4") => {
                eprintln!(
                    "[tokenizer] {} chat template render failed ({e}); using built-in ChatML fallback",
                    pre
                );
                Ok(format_chat_qwen3(messages, enable_thinking))
            }
            Err(e) => Err(format!("chat template render error: {e}")),
        }
    }

/// Local civil time `(year, month, day, hour, minute, second)`.
fn local_time_parts() -> (i32, u32, u32, u32, u32, u32) {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct SystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            milliseconds: u16,
        }
        unsafe extern "system" {
            fn GetLocalTime(lp_system_time: *mut SystemTime);
        }
        let mut st = SystemTime::default();
        unsafe {
            GetLocalTime(&mut st);
        }
        (
            st.year as i32,
            st.month as u32,
            st.day as u32,
            st.hour as u32,
            st.minute as u32,
            st.second as u32,
        )
    }
    #[cfg(not(windows))]
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        // civil_from_days (Howard Hinnant)
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        let y = (y + if m <= 2 { 1 } else { 0 }) as i32;
        (
            y,
            m,
            d,
            (rem / 3600) as u32,
            ((rem % 3600) / 60) as u32,
            (rem % 60) as u32,
        )
    }
}

/// Minimal strftime subset for template helpers (`%Y %m %d %H %M %S %y %%`);
/// unknown directives are passed through. Local time on Windows, UTC elsewhere.
pub fn strftime_now_format(fmt: &str) -> String {
    let (y, mo, d, h, mi, s) = local_time_parts();
    let mut out = String::with_capacity(fmt.len() + 8);
    let mut it = fmt.chars().peekable();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out.push_str(&format!("{y:04}")),
            Some('y') => out.push_str(&format!("{:02}", y.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{mo:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('H') => out.push_str(&format!("{h:02}")),
            Some('M') => out.push_str(&format!("{mi:02}")),
            Some('S') => out.push_str(&format!("{s:02}")),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// Build the minijinja chat-template context. Only `pre == "inkling2"` gets
/// `reasoning_effort => 0.9` (the Inkling-2 template default); Muse and other
/// families validate their own string enums (`low|medium|high|xhigh`) or
/// default the variable themselves, so injecting a numeric 0.9 breaks them.
fn chat_template_context<M: serde::Serialize>(
    pre: &str,
    msgs: M,
    enable_thinking: bool,
    tools: &[serde_json::Value],
) -> minijinja::Value {
    if pre == "inkling2" {
        minijinja::context! {
            messages => msgs,
            add_generation_prompt => true,
            enable_thinking => enable_thinking,
            reasoning_effort => 0.9f64,
            tools => tools,
            bos_token => "",
            eos_token => "",
        }
    } else {
        minijinja::context! {
            messages => msgs,
            add_generation_prompt => true,
            enable_thinking => enable_thinking,
            tools => tools,
            bos_token => "",
            eos_token => "",
        }
    }
}

/// `tojson` filter used by tool-call template branches. Mirrors Jinja2 /
/// minijinja's HTML-safe JSON escaping (`<`, `>`, `&`, `'` -> `\uXXXX`).
fn json_tojs(value: &minijinja::Value) -> Result<minijinja::Value, minijinja::Error> {
    let s = serde_json::to_string(value).map_err(|e| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            format!("tojson: {e}"),
        )
    })?;
    let mut rv = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => rv.push_str("\\u003c"),
            '>' => rv.push_str("\\u003e"),
            '&' => rv.push_str("\\u0026"),
            '\'' => rv.push_str("\\u0027"),
            _ => rv.push(c),
        }
    }
    Ok(minijinja::Value::from_safe_string(rv))
}

/// Python-style string methods called from GGUF tool-call template branches
/// (`content.strip()`, `content.split(...)`, `x.startswith(...)`, ...), which
/// minijinja does not implement natively. Only installed for requests carrying
/// tools or tool messages.
fn py_compat_method(
    _state: &minijinja::State,
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> Result<minijinja::Value, minijinja::Error> {
    let unknown = || minijinja::Error::from(minijinja::ErrorKind::UnknownMethod);
    let Some(s) = value.as_str() else {
        return Err(unknown());
    };
    let str_arg = |i: usize| -> Result<&str, minijinja::Error> {
        args.get(i).and_then(|a| a.as_str()).ok_or_else(|| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("{method}() expects a string argument"),
            )
        })
    };
    match method {
        "strip" | "lstrip" | "rstrip" => {
            if args.len() > 1 {
                return Err(unknown());
            }
            let chars = match args.first() {
                Some(a) if !a.is_undefined() && !a.is_none() => Some(a.as_str().ok_or_else(
                    || {
                        minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            format!("{method}() expects a string argument"),
                        )
                    },
                )?),
                _ => None,
            };
            let out = match chars {
                Some(cs) => {
                    let set: Vec<char> = cs.chars().collect();
                    let mut t = s;
                    if method != "rstrip" {
                        t = t.trim_start_matches(|c| set.contains(&c));
                    }
                    if method != "lstrip" {
                        t = t.trim_end_matches(|c| set.contains(&c));
                    }
                    t.to_string()
                }
                None => match method {
                    "strip" => s.trim().to_string(),
                    "lstrip" => s.trim_start().to_string(),
                    _ => s.trim_end().to_string(),
                },
            };
            Ok(minijinja::Value::from(out))
        }
        "split" => {
            if args.len() > 1 {
                return Err(unknown());
            }
            let parts: Vec<String> = match args.first() {
                Some(a) if !a.is_undefined() && !a.is_none() => {
                    let sep = a.as_str().ok_or_else(|| {
                        minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            "split() expects a string separator",
                        )
                    })?;
                    if sep.is_empty() {
                        return Err(minijinja::Error::new(
                            minijinja::ErrorKind::InvalidOperation,
                            "split() separator must not be empty",
                        ));
                    }
                    s.split(sep).map(|x| x.to_string()).collect()
                }
                _ => s.split_whitespace().map(|x| x.to_string()).collect(),
            };
            Ok(minijinja::Value::from(parts))
        }
        "startswith" | "endswith" => {
            if args.len() != 1 {
                return Err(unknown());
            }
            let p = str_arg(0)?;
            let r = if method == "startswith" {
                s.starts_with(p)
            } else {
                s.ends_with(p)
            };
            Ok(minijinja::Value::from(r))
        }
        "replace" => {
            if args.len() < 2 || args.len() > 3 {
                return Err(unknown());
            }
            let from = str_arg(0)?;
            let to = str_arg(1)?;
            Ok(minijinja::Value::from(s.replace(from, to)))
        }
        "lower" => Ok(minijinja::Value::from(s.to_lowercase())),
        "upper" => Ok(minijinja::Value::from(s.to_uppercase())),
        _ => Err(unknown()),
    }
}

/// Rewrite the remaining Python-dict lookups in a chat template into minijinja
/// item access: `.get('key')` -> `['key']`, `.get('key', default)` ->
/// `['key'] | default(default)`. Single-quoted literal keys only (as emitted by
/// the GGUF templates); values/defaults are passed through unchanged.
fn rewrite_py_map_get(tmpl: &str) -> String {
    let mut out = String::with_capacity(tmpl.len());
    let mut rest = tmpl;
    while let Some(pos) = rest.find(".get('") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let key_start = 6; // ".get('"
        let Some(qrel) = after[key_start..].find('\'') else {
            out.push_str(after);
            return out;
        };
        let key_end = key_start + qrel;
        let key = &after[key_start..key_end];
        let tail = &after[key_end + 1..];
        if let Some(t) = tail.strip_prefix(')') {
            out.push_str("['");
            out.push_str(key);
            out.push_str("']");
            rest = t;
        } else if let Some(t) = tail.strip_prefix(',') {
            let t = t.trim_start();
            match t.find(')') {
                Some(cend) => {
                    let default = t[..cend].trim_end();
                    out.push_str("['");
                    out.push_str(key);
                    out.push_str("'] | default(");
                    out.push_str(default);
                    out.push(')');
                    rest = &t[cend + 1..];
                }
                None => {
                    out.push_str(after);
                    return out;
                }
            }
        } else {
            // Not a literal-key get(); leave the text as-is and continue.
            out.push_str(&after[..key_end + 1]);
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

/// Rewrite Python-style `ident.startswith(...)` / `ident.endswith(...)` calls in
/// GGUF chat templates into the minijinja functions registered by `render_chat`
/// (`startswith(ident, ...)` / `endswith(ident, ...)`). Non-identifier receivers
/// are left untouched (the template then falls back to built-in ChatML).
fn rewrite_py_str_methods(tmpl: &str) -> String {
    let mut s = tmpl.to_string();
    for method in ["startswith", "endswith"] {
        let pat = format!(".{method}(");
        let mut search = 0usize;
        loop {
            let Some(rel) = s[search..].find(&pat) else {
                break;
            };
            let pos = search + rel;
            let bytes = s.as_bytes();
            let mut a = pos;
            while a > 0 && (bytes[a - 1].is_ascii_alphanumeric() || bytes[a - 1] == b'_') {
                a -= 1;
            }
            if a == pos {
                search = pos + pat.len();
                continue;
            }
            let ident = s[a..pos].to_string();
            let open = pos + pat.len();
            let mut depth = 1i32;
            let mut i = open;
            let mut quote = 0u8;
            while i < bytes.len() {
                let c = bytes[i];
                if quote != 0 {
                    if c == quote {
                        quote = 0;
                    }
                } else if c == b'\'' || c == b'"' {
                    quote = c;
                } else if c == b'(' {
                    depth += 1;
                } else if c == b')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let args = s[open..i].to_string();
            let new = format!("{method}({ident}, {args})");
            let end = i + 1;
            s.replace_range(a..end, &new);
            search = a + new.len();
        }
    }
    s
}

/// Minimal Qwen3 ChatML rendering (fallback when the GGUF has no chat_template, and
/// the reference used by the tokenizer tests).
pub fn format_chat_qwen3(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str("<|im_start|>");
        s.push_str(&m.role);
        s.push('\n');
        s.push_str(&m.content);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        s.push_str("<think>\n");
    } else {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal byte-level BPE tokenizer for override tests: specials `<s>`/`</s>`
    /// (ids 0/1), one token per byte-encoder char (ids 2..), no merges. The
    /// simple regex only needs to split well enough for single-byte tokens.
    fn fake_byte_tokenizer(add_bos: bool) -> Tokenizer {
        let byte_encoder = build_byte_encoder();
        let mut byte_decoder = std::collections::HashMap::new();
        let mut tokens: Vec<String> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut tok_to_id: HashMap<String, u32> = HashMap::new();
        for s in ["<s>", "</s>"] {
            tok_to_id.insert(s.to_string(), tokens.len() as u32);
            tokens.push(s.to_string());
            token_types.push(TOKEN_TYPE_CONTROL);
        }
        for (b, &c) in byte_encoder.iter().enumerate() {
            let s = c.to_string();
            let id = tokens.len() as u32;
            tok_to_id.insert(s.clone(), id);
            tokens.push(s);
            token_types.push(TOKEN_TYPE_NORMAL);
            byte_decoder.insert(c, b as u8);
        }
        let n_vocab = tokens.len();
        Tokenizer {
            tokens,
            token_types,
            n_vocab,
            tok_to_id,
            merges: HashMap::new(),
            specials: vec![("<s>".to_string(), 0), ("</s>".to_string(), 1)],
            eos_id: 1,
            eot_id: 1,
            bos_id: if add_bos { Some(0) } else { None },
            add_bos,
            pad_id: None,
            pre: "qwen3".to_string(),
            chat_template: None,
            byte_encoder,
            byte_decoder,
            re: Regex::new(r"\p{L}+|\p{N}+|\s+|[^\s\p{L}\p{N}]+").unwrap(),
            spm: false,
            ignore_merges: false,
            spm_scores: Vec::new(),
            byte_tokens: [0; 256],
            spm_add_bos: false,
            spm_add_space_prefix: false,
        }
    }

    fn qwen3_tokenizer() -> Option<Tokenizer> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen3-0.6B-Q4_K_M.gguf");
        if !p.exists() {
            return None;
        }
        let g = inferdna2_gguf::Gguf::open(&p).ok()?;
        Tokenizer::from_gguf(&g).ok()
    }

    #[test]
    fn encode_with_overrides_matches_encode_when_unused() {
        for add_bos in [false, true] {
            let t = fake_byte_tokenizer(add_bos);
            let text = "ab <s> cd";
            assert_eq!(t.encode_with_overrides(text, &[]), t.encode(text));
            assert_eq!(
                t.encode_with_overrides(text, &[("NOPE".to_string(), vec![7, 8])]),
                t.encode(text)
            );
            assert_eq!(
                t.encode_with_overrides(text, &[(String::new(), vec![7])]),
                t.encode(text)
            );
        }
    }

    #[test]
    fn encode_with_overrides_splices_sentinels_and_handles_bos() {
        let t = fake_byte_tokenizer(true);
        let sent = "[[S]]".to_string();
        // BOS emitted once; text starting with the BOS special still dedupes.
        let got =
            t.encode_with_overrides("<s>ab [[S]] cd", &[(sent.clone(), vec![900, 901])]);
        let mut want = vec![0u32];
        t.encode_gpt2_core("ab ", &mut want);
        want.extend([900, 901]);
        t.encode_gpt2_core(" cd", &mut want);
        assert_eq!(got, want);
        // An override at the very start does not trigger the text-derived BOS
        // dedupe, even when its ids start with BOS.
        let got = t.encode_with_overrides("[[S]]x", &[(sent.clone(), vec![0, 0])]);
        let mut want = vec![0u32, 0, 0];
        t.encode_gpt2_core("x", &mut want);
        assert_eq!(got, want);
        // Empty ids delete the sentinel (no tokens emitted).
        let got = t.encode_with_overrides("a [[S]] b", &[(sent.clone(), vec![])]);
        assert_eq!(got, t.encode("a  b"));
        // No BOS on the plain fake tokenizer; override still verbatim.
        let t2 = fake_byte_tokenizer(false);
        let got = t2.encode_with_overrides("a[[S]]b", &[(sent, vec![42])]);
        let mut want = t2.encode("a");
        want.push(42);
        want.extend(t2.encode("b"));
        assert_eq!(got, want);
    }

    #[test]
    fn encode_with_overrides_priority_and_edges() {
        let t = fake_byte_tokenizer(false);
        let ab = "AB".to_string();
        let abc = "ABC".to_string();
        let bc = "BC".to_string();
        // Same start offset: the longer sentinel wins.
        let got = t.encode_with_overrides(
            "xABCy",
            &[(ab.clone(), vec![10]), (abc.clone(), vec![11])],
        );
        let mut want = t.encode("x");
        want.push(11);
        want.extend(t.encode("y"));
        assert_eq!(got, want);
        // Earlier start wins over a longer sentinel starting later.
        let got =
            t.encode_with_overrides("ABC", &[(bc.clone(), vec![12]), (ab.clone(), vec![10])]);
        let mut want = vec![10u32];
        want.extend(t.encode("C"));
        assert_eq!(got, want);
        // Duplicate sentinel: the earlier override entry wins.
        let got =
            t.encode_with_overrides("zABz", &[(ab.clone(), vec![10]), (ab.clone(), vec![12])]);
        let mut want = t.encode("z");
        want.push(10);
        want.extend(t.encode("z"));
        assert_eq!(got, want);
        // Adjacent sentinels; empty sentinels ignored; BA is never reached.
        let got = t.encode_with_overrides(
            "ABAB",
            &[
                (String::new(), vec![9]),
                (ab.clone(), vec![7]),
                ("BA".to_string(), vec![8]),
            ],
        );
        assert_eq!(got, vec![7, 7]);
        // Unmatched sentinel-like text is ordinary text.
        assert_eq!(
            t.encode_with_overrides("hello [[NOPE]]", &[(ab.clone(), vec![7])]),
            t.encode("hello [[NOPE]]")
        );
        // Overlapping sentinel matching at the same offset: longer first.
        let got = t.encode_with_overrides("zABC", &[(ab, vec![10]), (abc, vec![11])]);
        let mut want = t.encode("z");
        want.push(11);
        assert_eq!(got, want);
    }

    #[test]
    fn encode_with_overrides_splices_real_qwen3_template() {
        let Some(tok) = qwen3_tokenizer() else {
            return;
        };
        let content = "The capital of France is Paris.";
        let mut msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "What is the capital of France?".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: content.into(),
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: "And of Italy?".into(),
                ..Default::default()
            },
        ];
        let original = tok.render_chat_with_tools(&msgs, false, &[]).unwrap();
        let sentinel = "\u{E000}DSHTOK0_0\u{E001}";
        msgs[1].content = sentinel.to_string();
        let rendered = tok.render_chat_with_tools(&msgs, false, &[]).unwrap();
        assert!(rendered.contains(sentinel));
        assert_eq!(rendered.replacen(sentinel, content, 1), original);
        // Splicing the content's native ids reproduces the original prompt ids.
        let ids = tok.encode_with_overrides(
            &rendered,
            &[(sentinel.to_string(), tok.encode(content))],
        );
        assert_eq!(ids, tok.encode(&original));
    }

    #[test]
    fn strftime_now_formats_local_date() {
        let s = strftime_now_format("%Y-%m-%d");
        assert_eq!(s.len(), 10, "{s}");
        let b = s.as_bytes();
        assert_eq!(b[4], b'-');
        assert_eq!(b[7], b'-');
        let y: i32 = s[0..4].parse().unwrap();
        let m: u32 = s[5..7].parse().unwrap();
        let d: u32 = s[8..10].parse().unwrap();
        assert!((2020..=2100).contains(&y), "{s}");
        assert!((1..=12).contains(&m), "{s}");
        assert!((1..=31).contains(&d), "{s}");
        assert_eq!(strftime_now_format("%%Y"), "%Y");
        assert_eq!(strftime_now_format("%Q"), "%Q");
        let hms = strftime_now_format("%H:%M:%S");
        assert_eq!(hms.len(), 8, "{hms}");
        assert_eq!(hms.as_bytes()[2], b':');
        assert_eq!(hms.as_bytes()[5], b':');
    }

    #[test]
    fn reasoning_effort_only_injected_for_inkling2() {
        let mut env = minijinja::Environment::new();
        env.add_template("t", "{{ reasoning_effort | default('xhigh') }}")
            .unwrap();
        let tpl = env.get_template("t").unwrap();
        let msgs: Vec<(String, String)> = Vec::new();
        // Muse (and every non-inkling2 family): variable absent -> template default.
        let muse = tpl
            .render(chat_template_context("muse-glimmer", msgs.clone(), false, &[]))
            .unwrap();
        assert_eq!(muse, "xhigh");
        // Muse-like strict validation sees an allowed value, not numeric 0.9.
        let mut venv = minijinja::Environment::new();
        venv.add_template(
            "strict",
            "{% if reasoning_effort is defined and reasoning_effort not in ['low','medium','high','xhigh'] %}bad{% else %}{{ reasoning_effort | default('xhigh') }}{% endif %}",
        )
        .unwrap();
        let strict = venv.get_template("strict").unwrap();
        assert_eq!(
            strict
                .render(chat_template_context("muse-glimmer", msgs.clone(), false, &[]))
                .unwrap(),
            "xhigh"
        );
        // Inkling-2 still gets its numeric default 0.9.
        let ink = tpl
            .render(chat_template_context("inkling2", msgs, false, &[]))
            .unwrap();
        assert_eq!(ink, "0.9");
    }

    #[test]
    fn py_map_get_rewrite_handles_role_and_defaults() {
        assert_eq!(
            rewrite_py_map_get("message.get('role') == 'user'"),
            "message['role'] == 'user'"
        );
        assert_eq!(
            rewrite_py_map_get("item.get('text', '') | default('', true)"),
            "item['text'] | default('') | default('', true)"
        );
        assert_eq!(
            rewrite_py_map_get("tool_call.function.get('name', '')"),
            "tool_call.function['name'] | default('')"
        );
        // Non-literal keys are left untouched.
        assert_eq!(
            rewrite_py_map_get("message.get(key)"),
            "message.get(key)"
        );
    }

    fn weather_tools() -> Vec<serde_json::Value> {
        vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        })]
    }

    #[test]
    fn tojson_matches_jinja_html_safe_escaping() {
        let v = minijinja::Value::from_serialize(serde_json::json!({"a": "<x>&'"}));
        let out = json_tojs(&v).unwrap();
        assert_eq!(
            out.as_str().unwrap(),
            "{\"a\":\"\\u003cx\\u003e\\u0026\\u0027\"}"
        );
    }

    #[test]
    fn qwen3_template_renders_tools_and_tool_roundtrip() {
        let tmpl = include_str!("../../../tools/ref/qwen3_chat_template.jinja");
        let tools = weather_tools();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "What's the weather in Paris?".into(),
            ..Default::default()
        }];
        let out = render_chat_template("qwen3", Some(tmpl), &msgs, false, &tools).unwrap();
        assert!(out.starts_with("<|im_start|>system\n# Tools\n\n"), "{out}");
        assert!(out.contains("<tools>"), "{out}");
        assert!(out.contains("\"name\":\"get_weather\""), "{out}");
        assert!(out.contains("\"parameters\":{"), "{out}");
        assert!(out.contains("</tools>"), "{out}");
        assert!(
            out.contains(
                "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
            ),
            "{out}"
        );
        assert!(
            out.contains("<|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n"),
            "{out}"
        );
        assert!(
            out.trim_end()
                .ends_with("<|im_start|>assistant\n\u{3c}think\u{3e}\n\n\u{3c}/think\u{3e}"),
            "{out}"
        );

        // Follow-up: replay the assistant tool call + tool result, ask for the
        // final answer (exercises `.strip()` and `tojson` in the template).
        let tool_call = ToolCall {
            id: "call_abc".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
            },
        };
        let follow = vec![
            msgs[0].clone(),
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tool_call],
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: "{\"temperature\": 15, \"condition\": \"cloudy\"}".into(),
                tool_call_id: Some("call_abc".into()),
                name: Some("get_weather".into()),
                ..Default::default()
            },
        ];
        let out = render_chat_template("qwen3", Some(tmpl), &follow, false, &tools).unwrap();
        assert!(
            out.contains(
                "<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}\n</tool_call><|im_end|>\n"
            ),
            "{out}"
        );
        assert!(
            out.contains(
                "<|im_start|>user\n<tool_response>\n{\"temperature\": 15, \"condition\": \"cloudy\"}\n</tool_response><|im_end|>\n"
            ),
            "{out}"
        );
        assert!(
            out.trim_end()
                .ends_with("<|im_start|>assistant\n\u{3c}think\u{3e}\n\n\u{3c}/think\u{3e}"),
            "{out}"
        );

        // No tools: no tools block, text prompt unchanged.
        let plain = render_chat_template("qwen3", Some(tmpl), &msgs, false, &[]).unwrap();
        assert!(!plain.contains("# Tools"), "{plain}");
        assert!(
            plain.contains("<|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n"),
            "{plain}"
        );
    }

    #[test]
    fn qwen4_template_renders_tools_and_tool_roundtrip() {
        let tmpl = include_str!("../../../tools/ref/qwen4_chat_template.txt");
        let tools = weather_tools();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "What's the weather in Paris?".into(),
            ..Default::default()
        }];
        let out = render_chat_template("qwen4", Some(tmpl), &msgs, false, &tools).unwrap();
        // Real Qwen4 template (not the ChatML fallback): system header with
        // routing effort + tools block.
        assert!(
            out.starts_with("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n"),
            "{out}"
        );
        assert!(out.contains("<tools>\n"), "{out}");
        assert!(out.contains("\"name\":\"get_weather\""), "{out}");
        assert!(out.contains("<function={function-name}>"), "{out}");
        assert!(
            out.contains("<|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n"),
            "{out}"
        );
        assert!(
            out.trim_end()
                .ends_with("<|im_start|>assistant\n\u{3c}think\u{3e}\u{3c}/think\u{3e}"),
            "{out}"
        );

        let tool_call = ToolCall {
            id: "call_abc".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
            },
        };
        let follow = vec![
            msgs[0].clone(),
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![tool_call],
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: "{\"temperature\": 15, \"condition\": \"cloudy\"}".into(),
                tool_call_id: Some("call_abc".into()),
                name: Some("get_weather".into()),
                ..Default::default()
            },
        ];
        let out = render_chat_template("qwen4", Some(tmpl), &follow, false, &tools).unwrap();
        assert!(
            out.contains(
                "<|im_start|>assistant\n\u{3c}think\u{3e}\u{3c}/think\u{3e}<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            ),
            "{out}"
        );
        assert!(
            out.contains(
                "<|im_start|>tool\n{\"temperature\": 15, \"condition\": \"cloudy\"}\n<|im_end|>\n"
            ),
            "{out}"
        );
        assert!(
            out.trim_end()
                .ends_with("<|im_start|>assistant\n\u{3c}think\u{3e}\u{3c}/think\u{3e}"),
            "{out}"
        );

        // No tools: template still renders, without a tools block.
        let plain = render_chat_template("qwen4", Some(tmpl), &msgs, false, &[]).unwrap();
        assert!(plain.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"), "{plain}");
        assert!(!plain.contains("# Tools"), "{plain}");
    }

    // ------------------------------------------------------------------
    // Pixtral / Tekken pre-tokenizer (Dory 2.0)
    // ------------------------------------------------------------------

    fn regex_pieces_re(re: &Regex, text: &str) -> Vec<String> {
        re.find_iter(text)
            .map(|m| m.unwrap().as_str().to_string())
            .collect()
    }

    fn regex_pieces(pattern: &str, text: &str) -> Vec<String> {
        regex_pieces_re(&Regex::new(pattern).unwrap(), text)
    }

    fn pixtral_pieces(text: &str) -> Vec<String> {
        regex_pieces(PIXTRAL_PRETOKENIZER, text)
    }

    /// Minimal byte-level BPE tokenizer using the pixtral pre-tokenizer and
    /// `ignore_merges`: control `<s>` (0), `</s>` (1), the user-defined
    /// think-open token (2), control `[INST]` (3); one normal token per
    /// byte-encoder char; then `extra_words` (normal). `merges` are
    /// `(left, right)` in rank order.
    fn pixtral_test_tokenizer(
        extra_words: &[&str],
        merges: &[(&str, &str)],
        add_bos: bool,
    ) -> Tokenizer {
        let byte_encoder = build_byte_encoder();
        let mut byte_decoder = HashMap::new();
        let mut tokens: Vec<String> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut tok_to_id: HashMap<String, u32> = HashMap::new();
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (s, ty) in [
            ("<s>", TOKEN_TYPE_CONTROL),
            ("</s>", TOKEN_TYPE_CONTROL),
            ("\u{3c}think\u{3e}", TOKEN_TYPE_USER_DEFINED),
            ("[INST]", TOKEN_TYPE_CONTROL),
        ] {
            let id = tokens.len() as u32;
            tokens.push(s.to_string());
            token_types.push(ty);
            specials.push((s.to_string(), id));
        }
        for (b, &c) in byte_encoder.iter().enumerate() {
            let s = c.to_string();
            let id = tokens.len() as u32;
            tok_to_id.insert(s.clone(), id);
            tokens.push(s);
            token_types.push(TOKEN_TYPE_NORMAL);
            byte_decoder.insert(c, b as u8);
        }
        for w in extra_words {
            let id = tokens.len() as u32;
            tok_to_id.insert(w.to_string(), id);
            tokens.push(w.to_string());
            token_types.push(TOKEN_TYPE_NORMAL);
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let merges: HashMap<String, u32> = merges
            .iter()
            .enumerate()
            .map(|(rank, (a, b))| (format!("{a} {b}"), rank as u32))
            .collect();
        let n_vocab = tokens.len();
        Tokenizer {
            tokens,
            token_types,
            n_vocab,
            tok_to_id,
            merges,
            specials,
            eos_id: 1,
            eot_id: 1,
            bos_id: Some(0),
            add_bos,
            pad_id: None,
            pre: "pixtral".to_string(),
            chat_template: None,
            byte_encoder,
            byte_decoder,
            re: Regex::new(PIXTRAL_PRETOKENIZER).unwrap(),
            spm: false,
            ignore_merges: true,
            spm_scores: Vec::new(),
            byte_tokens: [0; 256],
            spm_add_bos: false,
            spm_add_space_prefix: false,
        }
    }

    fn byte_id(t: &Tokenizer, b: u8) -> u32 {
        t.token_to_id(&t.byte_encoder[b as usize].to_string()).unwrap()
    }

    #[test]
    fn pixtral_pretokenizer_splits_like_reference() {
        // Expected pieces were checked against llama.cpp @ c7a200958
        // (`llama-tokenize --ids`) for Dory 2.0; see
        // tools/ref/scan_work/dory_tok/dory_tok_report.md.
        let cases: &[(&str, &[&str])] = &[
            ("Hello", &["Hello"]),
            (
                "The capital of France is",
                &["The", " capital", " of", " France", " is"],
            ),
            (
                "Once upon a time, in a small village by the sea,",
                &[
                    "Once", " upon", " a", " time", ",", " in", " a", " small", " village", " by",
                    " the", " sea", ",",
                ],
            ),
            // No contraction rules in pixtral: "'t" is an optional punctuation
            // prefix + a lowercase letter run.
            ("don't", &["don", "'t"]),
            (
                "I'm we'll they've you'd I'll",
                &[
                    "I", "'m", " we", "'ll", " they", "'ve", " you", "'d", " I", "'ll",
                ],
            ),
            // Digits are split one at a time.
            ("1234567890", &["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]),
            ("A1B2c3", &["A", "1", "B", "2", "c", "3"]),
            // Case-run splitting: uppercase run + lowercase run stays one word,
            // lowercase -> uppercase starts a new piece.
            (
                "ABC def GHI jkl ABCdef abcDEF",
                &["ABC", " def", " GHI", " jkl", " ABCdef", " abc", "DEF"],
            ),
            ("ALLCAPS", &["ALLCAPS"]),
            ("x²+y³=z", &["x", "²", "+y", "³", "=z"]),
            (
                "http://example.com/a/b?q=1",
                &[
                    "http", "://", "example", ".com", "/a", "/b", "?q", "=", "1",
                ],
            ),
            ("foo\r\nbar", &["foo", "\r\n", "bar"]),
            (
                "  leading and trailing  ",
                &[" ", " leading", " and", " trailing", "  "],
            ),
            ("Hello\n\nWorld\r\n!", &["Hello", "\n\n", "World", "\r\n", "!"]),
            ("   \t\n  ", &["   \t\n", "  "]),
            ("a<b c>d e&f", &["a", "<b", " c", ">d", " e", "&f"]),
            ("日本語テスト 한국어 Привет", &["日本語テスト", " 한국어", " Привет"]),
            ("Café naïve résumé — 東京 😀", &["Café", " naïve", " résumé", " —", " 東京", " 😀"]),
            ("", &[]),
        ];
        for (text, expected) in cases {
            let got = pixtral_pieces(text);
            let exp: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
            assert_eq!(got, exp, "text={text:?}");
        }
    }

    #[test]
    fn pixtral_ignore_merges_and_bpe_terms() {
        let t = pixtral_test_tokenizer(
            &["Hello", "Ġhello", "don", "'t", "he", "12"],
            &[("h", "e"), ("1", "2")],
            false,
        );
        // Whole pre-token present in vocab -> emitted directly (ignore_merges).
        assert_eq!(t.encode("Hello"), vec![t.token_to_id("Hello").unwrap()]);
        assert_eq!(t.encode(" hello"), vec![t.token_to_id("Ġhello").unwrap()]);
        // Vocab lookup is case-sensitive after byte mapping: " Hello" -> "ĠHello".
        assert_eq!(
            t.encode(" Hello"),
            vec![
                byte_id(&t, b' '),
                byte_id(&t, b'H'),
                byte_id(&t, b'e'),
                byte_id(&t, b'l'),
                byte_id(&t, b'l'),
                byte_id(&t, b'o'),
            ]
        );
        // Each pre-token of "don't" is a whole vocab word.
        assert_eq!(
            t.encode("don't"),
            vec![t.token_to_id("don").unwrap(), t.token_to_id("'t").unwrap()]
        );
        // Not a vocab word -> BPE merges h+e into "he", then byte fallback.
        assert_eq!(
            t.encode("hello"),
            vec![
                t.token_to_id("he").unwrap(),
                byte_id(&t, b'l'),
                byte_id(&t, b'l'),
                byte_id(&t, b'o'),
            ]
        );
        // Digits are one pre-token each, so the "12" merge must never fire.
        assert_eq!(
            t.encode("12"),
            vec![byte_id(&t, b'1'), byte_id(&t, b'2')]
        );
        assert_eq!(
            t.encode(" 12"),
            vec![byte_id(&t, b' '), byte_id(&t, b'1'), byte_id(&t, b'2')]
        );
        // Case boundaries split into separate pre-tokens.
        assert_eq!(
            t.encode("A1B2c3"),
            vec![
                byte_id(&t, b'A'),
                byte_id(&t, b'1'),
                byte_id(&t, b'B'),
                byte_id(&t, b'2'),
                byte_id(&t, b'c'),
                byte_id(&t, b'3'),
            ]
        );
    }

    #[test]
    fn pixtral_specials_are_parsed_and_decode_roundtrips() {
        let t = pixtral_test_tokenizer(&[], &[], false);
        // Control (`<s>`, `[INST]`) and user-defined (think-open) tokens in text
        // are emitted as their ids (llama.cpp `parse_special=true`, the default
        // of `llama-tokenize`, and what `inferdna2 tok` does).
        let text = "ab<s>cd[INST]efg";
        let ids = t.encode(text);
        assert_eq!(
            ids,
            vec![
                byte_id(&t, b'a'),
                byte_id(&t, b'b'),
                0,
                byte_id(&t, b'c'),
                byte_id(&t, b'd'),
                3,
                byte_id(&t, b'e'),
                byte_id(&t, b'f'),
                byte_id(&t, b'g'),
            ]
        );
        assert_eq!(t.decode(&ids), text);
        let open = "\u{3c}think\u{3e}";
        let text = format!("x{open}y{open}z");
        let ids = t.encode(&text);
        assert_eq!(
            ids,
            vec![
                byte_id(&t, b'x'),
                2,
                byte_id(&t, b'y'),
                2,
                byte_id(&t, b'z'),
            ]
        );
        assert_eq!(t.decode(&ids), text);
        // Byte-level Unicode round-trip: accents, CJK, emoji, combining mark.
        let uni = "Café 東京 😀 a\u{0301}b";
        let ids = t.encode(uni);
        assert_eq!(t.decode(&ids), uni);
        // No BOS unless add_bos (5 bytes for "Hello"); with add_bos, BOS (id 0)
        // is prepended once.
        let plain = t.encode("Hello");
        assert_eq!(plain.len(), 5);
        assert!(plain.iter().all(|&id| id != 0));
        let b = pixtral_test_tokenizer(&[], &[], true);
        let with_bos = b.encode("Hello");
        assert_eq!(with_bos.len(), 6);
        assert_eq!(with_bos[0], 0);
        assert_eq!(&with_bos[1..], &plain[..]);
    }

    /// llama.cpp collapses non-ASCII codepoints to one byte before running the
    /// pre-tokenizer regex (`unicode_regex_split`): letters -> 0xD2, numbers ->
    /// 0xD1, marks -> 0xD4, punctuation -> 0xD3, symbols -> 0xD5, whitespace ->
    /// 0x0B, other -> 0xD0; ASCII is kept. The fork's pixtral pattern is written
    /// against that collapsed text (e.g. `[^a-z]` cannot tell non-ASCII
    /// lowercase from uppercase), so matching it on real Unicode must produce
    /// the same piece boundaries as matching the collapsed regex on collapsed
    /// text. Note this is intentionally *not* the same as tokenizer.json's
    /// `[\p{Lu}...]*[\p{Ll}...]+` for non-ASCII case transitions (e.g. " éÉ"):
    /// the llama.cpp fork (and Dory's GGUF tokenization) keeps " éÉ" together.
    #[test]
    fn pixtral_regex_matches_llama_cpp_collapsed_unicode_semantics() {
        fn collapse(c: char) -> char {
            if c.is_ascii() {
                return c;
            }
            match c {
                'é' | 'É' | 'ǅ' | 'ß' | '日' | '本' | '語' | 'テ' | 'ス' | 'ト' | '한' | '국'
                | '어' | 'П' | 'р' | 'и' | 'в' | 'е' | 'т' | 'ﬁ' | 'İ' | 'ï' | 'ç' | '東' | '京' => {
                    '\u{D2}'
                }
                '\u{0301}' | '\u{0307}' => '\u{D4}',
                '²' | '³' | '¹' | '١' => '\u{D1}',
                '—' => '\u{D3}',
                '😀' => '\u{D5}',
                '\u{00a0}' | '\u{2028}' => '\u{0b}',
                '\u{200c}' | '\u{200d}' => '\u{D0}',
                // Fail loudly if the fuzz alphabet or corpus grows a char whose
                // llama.cpp unicode category is not modelled above.
                other => panic!("collapse(): add {other:?} to the category table"),
            }
        }
        // `\p{L}` -> [<L>A-Za-z], `\p{M}` -> [<M>], `\p{N}` -> [<N>0-9]
        // (inside a class: just the collapsed byte followed by the ASCII map).
        let l = '\u{D2}';
        let m = '\u{D4}';
        let n = '\u{D1}';
        let collapsed_pattern = format!(
            "[^\\r\\n{l}A-Za-z{n}0-9]?((?=[{l}{m}A-Za-z])([^a-z]))*((?=[{l}{m}A-Za-z])([^A-Z]))+|[^\\r\\n{l}A-Za-z{n}0-9]?((?=[{l}{m}A-Za-z])([^a-z]))+((?=[{l}{m}A-Za-z])([^A-Z]))*|[{n}0-9]| ?[^\\s{l}A-Za-z{n}0-9]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        );
        let real_re = Regex::new(PIXTRAL_PRETOKENIZER).unwrap();
        let collapsed_re = Regex::new(&collapsed_pattern).unwrap();
        let check = |text: &str| {
            let real = regex_pieces_re(&real_re, text);
            let collapsed: String = text.chars().map(collapse).collect();
            let counts: Vec<usize> = collapsed_re
                .find_iter(&collapsed)
                .map(|p| p.unwrap().as_str().chars().count())
                .collect();
            let orig: Vec<char> = text.chars().collect();
            let mut idx = 0usize;
            let mapped: Vec<String> = counts
                .iter()
                .map(|&k| {
                    let piece: String = orig[idx..idx + k].iter().collect();
                    idx += k;
                    piece
                })
                .collect();
            assert_eq!(real, mapped, "text={text:?}");
            assert_eq!(real.concat(), text, "unmatched gap for {text:?}");
            assert_eq!(idx, orig.len());
        };
        let corpus = [
            "Hello", "The capital of France is", "don't", "I'm we'll", "1234567890",
            "A1B2c3", "ABCdef abcDEF", "ALLCAPS", "x²+y³=z", "http://example.com/a/b?q=1",
            "foo\r\nbar", "  leading and trailing  ", "   \t\n  ", "a<b c>d e&f",
            "日本語テスト 한국어 Привет", "Café naïve résumé — 東京 😀", "İstanbul i̇stanbul",
            "ǅungla Éé éÉ", "a\u{0301}b", "ﬁle ß", "e\u{00a0}f", "g\u{2028}h",
            "a\u{200d}b", "x\u{200c}y", "A\u{0301}B", "1\u{0301}2",
        ];
        for text in corpus {
            check(text);
        }
        // Deterministic fuzz over every category that matters to the pattern.
        let alphabet: Vec<char> = "abcXYZ  \t\n\r'.,!?/-_0123456789()[]<>&%"
            .chars()
            .chain("éÉǅß日한😀²١—ﬁİ\u{0301}\u{00a0}\u{2028}\u{200d}".chars())
            .collect();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let len = (next() % 28) as usize;
            let s: String = (0..len)
                .map(|_| alphabet[(next() as usize) % alphabet.len()])
                .collect();
            check(&s);
        }
    }

    /// Real-GGUF check against llama.cpp `llama-tokenize --ids --no-escape` on
    /// the Dory 2.0 GGUFs (maternion `dory_scout` + niruai `dory_oracle`).
    /// Skips silently when the scratch oracle artifacts/model are absent.
    #[test]
    fn dory_pixtral_matches_llama_cpp_oracle() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let base = root.join("tools/ref/scan_work/dory_tok");
        let prompts_path = base.join("prompts/prompts.json");
        let oracle_path = base.join("oracle_ids.json");
        let models = [
            (
                "maternion",
                root.join("tools/ref/scan_work/dory_scout/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"),
            ),
            (
                "niruai",
                root.join("tools/ref/scan_work/dory_oracle/Dory2.0-4B-Q4_K_M.niruai.gguf"),
            ),
        ];
        if !prompts_path.exists() || !oracle_path.exists() {
            eprintln!("skipping: Dory oracle prompt/id files absent ({})", base.display());
            return;
        }
        let prompts: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(&prompts_path).unwrap()).unwrap();
        let oracle: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&oracle_path).unwrap()).unwrap();
        let mut checked = 0usize;
        for (model_key, model_path) in &models {
            if !model_path.exists() {
                eprintln!("skipping model {model_key}: {}", model_path.display());
                continue;
            }
            let g = inferdna2_gguf::Gguf::open(model_path).expect("open Dory GGUF");
            let tok = Tokenizer::from_gguf(&g).expect("pixtral tokenizer");
            assert_eq!(tok.pre, "pixtral");
            assert!(tok.ignore_merges);
            assert!(!tok.add_bos, "Dory GGUF writes add_bos_token=false");
            assert_eq!(tok.specials().len(), 1000);
            assert_eq!(tok.n_vocab, 131072);
            assert_eq!(tok.bos_id, Some(1));
            assert_eq!(tok.eos_id, 11);
            for (k, v) in &prompts {
                let text = v.as_str().unwrap();
                let expected: Vec<u32> = oracle[k][model_key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                let got = tok.encode(text);
                assert_eq!(got, expected, "model={model_key} prompt={k} text={text:?}");
                assert_eq!(tok.decode(&got), text, "decode roundtrip {model_key}/{k}");
                checked += 1;
            }
        }
        if checked == 0 {
            eprintln!("skipping: no Dory GGUF model available");
            return;
        }
        // Chat-template rendered prompts: the oracle rendered them with the
        // fork's own Jinja engine (`common_chat_templates_apply`); inf's
        // `render_chat` must produce the same bytes and encode to the same ids.
        let chat_ids_path = base.join("oracle_chat_ids.json");
        if chat_ids_path.exists() {
            if let Some((model_key, model_path)) = models.iter().find(|(_, p)| p.exists()) {
                let g = inferdna2_gguf::Gguf::open(model_path).unwrap();
                let tok = Tokenizer::from_gguf(&g).unwrap();
                let oracle_chat: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&chat_ids_path).unwrap()).unwrap();
                for (name, entry) in oracle_chat.as_object().unwrap() {
                    let think = entry["enable_thinking"].as_bool().unwrap();
                    let user = entry["user"].as_str().unwrap();
                    let mut msgs = Vec::new();
                    if let Some(sys) = entry["system"].as_str() {
                        msgs.push(ChatMessage {
                            role: "system".into(),
                            content: sys.into(),
                            ..Default::default()
                        });
                    }
                    msgs.push(ChatMessage {
                        role: "user".into(),
                        content: user.into(),
                        ..Default::default()
                    });
                    let rendered = tok.render_chat(&msgs, think).unwrap();
                    let saved = std::fs::read_to_string(
                        base.join("prompts").join(format!("{name}.txt")),
                    )
                    .unwrap();
                    assert_eq!(rendered, saved, "render_chat bytes != oracle prompt ({name})");
                    let expected: Vec<u32> = entry["oracle"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() as u32)
                        .collect();
                    let got = tok.encode(&rendered);
                    assert_eq!(got, expected, "chat prompt ids ({name}, {model_key})");
                    assert_eq!(tok.decode(&got), rendered, "chat decode roundtrip ({name})");
                    checked += 1;
                }
            }
        }
        // Extended Unicode / whitespace / special-token edge cases (niruai
        // oracle; see tools/ref/scan_work/dory_tok/edge_compare.py).
        let edge_prompts_path = base.join("edge_prompts/edge_prompts.json");
        let edge_ids_path = base.join("edge_oracle_ids.json");
        if edge_prompts_path.exists() && edge_ids_path.exists() {
            if let Some((_model_key, model_path)) =
                models.iter().find(|(k, p)| *k == "niruai" && p.exists())
            {
                let g = inferdna2_gguf::Gguf::open(model_path).unwrap();
                let tok = Tokenizer::from_gguf(&g).unwrap();
                let edge_prompts: serde_json::Map<String, serde_json::Value> =
                    serde_json::from_str(&std::fs::read_to_string(&edge_prompts_path).unwrap())
                        .unwrap();
                let edge: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&edge_ids_path).unwrap()).unwrap();
                for (k, v) in &edge_prompts {
                    let text = v.as_str().unwrap();
                    let expected: Vec<u32> = edge[k]["oracle"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() as u32)
                        .collect();
                    let got = tok.encode(text);
                    assert_eq!(got, expected, "edge prompt {k} text={text:?}");
                    assert_eq!(tok.decode(&got), text, "edge decode roundtrip {k}");
                    checked += 1;
                }
            }
        }
        eprintln!("checked {checked} Dory prompt/model pairs against llama.cpp oracle");
    }

    /// Dory 2.0's pixtral chat template calls `content.split(' response')[-1]`
    /// on plain multi-turn assistant history (it wraps old assistant turns in
    /// think tags); the Python string-method shim must be installed for
    /// `pre == "pixtral"` even without tools.
    #[test]
    fn pixtral_chat_template_splits_history_without_tools() {
        let tmpl = "{% for m in messages %}[{{ m.content.split('</think>')[-1] }}]{{ (m.content.split('</think>'))[-1] }}|{% endfor %}";
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Hello".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".into(),
                content: "<think>secret</think>Hello! How can I help you today".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: "What is 2+2?".into(),
                ..Default::default()
            },
        ];
        let out = render_chat_template("pixtral", Some(tmpl), &msgs, true, &[]).unwrap();
        eprintln!("pixtral split out: {out:?}");
        assert_eq!(
            out,
            "[Hello]Hello|[Hello! How can I help you today]Hello! How can I help you today|[What is 2+2?]What is 2+2?|"
        );
    }
}
