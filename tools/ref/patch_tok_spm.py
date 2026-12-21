p=r'crates\inf-tokenizer\src\lib.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('''use fancy_regex::Regex;
use inf_gguf::Gguf;
use std::collections::HashMap;
''','''use fancy_regex::Regex;
use inf_gguf::Gguf;
use std::collections::HashMap;

mod spm;
''')
t=t.replace('''    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    re: Regex,
}''','''    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    re: Regex,
    /// SPM (`tokenizer.ggml.model = "llama"`, ERNIE-4.5) mode.
    spm: bool,
    spm_scores: Vec<f32>,
    byte_tokens: [u32; 256],
    spm_add_bos: bool,
    spm_add_space_prefix: bool,
}''')
start=t.index('    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {')
end=t.index('    pub fn specials(&self) -> &[(String, u32)] {')
new=r'''    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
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
        } else if pre != "qwen2" && pre != "qwen3" {
            return Err(format!(
                "unsupported tokenizer.ggml.pre '{pre}' (expected qwen2 or qwen3)"
            ));
        }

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
        let eot_id = tokens
            .iter()
            .position(|s| s == "<|im_end|>")
            .map(|i| i as u32)
            .unwrap_or(eos_id);
        let mut bos_id = g.get_u32("tokenizer.ggml.bos_token_id");
        if spm && bos_id.is_none() {
            bos_id = Some(tokens.iter().position(|s| s == "<s>").unwrap_or(1) as u32);
        }
        let pad_id = g.get_u32("tokenizer.ggml.padding_token_id");
        let re = Regex::new(QWEN2_PRETOKENIZER)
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
            pad_id,
            pre,
            chat_template,
            byte_encoder,
            byte_decoder,
            re,
            spm,
            spm_scores,
            byte_tokens,
            spm_add_bos,
            spm_add_space_prefix,
        })
    }

'''
t=t[:start]+new+t[end:]
# add SPM encode/decode helpers before docs '/// Encode text;'
anchor='    /// Encode text; special tokens embedded in `text` are emitted as their ids.\n    pub fn encode(&self, text: &str) -> Vec<u32> {'
assert anchor in t
helpers=r'''    fn encode_spm_plain(&self, raw: &str, prepend_space: bool, out: &mut Vec<u32>) {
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
        let mut pos = 0usize;
        let mut prepend_space = self.spm_add_space_prefix;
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
                    self.encode_spm_plain(&rest[..i], prepend_space, &mut out);
                }
                out.push(id);
                pos += i + slen;
                // llama.cpp: prepend_space = add_space_prefix && !prepend_first
                prepend_space = self.spm_add_space_prefix;
            } else {
                self.encode_spm_plain(rest, prepend_space, &mut out);
                break;
            }
        }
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

'''
t=t.replace(anchor, helpers+anchor,1)
t=t.replace('''    /// Encode text; special tokens embedded in `text` are emitted as their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();''','''    /// Encode text; special tokens embedded in `text` are emitted as their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.spm {
            return self.encode_spm(text);
        }
        let mut out = Vec::new();''',1)
t=t.replace('''    /// Decode token ids to text. Special tokens are emitted as their literal strings.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();''','''    /// Decode token ids to text. Special tokens are emitted as their literal strings.
    pub fn decode(&self, ids: &[u32]) -> String {
        if self.spm {
            return self.decode_spm(ids);
        }
        let mut bytes: Vec<u8> = Vec::new();''',1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('tokenizer spm patched')
