//! Byte-level JSON-object grammar for constrained decoding
//! (`response_format: {"type":"json_object"}`; round 123).
//!
//! Decoding is token-by-token: `JsonConstraint` keeps the parser state after
//! the emitted bytes, caches the set of vocabulary token ids whose raw bytes
//! keep the text a valid prefix of some JSON **object**, and the baseline loop
//! masks all other logits to `-inf` before sampling. EOS/EOT are allowed only
//! once the root object is closed (trailing whitespace is fine). The grammar
//! accepts only JSON syntax; it does not validate schema/keys/values.

use std::collections::HashMap;
use std::sync::Arc;

use inferdna2_tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NumState {
    /// after `-`
    Minus,
    /// after leading `0` (no more integer digits allowed)
    IntZero,
    /// after `1-9` and any following integer digits
    Int,
    /// after `.`
    Dot,
    /// after one or more fractional digits
    Frac,
    /// after `e`/`E`
    Exp,
    /// after `e+`/`e-`
    ExpSign,
    /// after one or more exponent digits
    ExpDigits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LitTarget {
    True,
    False,
    Null,
}

impl LitTarget {
    fn bytes(self) -> &'static [u8] {
        match self {
            LitTarget::True => b"true",
            LitTarget::False => b"false",
            LitTarget::Null => b"null",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Mode {
    /// before the root value: whitespace, then `{` only.
    Start,
    /// after `{`: whitespace, then `"` (key) or `}`.
    KeyOrEnd,
    /// after `,` in an object: whitespace, then `"` only.
    KeyOnly,
    /// inside an object key string.
    InKey,
    /// inside a value string.
    InString,
    /// after a key string closed: whitespace, then `:`.
    Colon,
    /// expecting a value (object/array value, array element or after comma).
    Value,
    /// after `[`: whitespace, then value or `]`.
    ArrFirst,
    /// after a value in an object: whitespace, then `,` or `}`.
    ObjAfter,
    /// after a value in an array: whitespace, then `,` or `]`.
    ArrAfter,
    Number(NumState),
    Literal { target: LitTarget, idx: u8 },
    /// root object closed: only whitespace (and EOS) remain.
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Esc {
    None,
    /// after `\`
    Backslash,
    /// inside `\uXXXX`: remaining hex digits (1..=4)
    Unicode(u8),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct JsonState {
    /// Open containers, bottom to top: `b'{'` or `b'['`.
    stack: Vec<u8>,
    mode: Mode,
    esc: Esc,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

fn is_hex(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

impl JsonState {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            mode: Mode::Start,
            esc: Esc::None,
        }
    }

    /// True once the root object is closed (trailing whitespace may follow).
    pub fn is_complete(&self) -> bool {
        self.mode == Mode::Done
    }

    fn after_value_mode(&self) -> Mode {
        match self.stack.last().copied() {
            None => Mode::Done,
            Some(b'{') => Mode::ObjAfter,
            Some(b'[') => Mode::ArrAfter,
            _ => Mode::Done,
        }
    }

    fn close(&mut self, close: u8) -> bool {
        let want = if close == b'}' { b'{' } else { b'[' };
        if self.stack.last().copied() != Some(want) {
            return false;
        }
        self.stack.pop();
        self.mode = self.after_value_mode();
        true
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'"' => {
                self.mode = Mode::InString;
                self.esc = Esc::None;
                true
            }
            b'{' => {
                self.stack.push(b'{');
                self.mode = Mode::KeyOrEnd;
                true
            }
            b'[' => {
                self.stack.push(b'[');
                self.mode = Mode::ArrFirst;
                true
            }
            b'-' => {
                self.mode = Mode::Number(NumState::Minus);
                true
            }
            b'0' => {
                self.mode = Mode::Number(NumState::IntZero);
                true
            }
            b'1'..=b'9' => {
                self.mode = Mode::Number(NumState::Int);
                true
            }
            b't' => {
                self.mode = Mode::Literal {
                    target: LitTarget::True,
                    idx: 1,
                };
                true
            }
            b'f' => {
                self.mode = Mode::Literal {
                    target: LitTarget::False,
                    idx: 1,
                };
                true
            }
            b'n' => {
                self.mode = Mode::Literal {
                    target: LitTarget::Null,
                    idx: 1,
                };
                true
            }
            _ => false,
        }
    }

    fn consume(&mut self, b: u8) -> bool {
        match &self.mode {
            Mode::Start => {
                if is_ws(b) {
                    true
                } else if b == b'{' {
                    self.stack.push(b'{');
                    self.mode = Mode::KeyOrEnd;
                    true
                } else {
                    false
                }
            }
            Mode::KeyOrEnd => {
                if is_ws(b) {
                    true
                } else if b == b'"' {
                    self.mode = Mode::InKey;
                    self.esc = Esc::None;
                    true
                } else if b == b'}' {
                    self.close(b'}')
                } else {
                    false
                }
            }
            Mode::KeyOnly => {
                if is_ws(b) {
                    true
                } else if b == b'"' {
                    self.mode = Mode::InKey;
                    self.esc = Esc::None;
                    true
                } else {
                    false
                }
            }
            Mode::Colon => {
                if is_ws(b) {
                    true
                } else if b == b':' {
                    self.mode = Mode::Value;
                    true
                } else {
                    false
                }
            }
            Mode::Value => {
                // Non-whitespace bytes are routed through `start_value` in
                // `advance`; only whitespace reaches here.
                is_ws(b)
            }
            Mode::ArrFirst => {
                if is_ws(b) {
                    true
                } else if b == b']' {
                    self.close(b']')
                } else {
                    false
                }
            }
            Mode::ObjAfter => {
                if is_ws(b) {
                    true
                } else if b == b',' {
                    self.mode = Mode::KeyOnly;
                    true
                } else if b == b'}' {
                    self.close(b'}')
                } else {
                    false
                }
            }
            Mode::ArrAfter => {
                if is_ws(b) {
                    true
                } else if b == b',' {
                    self.mode = Mode::Value;
                    true
                } else if b == b']' {
                    self.close(b']')
                } else {
                    false
                }
            }
            Mode::InKey => self.consume_string(b, true),
            Mode::InString => self.consume_string(b, false),
            Mode::Literal { .. } => false, // handled in advance
            Mode::Number(_) => false,       // handled in advance
            Mode::Done => is_ws(b),
        }
    }

    fn consume_string(&mut self, b: u8, key: bool) -> bool {
        match self.esc {
            Esc::Unicode(n) => {
                if is_hex(b) {
                    self.esc = if n <= 1 { Esc::None } else { Esc::Unicode(n - 1) };
                    true
                } else {
                    false
                }
            }
            Esc::Backslash => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.esc = Esc::None;
                    true
                }
                b'u' => {
                    self.esc = Esc::Unicode(4);
                    true
                }
                _ => false,
            },
            Esc::None => {
                if b == b'"' {
                    self.mode = if key { Mode::Colon } else { self.after_value_mode() };
                    self.esc = Esc::None;
                    true
                } else if b == b'\\' {
                    self.esc = Esc::Backslash;
                    true
                } else {
                    b >= 0x20
                }
            }
        }
    }

    /// Feed raw bytes; `false` means the text is not a valid prefix of any
    /// JSON object (state may be partially mutated on failure and must be
    /// discarded).
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if let Mode::Number(num) = self.mode {
                match num_step(num, b) {
                    NumStep::Continue(n) => {
                        self.mode = Mode::Number(n);
                        i += 1;
                        continue;
                    }
                    NumStep::End => {
                        self.mode = self.after_value_mode();
                        continue; // reprocess delimiter in the new mode
                    }
                    NumStep::Invalid => return false,
                }
            }
            if let Mode::Literal { target, idx } = self.mode {
                let lit = target.bytes();
                if idx as usize >= lit.len() || b != lit[idx as usize] {
                    return false;
                }
                let next = idx + 1;
                if next as usize >= lit.len() {
                    self.mode = self.after_value_mode();
                } else {
                    self.mode = Mode::Literal { target, idx: next };
                }
                i += 1;
                continue;
            }
            // Value/ArrFirst may start a value; route the first byte through
            // start_value so strings there are value strings.
            if let Mode::Value = self.mode {
                if !is_ws(b) {
                    if !self.start_value(b) {
                        return false;
                    }
                    i += 1;
                    continue;
                }
            } else if let Mode::ArrFirst = self.mode {
                if !is_ws(b) && b != b']' {
                    if !self.start_value(b) {
                        return false;
                    }
                    i += 1;
                    continue;
                }
            }
            if !self.consume(b) {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Default for JsonState {
    fn default() -> Self {
        Self::new()
    }
}

enum NumStep {
    Continue(NumState),
    End,
    Invalid,
}

fn num_step(num: NumState, b: u8) -> NumStep {
    let digit = b.is_ascii_digit();
    match num {
        NumState::Minus => match b {
            b'0' => NumStep::Continue(NumState::IntZero),
            b'1'..=b'9' => NumStep::Continue(NumState::Int),
            _ => NumStep::Invalid,
        },
        NumState::IntZero => match b {
            b'.' => NumStep::Continue(NumState::Dot),
            b'e' | b'E' => NumStep::Continue(NumState::Exp),
            _ if is_num_delim(b) => NumStep::End,
            _ => NumStep::Invalid,
        },
        NumState::Int => match b {
            b'0'..=b'9' => NumStep::Continue(NumState::Int),
            b'.' => NumStep::Continue(NumState::Dot),
            b'e' | b'E' => NumStep::Continue(NumState::Exp),
            _ if is_num_delim(b) => NumStep::End,
            _ => NumStep::Invalid,
        },
        NumState::Dot => {
            if digit {
                NumStep::Continue(NumState::Frac)
            } else {
                NumStep::Invalid
            }
        }
        NumState::Frac => match b {
            b'0'..=b'9' => NumStep::Continue(NumState::Frac),
            b'e' | b'E' => NumStep::Continue(NumState::Exp),
            _ if is_num_delim(b) => NumStep::End,
            _ => NumStep::Invalid,
        },
        NumState::Exp => match b {
            b'0'..=b'9' => NumStep::Continue(NumState::ExpDigits),
            b'+' | b'-' => NumStep::Continue(NumState::ExpSign),
            _ => NumStep::Invalid,
        },
        NumState::ExpSign => {
            if digit {
                NumStep::Continue(NumState::ExpDigits)
            } else {
                NumStep::Invalid
            }
        }
        NumState::ExpDigits => match b {
            b'0'..=b'9' => NumStep::Continue(NumState::ExpDigits),
            _ if is_num_delim(b) => NumStep::End,
            _ => NumStep::Invalid,
        },
    }
}

fn is_num_delim(b: u8) -> bool {
    is_ws(b) || matches!(b, b',' | b']' | b'}')
}

/// Per-request JSON-object constraint: parser state, cached allowed-token sets
/// for visited states, and the tokenizer's raw token bytes.
pub struct JsonConstraint {
    tok: Arc<Tokenizer>,
    bytes: Arc<Vec<Vec<u8>>>,
    state: JsonState,
    cache: HashMap<JsonState, Vec<u32>>,
}

impl JsonConstraint {
    pub fn new(tok: Arc<Tokenizer>, bytes: Arc<Vec<Vec<u8>>>) -> Result<Self, String> {
        if tok.is_spm() {
            return Err(
                "response_format json_object is not supported for SPM tokenizers (BPE only)"
                    .into(),
            );
        }
        Ok(Self {
            tok,
            bytes,
            state: JsonState::new(),
            cache: HashMap::new(),
        })
    }

    /// Build raw token bytes for all token ids (cached per Session).
    pub fn build_token_bytes(tok: &Tokenizer) -> Vec<Vec<u8>> {
        (0..tok.tokens.len() as u32)
            .map(|id| tok.token_bytes(id))
            .collect()
    }

    fn compute_allowed(&self, state: &JsonState) -> Vec<u32> {
        let mut ids = Vec::new();
        for id in 0..self.bytes.len() as u32 {
            if self.tok.is_special(id) {
                continue;
            }
            let b = &self.bytes[id as usize];
            if b.is_empty() {
                continue;
            }
            let mut st = state.clone();
            if st.advance(b) {
                ids.push(id);
            }
        }
        if state.is_complete() {
            for e in [self.tok.eos_id, self.tok.eot_id] {
                if !ids.contains(&e) {
                    ids.push(e);
                }
            }
        }
        ids
    }

    /// Token ids allowed at the current state (cached per distinct state).
    pub fn current_allowed(&mut self) -> &[u32] {
        let st = self.state.clone();
        if !self.cache.contains_key(&st) {
            let v = self.compute_allowed(&st);
            self.cache.insert(st.clone(), v);
        }
        self.cache.get(&st).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Advance the parser with an emitted token id.
    pub fn push_token(&mut self, id: u32) -> Result<(), String> {
        let b = self
            .bytes
            .get(id as usize)
            .ok_or_else(|| format!("json constraint: token id {id} out of range"))?;
        if !self.state.advance(b) {
            return Err(format!(
                "json constraint: token {id} violates the JSON object grammar"
            ));
        }
        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full(s: &str) -> bool {
        let mut st = JsonState::new();
        st.advance(s.as_bytes()) && st.is_complete()
    }

    #[test]
    fn accepts_valid_json_objects() {
        for s in [
            "{}",
            " { } ",
            "{\"a\":1}",
            "{\"name\": \"Ada\", \"age\": 36, \"ok\": true, \"x\": null}",
            "{\"a\":[1,2,-3.5e+10,0,-0.0,1E2],\"b\":{\"c\":{}}}",
            "{\"s\":\"esc \\\" \\\\ \\/ \\b \\f \\n \\r \\t \\u00e9 \\uD83D\\uDE00\"}",
            "{\"nested\":[[],{},[1,[2,{\"k\":\"v\"}]]]}",
            "{\"a\": 1e-3}",
            "{\"a\": 0}",
            "{\"a\": -0}",
            "{\"a\": 10.25}",
            "\n\t{\"a\":\"é😀\"}  \r\n",
        ] {
            assert!(full(s), "should accept {s:?}");
        }
    }

    #[test]
    fn rejects_invalid_and_incomplete() {
        for s in [
            "[]",
            "[1]",
            "1",
            "\"x\"",
            "{\"a\":}",
            "{\"a\":1,}",
            "{\"a\" 1}",
            "{\"a\":1 \"b\":2}",
            "{\"a\":01}",
            "{\"a\":-}",
            "{\"a\":1.}",
            "{\"a\":1e}",
            "{\"a\":1e+}",
            "{\"a\":truex}",
            "{\"a\":tru}",
            "{\"a\":\"\\q\"}",
            "{\"a\":\"\\u12\"}",
            "{\"a\":\"\\u12G4\"}",
            "{\"a\":\"x\ny\"}",
            "{\"a\":1}x",
            "{\"a\":1}{",
            "{,}",
            "{\"a\":1,\"b\":}",
            "",
        ] {
            assert!(!full(s), "should reject/incomplete {s:?}");
        }
    }

    #[test]
    fn prefixes_are_extendable() {
        for s in [
            "",
            " ",
            "{",
            "{\"",
            "{\"a",
            "{\"a\"",
            "{\"a\":",
            "{\"a\":1",
            "{\"a\":1.",
            "{\"a\":1e",
            "{\"a\":1e-",
            "{\"a\":\"x",
            "{\"a\":\"x\\",
            "{\"a\":\"x\\u12",
            "{\"a\":[1,",
            "{\"a\":{",
            "{\"a\":true",
            "{\"a\":true}",
            "{\"a\":true} ",
        ] {
            let mut st = JsonState::new();
            assert!(st.advance(s.as_bytes()), "prefix should be accepted {s:?}");
        }
        let mut st = JsonState::new();
        assert!(st.advance(b"{\"a\":1"));
        assert!(!st.is_complete());
        assert!(st.advance(b"}"));
        assert!(st.is_complete());
        // trailing non-whitespace rejected after completion
        assert!(!st.advance(b"x"));
        let mut st2 = JsonState::new();
        st2.advance(b"{\"a\":1}");
        assert!(st2.advance(b"  \n"));
        assert!(!st2.advance(b"2"));
    }

    #[test]
    fn string_escape_state_machine() {
        let mut st = JsonState::new();
        assert!(st.advance(b"{\"k\":\"\\u0"));
        assert!(st.advance(b"0e9\"}"));
        assert!(st.is_complete());
        // closing quote while a unicode escape is pending is invalid
        let mut st = JsonState::new();
        assert!(!st.advance(b"{\"k\":\"\\u12\"}"));
    }
}
