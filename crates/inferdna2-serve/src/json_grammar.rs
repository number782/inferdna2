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

    // ------------------------------------------------------------------
    // Deterministic property/fuzz tests (no new crates; seeded SplitMix64).
    //
    // The oracle is `serde_json::from_str::<serde_json::Value>` yielding a
    // JSON object. The byte FSM is a *syntax* grammar ('accepts only JSON
    // syntax; it does not validate schema/keys/values'), while serde_json
    // also validates values. Exactly three value-layer rejections are
    // documented gaps (see `is_value_layer_gap`); every other disagreement
    // between the FSM and serde_json fails these tests.
    // ------------------------------------------------------------------

    /// Deterministic SplitMix64 so every corpus is identical on every run.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform-ish value in `0..n` (`n > 0`).
        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }

        /// Uniform-ish byte over the full 0..=255 range.
        fn byte(&mut self) -> u8 {
            self.next_u64() as u8
        }

        fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
            xs[self.below(xs.len())]
        }
    }

    /// True iff the FSM accepts all bytes and the root object is closed.
    fn fsm_full(bytes: &[u8]) -> bool {
        let mut st = JsonState::new();
        st.advance(bytes) && st.is_complete()
    }

    /// serde_json's verdict: is `bytes` exactly one JSON *object*?
    /// Non-UTF-8 input can never be a `&str`, and `from_slice` rejects it too.
    fn serde_object(bytes: &[u8]) -> bool {
        std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .map(|v| v.is_object())
            .unwrap_or(false)
    }

    /// Classifies the three value-layer classes that `serde_json` rejects even
    /// though the byte FSM's *syntax* grammar accepts them. `assert_matches_serde`
    /// requires this to be true whenever the FSM accepted+completed bytes that
    /// serde_json did not parse as an object. (It returns `true` for any
    /// non-UTF-8 input, `false` for ordinary syntax errors and for objects that
    /// serde_json accepts.)
    ///
    /// 1. Raw non-UTF-8 bytes inside strings: the byte FSM accepts any byte
    ///    >= 0x20 (tokens may split a multi-byte UTF-8 sequence, so raw bytes
    ///    >= 0x80 must be allowed); `serde_json::from_str` requires UTF-8.
    /// 2. `\uXXXX` escapes that are not a valid UTF-16 surrogate pairing: the
    ///    documented grammar allows any four hex digits; serde_json rejects
    ///    lone leading/trailing surrogates and a high surrogate not followed
    ///    by `\u` + low surrogate. serde_json reports exactly these codes as
    ///    "lone leading surrogate in hex escape" or "unexpected end of hex
    ///    escape" (a lone trailing surrogate is reported as the former).
    /// 3. Numeric literals that overflow `f64`: the documented number grammar
    ///    has no magnitude bound; serde_json errors "number out of range".
    ///    Underflow (`1e-999`, `5e-324`) is accepted by serde_json and is
    ///    therefore *not* a gap.
    fn is_value_layer_gap(bytes: &[u8]) -> bool {
        let Ok(s) = std::str::from_utf8(bytes) else {
            return true; // class 1
        };
        match serde_json::from_str::<serde_json::Value>(s) {
            Ok(_) => false,
            Err(e) => {
                let msg = e.to_string();
                msg.contains("number out of range")
                    || msg.contains("lone leading surrogate")
                    || msg.contains("unexpected end of hex escape")
            }
        }
    }

    /// Compare the FSM's whole-string verdict with serde_json.
    ///
    /// * Every string serde_json parses as an object must be FSM
    ///   accepted+complete.
    /// * Every string the FSM accepts+complete must parse as an object, except
    ///   for the documented value-layer gaps in [`is_value_layer_gap`].
    ///
    /// Returns `true` when a documented gap was needed.
    fn assert_matches_serde(bytes: &[u8], context: &str) -> bool {
        let fsm = fsm_full(bytes);
        let serde = serde_object(bytes);
        if fsm == serde {
            return false;
        }
        let shown = String::from_utf8_lossy(bytes);
        if fsm {
            let err = std::str::from_utf8(bytes)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(s).err())
                .map(|e| e.to_string());
            assert!(
                is_value_layer_gap(bytes),
                "FSM accepted+complete but serde_json did not parse a JSON object \
                 ({context}): err={err:?} bytes={shown:?}"
            );
            true
        } else {
            panic!("FSM rejected a valid JSON object ({context}): bytes={shown:?}");
        }
    }

    fn record(bytes: &[u8], context: &str, cases: &mut usize, gaps: &mut usize) {
        *cases += 1;
        if assert_matches_serde(bytes, context) {
            *gaps += 1;
        }
    }

    /// Visit every byte string of length `0..=max_len` over `alpha` exactly
    /// once, in lexicographic order (depth-first).
    fn for_each_string(alpha: &[u8], max_len: usize, mut f: impl FnMut(&[u8])) {
        fn rec<F: FnMut(&[u8])>(
            alpha: &[u8],
            buf: &mut Vec<u8>,
            depth: usize,
            max_len: usize,
            f: &mut F,
        ) {
            f(buf);
            if depth == max_len {
                return;
            }
            for &b in alpha {
                buf.push(b);
                rec(alpha, buf, depth + 1, max_len, f);
                buf.pop();
            }
        }
        let mut buf = Vec::with_capacity(max_len);
        rec(alpha, &mut buf, 0, max_len, &mut f);
    }

    // ---- random valid-object generator ----

    /// Valid JSON whitespace (including the empty choice).
    fn gen_ws(rng: &mut Rng) -> &'static str {
        rng.pick(&["", "", "", " ", "\t", "\n", "\r\n", "  "])
    }

    /// Random valid string content for the general corpus: simple escapes,
    /// non-surrogate unicode escapes, valid surrogate pairs, raw multi-byte
    /// UTF-8 and raw printable ASCII (never a raw `"`, `\` or control byte).
    fn gen_string(rng: &mut Rng) -> String {
        let mut s = String::new();
        let n = rng.below(8);
        for _ in 0..n {
            match rng.below(10) {
                0 => s.push_str(rng.pick(&[
                    "\\\"", "\\\\", "\\/", "\\b", "\\f", "\\n", "\\r", "\\t",
                ])),
                1 => s.push_str(rng.pick(&[
                    "\\u0000",
                    "\\u001f",
                    "\\u0041",
                    "\\u00e9",
                    "\\u0123",
                    "\\u20ac",
                    "\\u30ab",
                    "\\uD7FF",
                    "\\uE000",
                    "\\uFFFF",
                    "\\uD83D\\uDE00",
                    "\\uD800\\uDC00",
                    "\\uDBFF\\uDFFF",
                ])),
                2 => s.push(rng.pick(&['é', '中', '😀', '€', 'ß'])),
                _ => s.push(rng.pick(&[
                    ' ', 'x', 'a', '0', '~', '/', ':', '6', '9', '!', '#',
                ])),
            }
        }
        s
    }

    /// Random valid string content for the mutation corpus. ASCII-only and
    /// chosen so a single random byte mutation cannot create invalid UTF-8 or
    /// an unpaired surrogate: raw text has no `D`/`d` (and no `e`/`E`), the
    /// unicode escapes start with hex digits 0..=3, so changing any one hex
    /// digit (even to `D`) still yields a non-surrogate code point.
    fn gen_string_ascii(rng: &mut Rng) -> String {
        let mut s = String::new();
        let n = rng.below(8);
        for _ in 0..n {
            match rng.below(10) {
                0 => s.push_str(rng.pick(&[
                    "\\\"", "\\\\", "\\/", "\\b", "\\f", "\\n", "\\r", "\\t",
                ])),
                1 => s.push_str(rng.pick(&[
                    "\\u0000", "\\u001f", "\\u0041", "\\u00e9", "\\u0123", "\\u20ac",
                    "\\u30ab",
                ])),
                _ => s.push(rng.pick(&[
                    'a', 'b', 'c', 'x', 'y', 'z', 'u', '0', '1', '2', '5', '8', '9', ' ',
                    '-', '_', '.', '/', ':', '~',
                ])),
            }
        }
        s
    }

    /// Random number exercising the whole grammar with a bounded magnitude so
    /// every single-byte mutation also stays finite (e.g. a 3-digit integer
    /// plus an inserted `e` can only become `9e99`-style, never `1e999`).
    fn gen_number(rng: &mut Rng) -> String {
        let mut s = String::new();
        if rng.below(2) == 0 {
            s.push('-');
        }
        match rng.below(3) {
            0 => s.push('0'),
            _ => {
                s.push(char::from(b'1' + rng.below(9) as u8));
                for _ in 0..rng.below(3) {
                    s.push(char::from(b'0' + rng.below(10) as u8));
                }
            }
        }
        if rng.below(2) == 0 {
            s.push('.');
            for _ in 0..1 + rng.below(4) {
                s.push(char::from(b'0' + rng.below(10) as u8));
            }
        }
        if rng.below(2) == 0 {
            s.push(if rng.below(2) == 0 { 'e' } else { 'E' });
            match rng.below(3) {
                0 => s.push('+'),
                1 => s.push('-'),
                _ => {}
            }
            s.push(char::from(b'0' + rng.below(10) as u8));
        }
        s
    }

    fn gen_value(rng: &mut Rng, depth: usize, ascii: bool) -> String {
        let string = |rng: &mut Rng| -> String {
            format!(
                "\"{}\"",
                if ascii {
                    gen_string_ascii(rng)
                } else {
                    gen_string(rng)
                }
            )
        };
        match rng.below(if depth == 0 { 4 } else { 7 }) {
            0 => string(rng),
            1 => gen_number(rng),
            2 => rng.pick(&["true", "false", "null"]).to_string(),
            3 => string(rng),
            4 => gen_object(rng, depth - 1, ascii),
            5 => gen_array(rng, depth - 1, ascii),
            _ => string(rng),
        }
    }

    fn gen_object(rng: &mut Rng, depth: usize, ascii: bool) -> String {
        let mut s = String::from("{");
        s.push_str(gen_ws(rng));
        let members = rng.below(4);
        for i in 0..members {
            if i > 0 {
                s.push(',');
                s.push_str(gen_ws(rng));
            }
            s.push('"');
            let key = if ascii {
                gen_string_ascii(rng)
            } else {
                gen_string(rng)
            };
            s.push_str(&key);
            s.push('"');
            s.push_str(gen_ws(rng));
            s.push(':');
            s.push_str(gen_ws(rng));
            s.push_str(&gen_value(rng, depth, ascii));
            s.push_str(gen_ws(rng));
        }
        s.push_str(gen_ws(rng));
        s.push('}');
        s
    }

    fn gen_array(rng: &mut Rng, depth: usize, ascii: bool) -> String {
        let mut s = String::from("[");
        s.push_str(gen_ws(rng));
        let len = rng.below(4);
        for i in 0..len {
            if i > 0 {
                s.push(',');
                s.push_str(gen_ws(rng));
            }
            s.push_str(&gen_value(rng, depth, ascii));
            s.push_str(gen_ws(rng));
        }
        s.push_str(gen_ws(rng));
        s.push(']');
        s
    }

    /// Random valid root object. Leading whitespace is allowed, but there is
    /// deliberately no trailing whitespace after the root `}`, so the full
    /// string is the only complete prefix.
    fn gen_object_root(rng: &mut Rng, ascii: bool) -> String {
        let mut s = String::new();
        s.push_str(gen_ws(rng));
        s.push_str(&gen_object(rng, 3, ascii));
        s
    }

    /// One random mutation of `src`: truncation, substitution, deletion,
    /// insertion, adjacent swap, duplicated byte or arbitrary printable byte.
    fn mutate(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
        const ALPHABET: &[u8] = b"{}[]\":,012589-+.eEtr ufalsn\\x\n\t\rDd";
        let mut out = src.to_vec();
        match rng.below(8) {
            0 if !out.is_empty() => {
                let k = rng.below(out.len());
                out.truncate(k);
            }
            1 if !out.is_empty() => {
                let i = rng.below(out.len());
                out[i] = rng.pick(ALPHABET);
            }
            2 if !out.is_empty() => {
                let i = rng.below(out.len());
                out.remove(i);
            }
            3 => {
                let i = rng.below(out.len() + 1);
                out.insert(i, rng.pick(ALPHABET));
            }
            4 if out.len() >= 2 => {
                let i = rng.below(out.len() - 1);
                out.swap(i, i + 1);
            }
            5 if !out.is_empty() => {
                let i = rng.below(out.len());
                out.insert(i, out[i]);
            }
            _ => {
                if !out.is_empty() {
                    let i = rng.below(out.len());
                    out[i] = 0x20 + rng.below(95) as u8;
                }
            }
        }
        out
    }

    /// JSON-ish token pieces (plus a few complete objects) used for random
    /// concatenation corpora. Includes valid objects, raw UTF-8, a raw invalid
    /// UTF-8 byte, lone-surrogate escapes and out-of-range numbers so the
    /// value-layer gaps are exercised as well.
    fn token_pieces() -> Vec<&'static [u8]> {
        let raw_utf8: &'static [u8] = "{\"é\":\"中\"}".as_bytes();
        vec![
            b"{".as_slice(),
            b"}".as_slice(),
            b"[".as_slice(),
            b"]".as_slice(),
            b"\"".as_slice(),
            b":".as_slice(),
            b",".as_slice(),
            b" ".as_slice(),
            b"\n".as_slice(),
            b"\t".as_slice(),
            b"0".as_slice(),
            b"1".as_slice(),
            b"9".as_slice(),
            b"-".as_slice(),
            b"+".as_slice(),
            b".".as_slice(),
            b"e".as_slice(),
            b"E".as_slice(),
            b"true".as_slice(),
            b"false".as_slice(),
            b"null".as_slice(),
            b"\"a\"".as_slice(),
            b"\"\"".as_slice(),
            b"\"k\":".as_slice(),
            b"{\"k\":".as_slice(),
            b"1e999".as_slice(),
            b"1e-999".as_slice(),
            b"1e308".as_slice(),
            b"1e309".as_slice(),
            b"\\u0041".as_slice(),
            b"\\uD800".as_slice(),
            b"\\uDC00".as_slice(),
            b"\\uD83D\\uDE00".as_slice(),
            b"\\n".as_slice(),
            b"\\\"".as_slice(),
            b"x".as_slice(),
            b"\xFF".as_slice(),
            b"\xC3".as_slice(),
            b"{}".as_slice(),
            b"{\"a\":1}".as_slice(),
            b"{\"a\":\"\\uD800\"}".as_slice(),
            b"{\"a\":1e999}".as_slice(),
            b"{\"a\":\"\xFF\"}".as_slice(),
            b"{\"a\":\"\xC3\"}".as_slice(),
            raw_utf8,
        ]
    }

    // ---- 1. complete-string equivalence with serde_json ----

    #[test]
    fn exhaustive_short_structural_strings_match_serde() {
        // Every string up to length 5 over the 19-byte structural alphabet:
        // 1 + 19 + 19^2 + ... + 19^5 = 2_613_660 complete-string verdicts.
        // No byte here can form an unpaired surrogate, invalid UTF-8 or an
        // f64-overflowing number, so this is exact equivalence (gaps == 0).
        const ALPHABET: &[u8] = b"{}[]\":,01-.etfnu\\ x";
        let mut cases = 0usize;
        let mut gaps = 0usize;
        for_each_string(ALPHABET, 5, |bytes| {
            record(bytes, "exhaustive structural string", &mut cases, &mut gaps);
        });
        assert_eq!(cases, 2_613_660);
        assert_eq!(gaps, 0);
    }

    #[test]
    fn exhaustive_value_fragments_match_serde() {
        // Every fragment up to length 4 over a 26-byte value alphabet (all
        // literals, number signs/exponents/fractions, escapes, strings,
        // nested containers, whitespace), wrapped in three object contexts.
        // Digits are 0/1/2 only and `D`/`8` are absent, so no fragment can
        // overflow f64 or form a surrogate at these lengths: gaps == 0.
        const ALPHABET: &[u8] = b"{}[]\":,01-.eEtf nru\\lsax+2";
        let mut cases = 0usize;
        let mut gaps = 0usize;
        for_each_string(ALPHABET, 4, |frag| {
            // object member value
            let mut v = b"{\"k\":".to_vec();
            v.extend_from_slice(frag);
            v.push(b'}');
            record(&v, "exhaustive value fragment", &mut cases, &mut gaps);

            // array element
            let mut a = b"{\"k\":[".to_vec();
            a.extend_from_slice(frag);
            a.extend_from_slice(b"]}");
            record(&a, "exhaustive array element fragment", &mut cases, &mut gaps);

            // object key
            let mut k = b"{\"".to_vec();
            k.extend_from_slice(frag);
            k.extend_from_slice(b"\":0}");
            record(&k, "exhaustive key fragment", &mut cases, &mut gaps);
        });
        assert_eq!(cases, 3 * 475_255);
        assert_eq!(gaps, 0);
    }

    #[test]
    fn exhaustive_unicode_escapes_and_string_contents_match_serde() {
        // Every 4-hex-digit `\uXXXX` in value and key position. The syntax
        // FSM accepts all 65536; serde_json rejects exactly the 2048 unpaired
        // UTF-16 surrogate code units 0xD800..=0xDFFF.
        let mut cases = 0usize;
        let mut gaps = 0usize;
        for code in 0u32..=0xFFFF {
            let esc = format!("\\u{code:04x}");
            record(
                format!("{{\"k\":\"{esc}\"}}").as_bytes(),
                "unicode escape in value",
                &mut cases,
                &mut gaps,
            );
            record(
                format!("{{\"{esc}\":0}}").as_bytes(),
                "unicode escape in key",
                &mut cases,
                &mut gaps,
            );
        }
        assert_eq!(cases, 2 * 65_536);
        assert_eq!(gaps, 2 * 2_048, "only lone surrogates are rejected by serde_json");

        // Valid surrogate pairs are accepted by both; a high surrogate
        // followed by anything but `\u`+low is rejected by serde_json.
        let mut pair_cases = 0usize;
        let mut pair_gaps = 0usize;
        for hi in 0xD800u32..=0xDBFF {
            for lo in [0xDC00u32, 0xDC01, 0xDFFF] {
                let s = format!("{{\"k\":\"\\u{hi:04x}\\u{lo:04x}\"}}");
                record(s.as_bytes(), "valid surrogate pair", &mut pair_cases, &mut pair_gaps);
            }
            for tail in ["\\u0041", "\\uD800", "x", "\\n"] {
                let s = format!("{{\"k\":\"\\u{hi:04x}{tail}\"}}");
                record(
                    s.as_bytes(),
                    "unpaired high surrogate",
                    &mut pair_cases,
                    &mut pair_gaps,
                );
            }
        }
        assert_eq!(pair_cases, 7 * 1_024);
        assert_eq!(
            pair_gaps,
            4 * 1_024,
            "a high surrogate not followed by \\u + low surrogate is a gap"
        );

        // Every printable ASCII byte after a backslash: only the nine JSON
        // escapes are legal; `\u` alone is incomplete; the rest is rejected.
        let mut esc_cases = 0usize;
        let mut esc_gaps = 0usize;
        for b in 0x20u8..=0x7e {
            let mut v = b"{\"k\":\"\\".to_vec();
            v.push(b);
            v.extend_from_slice(b"\"}");
            record(&v, "backslash + printable byte", &mut esc_cases, &mut esc_gaps);
        }
        assert_eq!(esc_cases, 95);
        assert_eq!(esc_gaps, 0);

        // Exhaustive short string contents (escapes, hex digits, raw space /
        // newline, quotes, surrogate-material letters) in value and key
        // position. Fragments are <= 5 bytes, so no complete `\uXXXX` escape
        // (which needs 6 bytes) can form here; this exercises malformed and
        // truncated escapes, raw control bytes and early quotes.
        const CONTENT: &[u8] = b"\\\"u01eEaD8 \n";
        let mut content_cases = 0usize;
        let mut content_gaps = 0usize;
        for_each_string(CONTENT, 5, |frag| {
            let mut v = b"{\"k\":\"".to_vec();
            v.extend_from_slice(frag);
            v.extend_from_slice(b"\"}");
            record(
                &v,
                "exhaustive string content in value",
                &mut content_cases,
                &mut content_gaps,
            );

            let mut k = b"{\"".to_vec();
            k.extend_from_slice(frag);
            k.extend_from_slice(b"\":0}");
            record(
                &k,
                "exhaustive string content in key",
                &mut content_cases,
                &mut content_gaps,
            );
        });
        assert_eq!(content_cases, 2 * 271_453);
        assert_eq!(
            content_gaps, 0,
            "fragments <= 5 bytes cannot complete a unicode escape"
        );
    }

    #[test]
    fn number_and_literal_edge_cases_match_serde() {
        let valid_numbers = [
            "0",
            "-0",
            "1",
            "-1",
            "10",
            "-10",
            "1234567890",
            "0.0",
            "-0.0",
            "1.5",
            "-1.25",
            "0.0001",
            "1e0",
            "1E0",
            "1e+0",
            "1e-0",
            "1e10",
            "-1.5e+10",
            "1e308",
            "1e-999",
            "1.7976931348623157e308",
            "5e-324",
            "999999999999999999999999999999999999999",
        ];
        for n in valid_numbers {
            for s in [
                format!("{{\"n\":{n}}}"),
                format!("{{\"n\":[{n}]}}"),
                format!("{{\"n\":{n},\"m\":{n}}}"),
            ] {
                assert!(
                    !assert_matches_serde(s.as_bytes(), "valid number"),
                    "unexpected value-layer gap for {s:?}"
                );
                assert!(fsm_full(s.as_bytes()), "FSM should accept valid number {s:?}");
                assert!(serde_object(s.as_bytes()), "serde_json should accept {s:?}");
            }
        }

        let invalid_numbers = [
            "-",
            "--1",
            "+1",
            "01",
            "00",
            "-01",
            "1.",
            "1.e2",
            ".5",
            "-.5",
            "1e",
            "1e+",
            "1e-",
            "1e1.2",
            "1e1e1",
            "1.2.3",
            "0x1",
            "1_000",
            "1e 2",
            "1e+ 2",
            "1e++2",
            "1e--2",
            "0.",
            "NaN",
            "Infinity",
            "1e+2e3",
        ];
        for n in invalid_numbers {
            for s in [
                format!("{{\"n\":{n}}}"),
                format!("{{\"n\":[{n}]}}"),
            ] {
                assert!(
                    !assert_matches_serde(s.as_bytes(), "invalid number"),
                    "invalid number should be rejected by both: {s:?}"
                );
                assert!(!fsm_full(s.as_bytes()), "FSM should reject invalid number {s:?}");
                assert!(!serde_object(s.as_bytes()), "serde_json should reject {s:?}");
            }
        }

        // Syntactically valid numbers whose magnitude overflows f64: the FSM
        // accepts, serde_json rejects with "number out of range" (a gap).
        let overflow_numbers = [
            "1e999",
            "-1e999",
            "1e309",
            "-1e309",
            "1.8e308",
            "1e1111",
            "1.7976931348623159e308",
            "-1.7976931348623159e308",
        ];
        for n in overflow_numbers {
            for s in [
                format!("{{\"n\":{n}}}"),
                format!("{{\"n\":[{n}]}}"),
            ] {
                assert!(
                    assert_matches_serde(s.as_bytes(), "out-of-range number"),
                    "expected a documented value-layer gap for {s:?}"
                );
                assert!(fsm_full(s.as_bytes()), "syntax FSM should accept {s:?}");
                assert!(!serde_object(s.as_bytes()), "serde_json should reject {s:?}");
            }
        }
        let huge_int = format!("{{\"n\":{}}}", "9".repeat(400));
        assert!(assert_matches_serde(huge_int.as_bytes(), "400-digit integer"));
        assert!(fsm_full(huge_int.as_bytes()));
        assert!(!serde_object(huge_int.as_bytes()));

        // Literals: exactly true/false/null, as whole tokens only.
        for lit in ["true", "false", "null"] {
            for s in [
                format!("{{\"v\":{lit}}}"),
                format!("{{\"v\":[{lit}]}}"),
                format!("{{\"v\":{{\"w\":{lit}}}}}"),
            ] {
                assert!(!assert_matches_serde(s.as_bytes(), "valid literal"));
                assert!(fsm_full(s.as_bytes()), "FSM should accept {s:?}");
                assert!(serde_object(s.as_bytes()), "serde_json should accept {s:?}");
            }
        }
        for lit in [
            "tru", "truex", "true1", "True", "TRUE", "fals", "falsee", "False", "nul",
            "nullx", "Null", "None", "undefined", "tru e", "t", "f", "n",
        ] {
            for s in [
                format!("{{\"v\":{lit}}}"),
                format!("{{\"v\":[{lit}]}}"),
            ] {
                assert!(
                    !assert_matches_serde(s.as_bytes(), "invalid literal"),
                    "invalid literal should be rejected by both: {s:?}"
                );
                assert!(!fsm_full(s.as_bytes()), "FSM should reject {s:?}");
                assert!(!serde_object(s.as_bytes()), "serde_json should reject {s:?}");
            }
        }
    }

    #[test]
    fn seeded_random_strings_and_tokens_match_serde() {
        let mut rng = Rng::new(0x5EED_1234_5678_9ABC);
        let pieces = token_pieces();
        let mut cases = 0usize;
        let mut gaps = 0usize;
        let mut objects = 0usize;

        // Random printable ASCII (0x20..=0x7e), lengths 0..=39.
        for _ in 0..20_000 {
            let len = rng.below(40);
            let bytes: Vec<u8> = (0..len).map(|_| 0x20 + rng.below(95) as u8).collect();
            cases += 1;
            if assert_matches_serde(&bytes, "random printable ASCII") {
                gaps += 1;
            }
            if serde_object(&bytes) {
                objects += 1;
            }
        }

        // Random concatenations of JSON-ish token pieces (1..=10 pieces).
        for _ in 0..20_000 {
            let n = 1 + rng.below(10);
            let mut bytes = Vec::new();
            for _ in 0..n {
                bytes.extend_from_slice(rng.pick(&pieces));
            }
            cases += 1;
            if assert_matches_serde(&bytes, "random JSON token chunks") {
                gaps += 1;
            }
            if serde_object(&bytes) {
                objects += 1;
            }
        }

        assert_eq!(cases, 40_000);
        assert!(
            gaps > 0,
            "token corpus should exercise the documented value-layer gaps"
        );
        assert!(
            objects > 0,
            "token corpus should produce some valid JSON objects"
        );
    }

    // ---- 2. generated valid objects: prefixes, truncations, mutations ----

    #[test]
    fn generated_valid_objects_are_complete_and_all_prefixes_accepted() {
        let mut rng = Rng::new(0xA11C_E5EE_D00D_1234);
        let mut total_bytes = 0usize;
        let mut with_array = 0usize;
        let mut with_unicode_escape = 0usize;
        let mut with_raw_utf8 = 0usize;
        for case in 0..300 {
            let s = gen_object_root(&mut rng, false);
            let bytes = s.as_bytes();
            total_bytes += bytes.len();
            if s.contains('[') {
                with_array += 1;
            }
            if s.contains("\\u") {
                with_unicode_escape += 1;
            }
            if s.chars().any(|c| !c.is_ascii()) {
                with_raw_utf8 += 1;
            }

            assert!(
                serde_object(bytes),
                "generator emitted invalid JSON (case {case}): {s:?}"
            );
            assert!(
                fsm_full(bytes),
                "FSM rejects generated object (case {case}): {s:?}"
            );
            assert_eq!(
                bytes.last(),
                Some(&b'}'),
                "root must close on the last byte (case {case}): {s:?}"
            );

            // Feed byte-by-byte: every prefix must be accepted, and only the
            // full string may be reported complete.
            let mut st = JsonState::new();
            for (i, &b) in bytes.iter().enumerate() {
                assert!(
                    st.advance(&[b]),
                    "prefix of length {} rejected (case {case}): {:?}",
                    i + 1,
                    String::from_utf8_lossy(&bytes[..=i])
                );
                assert_eq!(
                    st.is_complete(),
                    i + 1 == bytes.len(),
                    "completion flag wrong at byte {} (case {case}): {:?}",
                    i + 1,
                    String::from_utf8_lossy(&bytes[..=i])
                );
            }
            assert!(st.is_complete());

            // The same full string fed in random token-sized chunks must also
            // be accepted and end complete.
            let mut chunked = JsonState::new();
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + 1 + rng.below(6)).min(bytes.len());
                assert!(
                    chunked.advance(&bytes[i..end]),
                    "chunk [{i}..{end}) rejected (case {case}): {s:?}"
                );
                i = end;
            }
            assert!(
                chunked.is_complete(),
                "chunked feed did not end complete (case {case}): {s:?}"
            );
        }
        assert!(total_bytes > 300 * 10, "generated objects should be non-trivial");
        assert!(with_array > 0, "generator should emit arrays");
        assert!(with_unicode_escape > 0, "generator should emit unicode escapes");
        assert!(with_raw_utf8 > 0, "generator should emit raw UTF-8");
    }

    #[test]
    fn mutated_ascii_objects_match_serde_and_never_panic() {
        let mut rng = Rng::new(0x3EED_0B1E_C75A_0001);
        let mut cases = 0usize;
        let mut complete_mutants = 0usize;
        for _ in 0..120 {
            let s = gen_object_root(&mut rng, true);
            let base = s.as_bytes();
            assert!(
                serde_object(base),
                "ASCII generator emitted invalid JSON: {s:?}"
            );
            assert!(fsm_full(base), "FSM rejected ASCII generated object: {s:?}");

            // Explicit random truncations: every proper prefix is an accepted
            // prefix, never complete, and never parses as an object.
            for _ in 0..8 {
                let k = rng.below(base.len());
                let prefix = &base[..k];
                let mut st = JsonState::new();
                assert!(
                    st.advance(prefix),
                    "truncation [{k}] rejected: {:?}",
                    String::from_utf8_lossy(prefix)
                );
                assert!(
                    !st.is_complete(),
                    "proper prefix reported complete: {:?}",
                    String::from_utf8_lossy(prefix)
                );
                assert!(
                    !assert_matches_serde(prefix, "truncated ASCII object"),
                    "proper prefix should not parse as an object: {:?}",
                    String::from_utf8_lossy(prefix)
                );
            }

            // Random single mutations: compare exactly with serde_json (the
            // ASCII-safe corpus must not hit a value-layer gap) and feed both
            // whole and in random token-sized chunks without panicking.
            for _ in 0..30 {
                let m = mutate(&mut rng, base);
                cases += 1;
                let gap = assert_matches_serde(&m, "mutated ASCII object");
                assert!(
                    !gap,
                    "ASCII-safe mutation unexpectedly hit a value-layer gap: {:?}",
                    String::from_utf8_lossy(&m)
                );
                if fsm_full(&m) {
                    complete_mutants += 1;
                }

                let mut whole = JsonState::new();
                let whole_ok = whole.advance(&m);
                let mut chunked = JsonState::new();
                let mut chunked_ok = true;
                let mut i = 0;
                while i < m.len() {
                    let end = (i + 1 + rng.below(6)).min(m.len());
                    if !chunked.advance(&m[i..end]) {
                        chunked_ok = false;
                        break;
                    }
                    i = end;
                }
                assert_eq!(
                    whole_ok,
                    chunked_ok,
                    "chunking changed mutation acceptance: {:?}",
                    String::from_utf8_lossy(&m)
                );
                if whole_ok {
                    assert_eq!(
                        whole.is_complete(),
                        chunked.is_complete(),
                        "chunking changed mutation completion: {:?}",
                        String::from_utf8_lossy(&m)
                    );
                }
            }
        }
        assert_eq!(cases, 120 * 30);
        assert!(
            complete_mutants > 0,
            "mutations should still yield some valid objects"
        );
    }

    // ---- 3. no panics for random bytes / token-sized chunking ----

    #[test]
    fn random_bytes_and_chunking_match_whole_and_never_panic() {
        let mut rng = Rng::new(0xF00D_BEEF_CAFE_1234);
        let pieces = token_pieces();
        const STRUCTURAL: &[u8] = b"{}[]\":,01-.etfnu\\ x\n\t\r";
        let mut cases = 0usize;
        let mut accepted = 0usize;
        let mut complete = 0usize;
        let mut gaps = 0usize;
        for _ in 0..5_000 {
            let mut bytes: Vec<u8> = Vec::new();
            match rng.below(4) {
                0 => {
                    // arbitrary bytes 0..=255
                    for _ in 0..rng.below(48) {
                        bytes.push(rng.byte());
                    }
                }
                1 => {
                    // random structural bytes
                    for _ in 0..rng.below(48) {
                        bytes.push(rng.pick(STRUCTURAL));
                    }
                }
                2 => {
                    // random concatenation of token pieces
                    for _ in 0..1 + rng.below(8) {
                        bytes.extend_from_slice(rng.pick(&pieces));
                    }
                }
                _ => {
                    // mixed byte soup
                    for _ in 0..rng.below(48) {
                        bytes.push(match rng.below(3) {
                            0 => rng.byte(),
                            1 => rng.pick(STRUCTURAL),
                            _ => 0x20 + rng.below(95) as u8,
                        });
                    }
                }
            }
            cases += 1;

            // whole-string verdict
            let mut whole = JsonState::new();
            let whole_ok = whole.advance(&bytes);
            let whole_complete = whole_ok && whole.is_complete();

            // random token-sized chunks 1..=8 bytes
            let mut chunked = JsonState::new();
            let mut chunked_ok = true;
            let mut i = 0;
            while i < bytes.len() {
                let end = (i + 1 + rng.below(8)).min(bytes.len());
                if !chunked.advance(&bytes[i..end]) {
                    chunked_ok = false;
                    break;
                }
                i = end;
            }
            assert_eq!(
                whole_ok,
                chunked_ok,
                "chunking changed acceptance: {:?}",
                String::from_utf8_lossy(&bytes)
            );
            if whole_ok {
                assert_eq!(
                    whole_complete,
                    chunked.is_complete(),
                    "chunking changed completion: {:?}",
                    String::from_utf8_lossy(&bytes)
                );
            }

            // one byte at a time
            let mut bytewise = JsonState::new();
            let mut bytewise_ok = true;
            for &b in &bytes {
                if !bytewise.advance(&[b]) {
                    bytewise_ok = false;
                    break;
                }
            }
            assert_eq!(
                whole_ok,
                bytewise_ok,
                "bytewise feed changed acceptance: {:?}",
                String::from_utf8_lossy(&bytes)
            );
            if whole_ok {
                assert_eq!(
                    whole_complete,
                    bytewise.is_complete(),
                    "bytewise feed changed completion: {:?}",
                    String::from_utf8_lossy(&bytes)
                );
            }

            if whole_ok {
                accepted += 1;
            }
            if whole_complete {
                complete += 1;
            }
            if assert_matches_serde(&bytes, "random byte stream") {
                gaps += 1;
            }
        }
        assert_eq!(cases, 5_000);
        assert!(accepted > 0, "random streams should include accepted prefixes");
        assert!(complete > 0, "random streams should include complete objects");
        assert!(gaps > 0, "random streams should exercise value-layer gaps");
    }

    // ---- documented value-layer oracle gaps ----

    #[test]
    fn value_layer_gaps_are_documented_and_bounded() {
        // Class 1: raw non-UTF-8 bytes inside strings. The byte FSM accepts any
        // byte >= 0x20; serde_json requires UTF-8.
        let invalid_utf8: &[&[u8]] = &[
            b"{\"a\":\"\xFF\"}",
            b"{\"a\":\"\x80\"}",
            b"{\"a\":\"\xC3\"}",
            b"{\"a\":\"\xC0\xAF\"}",         // overlong
            b"{\"a\":\"\xE2\x82\"}",         // truncated euro
            b"{\"a\":\"\xED\xA0\x80\"}",     // UTF-8-encoded surrogate
            b"{\"a\":\"\xF4\x90\x80\x80\"}", // > U+10FFFF
            b"{\"\xFF\":0}",
        ];
        for bytes in invalid_utf8 {
            assert!(fsm_full(bytes), "syntax FSM should accept {bytes:?}");
            assert!(!serde_object(bytes), "serde_json should reject {bytes:?}");
            assert!(std::str::from_utf8(bytes).is_err());
            assert!(is_value_layer_gap(bytes));
        }

        // Raw *valid* UTF-8 strings and non-surrogate escapes parse in both.
        for s in [
            "{\"a\":\"é😀€\"}",
            "{\"é\":\"中\"}",
            "{\"a\":\"\u{7f}\"}",
            "{\"a\":\"\\u0000\"}",
            "{\"a\":\"\\uD7FF\"}",
            "{\"a\":\"\\uE000\"}",
            "{\"a\":\"\\uFFFF\"}",
            "{\"a\":\"\\uD83D\\uDE00\"}",
            "{\"a\":\"\\uD800\\uDC00\"}",
            "{\"a\":\"\\uDBFF\\uDFFF\"}",
        ] {
            assert!(
                !assert_matches_serde(s.as_bytes(), "raw valid UTF-8 / non-surrogate"),
                "unexpected gap for {s:?}"
            );
            assert!(fsm_full(s.as_bytes()));
            assert!(serde_object(s.as_bytes()));
        }

        // Class 2: unpaired UTF-16 surrogates. The syntax grammar allows any
        // \uXXXX; serde_json requires a high surrogate to be followed by \u +
        // low surrogate and rejects a lone low surrogate.
        let lone_surrogates: &[&[u8]] = &[
            b"{\"a\":\"\\uD800\"}",
            b"{\"a\":\"\\uDBFF\"}",
            b"{\"a\":\"\\uDC00\"}",
            b"{\"a\":\"\\uDFFF\"}",
            b"{\"a\":\"\\uD800\\u0041\"}",
            b"{\"a\":\"\\uD800\\uD800\"}",
            b"{\"a\":\"\\uD800x\"}",
            b"{\"a\":\"\\uD800\\n\"}",
            b"{\"a\":\"\\uD800\\\\\"}",
            b"{\"a\":\"\\uDC00\\uD800\"}",
            b"{\"\\uD800\":0}",
        ];
        for bytes in lone_surrogates {
            assert!(
                fsm_full(bytes),
                "syntax FSM accepts any \\uXXXX: {:?}",
                String::from_utf8_lossy(bytes)
            );
            assert!(
                !serde_object(bytes),
                "serde_json should reject lone surrogate: {:?}",
                String::from_utf8_lossy(bytes)
            );
            assert!(
                is_value_layer_gap(bytes),
                "should be classified as a gap: {:?}",
                String::from_utf8_lossy(bytes)
            );
        }

        // Class 3: syntactically valid numbers that overflow f64.
        let overflow_numbers = [
            "1e999",
            "-1e999",
            "1e309",
            "-1e309",
            "1.8e308",
            "1e1111",
            "1.7976931348623159e308",
            "-1.7976931348623159e308",
        ];
        for n in overflow_numbers {
            let s = format!("{{\"a\":{n}}}");
            assert!(fsm_full(s.as_bytes()), "syntax FSM should accept {s:?}");
            assert!(!serde_object(s.as_bytes()), "serde_json should reject {s:?}");
            assert!(is_value_layer_gap(s.as_bytes()), "should be a gap: {s:?}");
        }
        let huge_int = format!("{{\"a\":{}}}", "9".repeat(400));
        assert!(fsm_full(huge_int.as_bytes()));
        assert!(!serde_object(huge_int.as_bytes()));
        assert!(is_value_layer_gap(huge_int.as_bytes()));

        // The accepted boundary stays in exact agreement.
        for s in [
            "{\"a\":1.7976931348623157e308}",
            "{\"a\":-1.7976931348623157e308}",
            "{\"a\":1e-999}",
            "{\"a\":5e-324}",
            "{\"a\":999999999999999999999999999999999999999}",
        ] {
            assert!(
                !assert_matches_serde(s.as_bytes(), "f64 boundary"),
                "unexpected gap for {s:?}"
            );
            assert!(fsm_full(s.as_bytes()));
            assert!(serde_object(s.as_bytes()));
        }

        // Ordinary syntax errors are *not* swallowed as gaps.
        for s in [
            "{\"a\":}",
            "{\"a\":1,}",
            "{\"a\":01}",
            "{\"a\":1.}",
            "{\"a\":truex}",
            "{\"a\":\"\\q\"}",
            "{\"a\":\"\\u12\"}",
            "{\"a\":\"\\u12G4\"}",
            "{\"a\":1}x",
            "[]",
            "[1]",
            "1",
            "\"x\"",
            "",
            "{\"a\":\"x\ny\"}",
        ] {
            assert!(!fsm_full(s.as_bytes()), "FSM should reject {s:?}");
            assert!(!serde_object(s.as_bytes()), "serde_json should reject {s:?}");
            assert!(
                !is_value_layer_gap(s.as_bytes()),
                "syntax error misclassified as value-layer gap: {s:?}"
            );
        }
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
