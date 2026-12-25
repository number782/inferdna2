//! Assistant token-id history for chat prefix reuse.
//!
//! When a chat response is generated, the server can remember the *exact*
//! generated content token ids keyed by the assistant text. On a follow-up
//! request, [`TokenHistory::sanitize_messages`] replaces matching assistant
//! history contents with unique sentinels; the caller renders the chat template
//! with those sentinels and then calls
//! [`inferdna2_tokenizer::Tokenizer::encode_with_overrides`] to splice the
//! recorded ids back in. The resulting prompt token sequence reproduces the
//! generated assistant tokens exactly, so the new prompt's longest common
//! prefix with the previous KV can extend through the assistant content
//! instead of stopping at an assistant-header boundary where re-tokenizing the
//! text produces different token boundaries.
//!
//! The wire/API surface is plain text; this is only an internal prompt-token
//! cache. It is deliberately conservative:
//! - enabled only for template families whose history assistant content is
//!   inserted verbatim (`qwen3*`, `qwen35*`, `qwen4exp`, `ernie4_5-moe`; Muse
//!   escapes content, Inkling uses a different format — both disabled);
//! - only plain assistant messages before the last user message (history),
//!   with no `tool_calls`, no images, non-empty content with no leading/trailing
//!   whitespace, and no `<think>`/`</think>` tags;
//! - sentinels use private-use characters, carry a per-call nonce, and are
//!   verified absent from every message field before use.
//!
//! Integration sketch (root wires `crates/inferdna2-serve/src/server.rs`):
//! ```ignore
//! // Shared: add `history: Arc<TokenHistory>`, built once in `serve`:
//! let history = Arc::new(TokenHistory::from_env_for_arch(&sess.cfg.arch));
//! // handle_chat, after parsing `msgs` (and before template render):
//! let (render_msgs, overrides) = sh.history.sanitize_messages(&msgs);
//! let text = sh.tok.render_chat_with_tools(&render_msgs, think, effective_tools)?;
//! let prompt = sh.tok.encode_with_overrides(&text, &overrides);
//! // record (plain chat only; e.g. !tools_on && !think && n == 1):
//! if let Some(ids) = derive_content_ids(&sh.tok, &r.tokens, &r.text, &r.finish_reason) {
//!     sh.history.record(&r.text, &ids);
//! }
//! ```
//! With `n > 1`, `think`, `tools`, or image requests the caller can skip
//! recording; sanitize itself is safe to call unconditionally for the enabled
//! families (it only rewrites matching plain assistant history).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use inferdna2_tokenizer::{ChatMessage, Tokenizer};

/// Default maximum number of remembered assistant contents.
pub const DEFAULT_CAP: usize = 64;
/// Environment variable overriding the cap; `0` (or empty) disables history.
pub const ENV_CAP: &str = "INF_TOKEN_HISTORY";

/// Private-use sentinel markers; chosen so ordinary prompts/templates never
/// contain them and the template passes them through verbatim.
const SENTINEL_OPEN: &str = "\u{E000}";
const SENTINEL_CLOSE: &str = "\u{E001}";

/// Sentinel prefix; full sentinel is `U+E000 DSHTOK{nonce}_{index} U+E001`.
fn sentinel_for(nonce: u64, index: usize) -> String {
    format!("{SENTINEL_OPEN}DSHTOK{nonce}_{index}{SENTINEL_CLOSE}")
}

/// Resolve the configured cap: `INF_TOKEN_HISTORY` (0 disables) or 64.
pub fn env_cap() -> usize {
    match std::env::var(ENV_CAP) {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) => n,
            Err(_) => DEFAULT_CAP,
        },
        Err(_) => DEFAULT_CAP,
    }
}

/// Template families for which plain assistant history content is inserted
/// verbatim by the GGUF chat template (and generation ends with the same
/// assistant prefix that history renders, so exact content ids extend reuse).
/// Everything else (Muse `esc()`, Inkling's custom format, unknown) is disabled.
pub fn arch_supported(arch: &str) -> bool {
    arch.starts_with("qwen3")
        || arch.starts_with("qwen35")
        || arch == "qwen4exp"
        || arch == "ernie4_5-moe"
}

#[derive(Clone)]
pub struct TokenHistory {
    inner: Arc<Mutex<Inner>>,
    cap: usize,
    enabled: bool,
}

struct Inner {
    entries: HashMap<String, Entry>,
    tick: u64,
}

struct Entry {
    ids: Vec<u32>,
    last_used: u64,
}

/// Monotonic per-process nonce; sentinels are only meaningful within one
/// render/encode call, but a unique nonce also avoids cross-request collisions
/// if the same map is reused while an override list is alive.
static NEXT_NONCE: AtomicU64 = AtomicU64::new(0);

impl TokenHistory {
    /// Enabled history with `cap` entries (cap 0 disables; arch is not checked).
    pub fn new(cap: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                entries: HashMap::new(),
                tick: 0,
            })),
            cap,
            enabled: cap > 0,
        }
    }

    /// History for a model architecture: enabled only when `cap > 0` and the
    /// architecture is in [`arch_supported`]. Unknown/unsupported families get a
    /// disabled history (sanitize/record become no-ops).
    pub fn for_arch(cap: usize, arch: &str) -> Self {
        let enabled = cap > 0 && arch_supported(arch);
        Self {
            inner: Arc::new(Mutex::new(Inner {
                entries: HashMap::new(),
                tick: 0,
            })),
            cap,
            enabled,
        }
    }

    /// Like [`TokenHistory::for_arch`] with `cap` from `INF_TOKEN_HISTORY`.
    pub fn from_env_for_arch(arch: &str) -> Self {
        Self::for_arch(env_cap(), arch)
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        if !self.enabled {
            return 0;
        }
        self.inner
            .lock()
            .map(|g| g.entries.len())
            .unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.entries.clear();
            g.tick = 0;
        }
    }

    /// Remember `content -> exact content token ids`. Empty content/ids and
    /// disabled histories are ignored. LRU: least-recently used is evicted when
    /// the cap is exceeded.
    pub fn record(&self, content: &str, ids: &[u32]) {
        if !self.enabled || self.cap == 0 || content.is_empty() || ids.is_empty() {
            return;
        }
        let Ok(mut g) = self.inner.lock() else {
            return;
        };
        g.tick = g.tick.wrapping_add(1);
        let tick = g.tick;
        g.entries.insert(
            content.to_string(),
            Entry {
                ids: ids.to_vec(),
                last_used: tick,
            },
        );
        while g.entries.len() > self.cap {
            let Some(old) = g
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            g.entries.remove(&old);
        }
    }

    /// Look up recorded content ids, refreshing LRU recency on a hit.
    pub fn lookup(&self, content: &str) -> Option<Vec<u32>> {
        if !self.enabled || content.is_empty() {
            return None;
        }
        let mut g = self.inner.lock().ok()?;
        g.tick = g.tick.wrapping_add(1);
        let tick = g.tick;
        let e = g.entries.get_mut(content)?;
        e.last_used = tick;
        Some(e.ids.clone())
    }

    /// Replace matching assistant history contents with unique sentinels and
    /// return `(rewritten_messages, overrides)` where each override is
    /// `(sentinel, exact_content_ids)` for
    /// [`Tokenizer::encode_with_overrides`].
    ///
    /// Only assistant messages strictly before the last `user` message are
    /// eligible, and only when: no `tool_calls`, no images, non-empty content
    /// with no leading/trailing whitespace, no `<think>`/`</think>` tags, and a
    /// recorded content match. Disabled histories / unsupported archs / no
    /// `user` message / no matches return the messages unchanged with no
    /// overrides. Sentinels are verified absent from every message field.
    pub fn sanitize_messages(
        &self,
        msgs: &[ChatMessage],
    ) -> (Vec<ChatMessage>, Vec<(String, Vec<u32>)>) {
        let base = NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
        self.sanitize_with_nonce(msgs, base)
    }

    /// Deterministic-nonce variant of [`TokenHistory::sanitize_messages`]
    /// (unit tests; if a candidate sentinel occurs in any message field the
    /// nonce is incremented until all caveats are absent).
    fn sanitize_with_nonce(
        &self,
        msgs: &[ChatMessage],
        base_nonce: u64,
    ) -> (Vec<ChatMessage>, Vec<(String, Vec<u32>)>) {
        let mut out = msgs.to_vec();
        let mut overrides: Vec<(String, Vec<u32>)> = Vec::new();
        if !self.enabled || msgs.is_empty() {
            return (out, overrides);
        }
        // Assistant history only: messages strictly before the last user turn.
        // A request ending in an assistant message (or with no user message) is
        // a continuation / non-history shape; do not rewrite.
        let Some(last_user) = msgs.iter().rposition(|m| m.role == "user") else {
            return (out, overrides);
        };
        let mut cands: Vec<(usize, Vec<u32>)> = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            if i >= last_user {
                break;
            }
            if m.role != "assistant" || !m.tool_calls.is_empty() || m.images != 0 {
                continue;
            }
            if m.content.is_empty() || m.content.trim() != m.content {
                continue;
            }
            if m.content.contains("\u{3c}think\u{3e}")
                || m.content.contains("\u{3c}/think\u{3e}")
            {
                continue;
            }
            if let Some(ids) = self.lookup(&m.content) {
                cands.push((i, ids));
            }
        }
        if cands.is_empty() {
            return (out, overrides);
        }
        // Choose a nonce whose sentinels do not occur anywhere in the message
        // fields (the template passes message fields through verbatim for the
        // enabled families; static template text has no PUA sentinel strings).
        let mut nonce = base_nonce;
        loop {
            let collides = cands
                .iter()
                .enumerate()
                .any(|(k, _)| sentinel_in_fields(&sentinel_for(nonce, k), msgs));
            if !collides {
                break;
            }
            nonce = nonce.wrapping_add(1);
        }
        for (k, (i, ids)) in cands.into_iter().enumerate() {
            let sentinel = sentinel_for(nonce, k);
            out[i].content = sentinel.clone();
            overrides.push((sentinel, ids));
        }
        (out, overrides)
    }
}

/// `true` if `candidate` occurs in any serialized message field (content, role,
/// name, tool-call ids/names/arguments). Used to guarantee a sentinel is absent
/// from everything the template can emit.
fn sentinel_in_fields(candidate: &str, msgs: &[ChatMessage]) -> bool {
    msgs.iter().any(|m| {
        m.role.contains(candidate)
            || m.content.contains(candidate)
            || m.name.as_deref().is_some_and(|s| s.contains(candidate))
            || m.tool_call_id
                .as_deref()
                .is_some_and(|s| s.contains(candidate))
            || m.tool_calls.iter().any(|tc| {
                tc.id.contains(candidate)
                    || tc.kind.contains(candidate)
                    || tc.function.name.contains(candidate)
                    || tc.function.arguments.to_string().contains(candidate)
            })
    })
}

impl Default for TokenHistory {
    /// Safe default: disabled history (unknown architecture). Use
    /// [`TokenHistory::for_arch`]/[`TokenHistory::from_env_for_arch`] in the
    /// server so the template family is checked.
    fn default() -> Self {
        Self::for_arch(env_cap(), "")
    }
}

/// Derive the exact content token ids from a generation result so they can be
/// recorded: `tokens` is `GenResult::tokens` (all generated tokens), `text` is
/// `GenResult::text`, and `finish_reason` is `GenResult::finish_reason`.
///
/// Rules (conservative): empty text or `finish_reason == "tool_calls"` -> None.
/// If `decode(tokens) == text`, all tokens are the content. Otherwise try
/// dropping 1..=3 trailing tokens; if the remaining prefix decodes exactly to
/// `text` and the dropped tail decodes to empty or consists only of EOS/EOT
/// tokens, those trailing tokens are stop/EOS bookkeeping and the prefix is the
/// content. Any other mismatch (e.g. a stop string matched inside a token, or
/// reasoning text) returns None so the caller skips recording rather than
/// recording wrong ids. The caller should also skip `think`/tools requests.
pub fn derive_content_ids(
    tok: &Tokenizer,
    tokens: &[u32],
    text: &str,
    finish_reason: &str,
) -> Option<Vec<u32>> {
    if text.is_empty() || tokens.is_empty() || finish_reason == "tool_calls" {
        return None;
    }
    if tok.decode(tokens) == text {
        return Some(tokens.to_vec());
    }
    let max_drop = tokens.len().min(3);
    for k in 1..=max_drop {
        let split = tokens.len() - k;
        let prefix = &tokens[..split];
        if tok.decode(prefix) != text {
            continue;
        }
        let tail = &tokens[split..];
        let tail_text = tok.decode(tail);
        let eos_like = tail.iter().all(|&t| t == tok.eos_id || t == tok.eot_id);
        if tail_text.is_empty() || eos_like {
            return Some(prefix.to_vec());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            ..Default::default()
        }
    }

    #[test]
    fn record_lookup_lru_eviction_and_cap() {
        let h = TokenHistory::new(2);
        h.record("a", &[1]);
        h.record("b", &[2]);
        assert_eq!(h.lookup("a"), Some(vec![1])); // refresh a
        h.record("c", &[3]); // evict b (oldest)
        assert_eq!(h.lookup("a"), Some(vec![1]));
        assert_eq!(h.lookup("b"), None);
        assert_eq!(h.lookup("c"), Some(vec![3]));
        assert_eq!(h.len(), 2);
        assert_eq!(h.lookup("missing"), None);
        // Empty content/ids ignored; rewrite refreshes value.
        h.record("", &[9]);
        h.record("a", &[]);
        assert_eq!(h.lookup("a"), Some(vec![1]));
        h.record("a", &[11]);
        assert_eq!(h.lookup("a"), Some(vec![11]));
        // cap 0 disables.
        let z = TokenHistory::new(0);
        z.record("x", &[1]);
        assert_eq!(z.lookup("x"), None);
        assert!(!z.is_enabled());
        z.record("x", &[1]);
        assert_eq!(z.len(), 0);
    }

    #[test]
    fn arch_gating() {
        for a in ["qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen4exp", "ernie4_5-moe"] {
            assert!(arch_supported(a), "{a}");
            assert!(TokenHistory::for_arch(4, a).is_enabled(), "{a}");
        }
        for a in ["muse-glimmer", "inkling2_loop", "qwen2", "", "qwen4"] {
            assert!(!arch_supported(a), "{a}");
            assert!(!TokenHistory::for_arch(4, a).is_enabled(), "{a}");
        }
        assert!(!TokenHistory::default().is_enabled());
        assert!(!TokenHistory::for_arch(0, "qwen4exp").is_enabled());
    }

    #[test]
    fn sanitize_rewrites_only_safe_assistant_history() {
        let h = TokenHistory::new(8);
        h.record("first reply", &[10, 11]);
        h.record("second reply", &[20, 21]);
        h.record("tool reply", &[30]);
        h.record(" ws reply", &[40]);
        h.record("\u{3c}think\u{3e}think reply\u{3c}/think\u{3e}", &[50]);
        h.record("tail reply", &[60]);
        let mut tool_assistant = msg("assistant", "tool reply");
        tool_assistant.tool_calls.push(inferdna2_tokenizer::ToolCall {
            id: "call_0".into(),
            kind: "function".into(),
            function: inferdna2_tokenizer::FunctionCall {
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
            },
        });
        let mut img_assistant = msg("assistant", "first reply");
        img_assistant.images = 1;
        let msgs = vec![
            msg("system", "sys"),
            msg("user", "q1"),
            msg("assistant", "first reply"),
            msg("user", "q2"),
            tool_assistant,
            img_assistant,
            msg("assistant", " ws reply"),
            msg("assistant", "\u{3c}think\u{3e}think reply\u{3c}/think\u{3e}"),
            msg("user", "q3"),
            msg("user", "q4"),
            msg("assistant", "tail reply"), // after last user: continuation
        ];
        let (out, ov) = h.sanitize_with_nonce(&msgs, 0);
        // Only first reply (index 2) and second reply? second reply isn't in the
        // message list above (only recorded); first reply at index 2 and
        // img_assistant skipped (images), tool reply skipped (tool_calls),
        // whitespace/think skipped, tail reply after last user skipped.
        assert_eq!(ov.len(), 1, "overrides: {ov:?}");
        assert!(out[2].content.starts_with('\u{E000}'));
        assert_eq!(out[2].content, ov[0].0);
        assert_eq!(ov[0].1, vec![10, 11]);
        // Everything else unchanged.
        for i in [0, 1, 3, 4, 5, 6, 7, 8, 9, 10] {
            assert_eq!(out[i].content, msgs[i].content, "msg {i}");
        }
        // Multiple matching history messages get distinct sentinels in order.
        let h2 = TokenHistory::new(8);
        h2.record("A", &[1]);
        h2.record("B", &[2]);
        let msgs2 = vec![
            msg("user", "u1"),
            msg("assistant", "A"),
            msg("user", "u2"),
            msg("assistant", "B"),
            msg("user", "u3"),
            msg("assistant", "A"),
        ];
        let (out2, ov2) = h2.sanitize_with_nonce(&msgs2, 7);
        // Last message is after last user -> untouched; two history matches.
        assert_eq!(ov2.len(), 2);
        assert_eq!(ov2[0].1, vec![1]);
        assert_eq!(ov2[1].1, vec![2]);
        assert_ne!(ov2[0].0, ov2[1].0);
        assert_eq!(out2[1].content, ov2[0].0);
        assert_eq!(out2[3].content, ov2[1].0);
        assert_eq!(out2[5].content, "A");
        // Disabled history / unknown arch is a no-op.
        let off = TokenHistory::default();
        off.record("A", &[1]);
        let (o3, ov3) = off.sanitize_messages(&msgs2);
        assert!(ov3.is_empty());
        assert_eq!(o3[1].content, "A");
        // No user message -> no rewrite.
        let (o4, ov4) = h2.sanitize_with_nonce(&[msg("assistant", "A")], 0);
        assert!(ov4.is_empty());
        assert_eq!(o4[0].content, "A");
    }

    #[test]
    fn sanitize_sentinel_avoids_collisions_with_message_fields() {
        let h = TokenHistory::new(4);
        h.record("A", &[1]);
        let colliding = sentinel_for(0, 0);
        let msgs = vec![
            msg("user", &format!("please echo {colliding} now")),
            msg("assistant", "A"),
            msg("user", "next"),
        ];
        let (out, ov) = h.sanitize_with_nonce(&msgs, 0);
        assert_eq!(ov.len(), 1);
        assert_ne!(ov[0].0, colliding);
        assert_eq!(ov[0].0, sentinel_for(1, 0));
        assert_eq!(out[0].content, msgs[0].content); // user text untouched
        assert!(out[0].content.contains(&colliding));
        // A collision in a tool-call argument / name also increments.
        let h2 = TokenHistory::new(4);
        h2.record("A", &[1]);
        let mut tc = msg("assistant", "irrelevant");
        tc.tool_calls.push(inferdna2_tokenizer::ToolCall {
            id: "c".into(),
            kind: "function".into(),
            function: inferdna2_tokenizer::FunctionCall {
                name: format!("fn{}", sentinel_for(3, 0)),
                arguments: serde_json::json!({}),
            },
        });
        let msgs2 = vec![tc, msg("assistant", "A"), msg("user", "u")];
        let (_, ov2) = h2.sanitize_with_nonce(&msgs2, 3);
        assert_eq!(ov2[0].0, sentinel_for(4, 0));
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
    fn sanitize_plus_encode_overrides_reproduces_qwen3_prompt_and_uses_recorded_ids() {
        let Some(tok) = qwen3_tokenizer() else {
            return;
        };
        let content = "The capital of France is Paris.";
        let orig = vec![
            msg("user", "What is the capital of France?"),
            msg("assistant", content),
            msg("user", "And of Italy?"),
        ];
        let native_text = tok.render_chat_with_tools(&orig, false, &[]).unwrap();
        let native_ids = tok.encode(&native_text);

        // Case 1: recorded ids are exactly the native content encoding ->
        // sanitized render + overrides reproduces the native prompt exactly.
        let h = TokenHistory::for_arch(8, "qwen3");
        h.record(content, &tok.encode(content));
        let (san, ov) = h.sanitize_messages(&orig);
        assert_eq!(ov.len(), 1);
        assert_eq!(san[1].content, ov[0].0);
        let text = tok.render_chat_with_tools(&san, false, &[]).unwrap();
        assert!(text.contains(&ov[0].0));
        assert_eq!(
            tok.encode_with_overrides(&text, &ov),
            native_ids,
            "stored ids should splice to the same prompt"
        );

        // Case 2: recorded ids differ from native content encoding (as real
        // generated token boundaries can) -> the spliced prompt emits exactly
        // those ids, so the previous KV can be reused through the content.
        let h2 = TokenHistory::for_arch(8, "qwen3");
        let gen_ids = vec![101u32, 202, 303, 404];
        h2.record(content, &gen_ids);
        let (san2, ov2) = h2.sanitize_messages(&orig);
        let text2 = tok.render_chat_with_tools(&san2, false, &[]).unwrap();
        let ids = tok.encode_with_overrides(&text2, &ov2);
        let (pre, post) = text2.split_once(&ov2[0].0).unwrap();
        let mut want = tok.encode(pre);
        want.extend_from_slice(&gen_ids);
        want.extend(tok.encode(post));
        assert_eq!(ids, want);
        assert_ne!(ids, native_ids);
        // The generated ids appear contiguously in the prompt ids.
        assert!(ids.windows(gen_ids.len()).any(|w| w == gen_ids.as_slice()));
    }

    #[test]
    fn derive_content_ids_handles_stop_eos_and_mismatch() {
        let Some(tok) = qwen3_tokenizer() else {
            return;
        };
        // Exact decode: all generated tokens are content.
        let ids = tok.encode("The capital of France is Paris.");
        let text = tok.decode(&ids);
        assert_eq!(
            derive_content_ids(&tok, &ids, &text, "stop"),
            Some(ids.clone())
        );
        // Trailing EOS/EOT token(s) are dropped; prefix decode == text.
        let mut with_eos = ids.clone();
        with_eos.push(tok.eot_id);
        assert_eq!(
            derive_content_ids(&tok, &with_eos, &text, "stop"),
            Some(ids.clone())
        );
        let mut with_two = ids.clone();
        with_two.push(tok.eos_id);
        with_two.push(tok.eot_id);
        assert_eq!(
            derive_content_ids(&tok, &with_two, &text, "stop"),
            Some(ids.clone())
        );
        // Text mismatch (e.g. stop string truncated text inside token stream) ->
        // None rather than recording wrong ids.
        let with_words = tok.encode("The capital of France is Paris. Extra");
        assert_eq!(
            derive_content_ids(&tok, &with_words, &text, "stop"),
            None
        );
        assert_eq!(derive_content_ids(&tok, &ids, &text, "tool_calls"), None);
        assert_eq!(derive_content_ids(&tok, &ids, "", "stop"), None);
        assert_eq!(derive_content_ids(&tok, &[], "x", "stop"), None);
        // A trailing non-EOS token whose decoded text is non-empty is not
        // tail-dropped (a stop string matched inside a token): mismatch -> None.
        let mut mixed = ids.clone();
        let extra = tok.encode("X");
        if extra.len() == 1 && extra[0] != tok.eos_id && extra[0] != tok.eot_id {
            mixed.push(extra[0]);
            assert_eq!(derive_content_ids(&tok, &mixed, &text, "stop"), None);
        }
    }
}
