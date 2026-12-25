# Round 131 — assistant token-id history (library + wiring spec)

Status: **library landed and unit-tested; server wiring is root's step** (server.rs is
being rewritten by the parallel `serve-tools` agent; this agent respected the
single-writer rule). Files: `crates/inferdna2-tokenizer/src/lib.rs`
(`encode_with_overrides` + helpers + 4 tests), new
`crates/inferdna2-serve/src/history.rs` (6 tests), `serve/src/lib.rs`
(`pub mod history;`).

## API

Tokenizer (`inferdna2-tokenizer`, `Tokenizer`):

```rust
pub fn encode_with_overrides(&self, text: &str, overrides: &[(String, Vec<u32>)]) -> Vec<u32>
```
- Scans `text` left-to-right for non-empty sentinel substrings; earliest byte
  offset wins, ties prefer the longer sentinel then the earlier override entry.
  Empty sentinels ignored; empty `ids` delete the sentinel (emit nothing);
  unmatched entries ignored.
- Plain segments keep native special-token/BOS/SPM rules: GPT-2 BOS once at the
  start + text-derived double-BOS dedupe (an override at the very start never
  triggers it, even if its ids start with BOS); SPM carries
  `spm_add_bos`/`spm_add_space_prefix` state across segments (`prepend_next`
  true at text start and after specials, false after text/override ids).
- Empty overrides / no sentinel present in text => `encode(text)` exactly.
- Tests (in tokenizer): `encode_with_overrides_matches_encode_when_unused`,
  `..._splices_sentinels_and_handles_bos` (fake byte tokenizer, BOS on/off,
  empty ids, override-start), `..._priority_and_edges` (earlier vs longer,
  duplicate, adjacent, empty sentinel, sentinel-like ordinary text),
  `..._splices_real_qwen3_template` (real `models/Qwen3-0.6B-Q4_K_M.gguf`:
  render with sentinel, replace sentinel -> original; splicing native content
  ids reproduces `encode(original)` exactly). Tokenizer total **11 tests pass**.
- SPM path is not exercised by a live SPM model here (ERNIE GGUF not on disk);
  `encode_spm` was refactored to share `encode_spm_fragment` and
  `encode_with_overrides` mirrors its state. No behavior change for
  `encode(text)` (tokenizer suite + template tests pass).

Serve (`inferdna2-serve::history`):

```rust
pub const DEFAULT_CAP: usize = 64;       // INF_TOKEN_HISTORY (0 disables)
pub fn env_cap() -> usize;
pub fn arch_supported(arch: &str) -> bool; // qwen3*, qwen35*, qwen4exp, ernie4_5-moe

#[derive(Clone)] pub struct TokenHistory { .. }   // Arc<Mutex<HashMap+LRU>>
impl TokenHistory {
    pub fn new(cap: usize) -> Self;                     // enabled (cap>0)
    pub fn for_arch(cap: usize, arch: &str) -> Self;    // enabled = cap>0 && arch_supported
    pub fn from_env_for_arch(arch: &str) -> Self;       // cap from INF_TOKEN_HISTORY
    pub fn is_enabled(&self) -> bool;
    pub fn cap(&self) -> usize;
    pub fn len(&self) -> usize;  pub fn is_empty(&self) -> bool;  pub fn clear(&self);
    pub fn record(&self, content: &str, ids: &[u32]);    // ignores empty; LRU evicts oldest
    pub fn lookup(&self, content: &str) -> Option<Vec<u32>>; // refreshes LRU
    pub fn sanitize_messages(&self, msgs: &[ChatMessage])
        -> (Vec<ChatMessage>, Vec<(String, Vec<u32>)>);
}
impl Default for TokenHistory { .. } // disabled (unknown arch) — safe default

pub fn derive_content_ids(tok: &Tokenizer, tokens: &[u32], text: &str, finish_reason: &str)
    -> Option<Vec<u32>>;
```

- `sanitize_messages`: only assistant messages **strictly before the last
  `user` message**; `tool_calls` empty; `images == 0`; non-empty content with
  `content.trim() == content`; no `<think>`/`</think>` tags; exact content
  match in history. Replaces content with unique sentinel
  `\u{E000}DSHTOK{nonce}_{k}\u{E001}` (`k` = override order) and returns
  `(sentinel, ids)` overrides. Sentinels use a process-atomic nonce plus a
  collision loop verifying the sentinel does not occur in any message field
  (role/content/name/tool_call_id/tool-call id/kind/function name/arguments).
  Disabled/unsupported arch/no last user/no match => unchanged messages, no
  overrides. `think=true` history messages are skipped naturally via the tag
  check; Qwen3/4 continuation shapes ending in an assistant message are not
  rewritten (no user after them).
- `derive_content_ids`: `text`/`tokens` empty or `finish_reason=="tool_calls"`
  => None; `decode(tokens)==text` => all tokens; else drop 1..=3 trailing
  tokens while prefix decodes exactly to `text` and the dropped tail decodes
  empty or is all EOS/EOT ids => prefix; anything else => None (skip recording
  rather than record wrong ids; e.g. stop-string truncated output). Live qwen3
  test covers exact, +EOS, +2 EOS, mismatch, `tool_calls`, empty; one normal
  trailing non-EOS token token => None.
- History unit tests (6): LRU/cap/empty/rewrite, arch gating (qwen3/qwen3moe/
  qwen35/qwen35moe/qwen4exp/ernie4_5-moe on; muse-glimmer/inkling2/qwen2/
  qwen4 empty off), safe-subset rewriting (tool_calls/images/whitespace/think/
  after-last-user skipped; multiple matches distinct sentinels; disabled no-op),
  sentinel collision in user content and tool-call name, Qwen3 real-template
  sanitize+splice reproduces native prompt and a second case with differing
  generated ids shows the exact recorded ids are spliced contiguously,
  derive cases. **All 6 pass**; tokenizer 11 pass; serve suite currently green
  (59 other server tests also passed at the time of writing).

## Wiring in `crates/inferdna2-serve/src/server.rs` (root)

1. Imports: `use crate::history::{derive_content_ids, TokenHistory};`
2. `struct Shared { .. }`: add `history: Arc<TokenHistory>,`.
3. In `run_server`, before `let send = SendSession(sess);`:
   ```rust
   let history = Arc::new(TokenHistory::from_env_for_arch(&sess.cfg.arch));
   ```
   and add `history,` to the `Shared { .. }` literal. (`INF_TOKEN_HISTORY=0`
   disables; unsupported archs are disabled automatically.)
4. In `handle_chat`, after `msgs`/`images` are built and `think`/`effective_tools`
   are known, replace the render+encode block with:
   ```rust
   let (render_msgs, overrides) = if images.is_empty() {
       sh.history.sanitize_messages(&msgs)
   } else {
       (msgs.clone(), Vec::new())
   };
   let prompt = match sh.tok.render_chat_with_tools(&render_msgs, think, effective_tools) {
       Ok(text) => sh.tok.encode_with_overrides(&text, &overrides),
       Err(e) => return send_error(stream, 500, &format!("chat template: {e}")),
   };
   ```
   (images empty gate is optional conservatism; sentinel substitution would
   not touch image placeholders, but skipping keeps image requests unchanged.)
5. Record history only for plain chat where the assistant content is exactly
   the generated text: `!tools_on && !think && n == 1 && images.is_empty() &&
   params.stop_strings.is_empty()`. Keep a `let history_ok = ...;` before
   `submit`, then:
   - non-stream: inside the `for (i, mut r) in nonstream_results...` loop,
     before `std::mem::take(&mut r.text)` / after `parsed`:
     ```rust
     if history_ok {
         if let Some(ids) = derive_content_ids(&sh.tok, &r.tokens, &r.text, &r.finish_reason) {
             sh.history.record(&r.text, &ids);
         }
     }
     ```
     (`history_ok` already requires `n == 1`; `parse_tool_response` not needed.)
   - stream (no tools): in the `if let Some(r) = done { ... }` block before
     emitting chunks:
     ```rust
     if history_ok {
         if let Some(ids) = derive_content_ids(&sh.tok, &r.tokens, &r.text, &r.finish_reason) {
             sh.history.record(&r.text, &ids);
         }
     }
     ```
   - `handle_chat_tool_stream` (tools+stream): skip recording (tool-call
     markup/prose would need a different token mapping; tools off only).
   - `n > 1`: skip recording for now (multiple choices have distinct content;
     recording each would also work but is untested against choice ordering).
   - `/v1/completions`: not wired (assistant-turn history is chat-only;
     completions callers send raw prompts).
6. Suggested live check: Qwen4-35B multi-turn plain chat (non-think effort
   off), second request should show `cached_tokens` increase by roughly the
   first assistant content token count (e.g. previous 192 -> 192+content_toks)
   with identical output; Qwen3-0.6B sanity (may not extend past the
   assistant-header because the non-think generation scaffold `think...` is
   not part of history rendering — see caveat). Compare before/after
   `[serve] chat ... cached` log lines; verify second-turn prompt ids same as
   before when history disabled (`INF_TOKEN_HISTORY=0`).

## Expected `cached_tokens` gain / caveats (important, honest)

- The previous KV holds `P1 + C1_generated` (previous prompt incl. generation
  scaffold + generated content tokens). The next prompt is `history + new
  user`. Reuse extends through content only when the history rendering's
  assistant prefix equals the generation scaffold's tail.
- **Qwen4 (effort off):** generation prompt ends with
  `<|im_start|>assistant\n<think></think>`; history assistant renders that same
  prefix followed by content. With exact content ids, LCP extends past the
  previously cached header boundary through all of `C1`, so `cached_tokens`
  should grow by ~the number of generated content tokens and prefill skips
  them. This is the primary intended win (multi-turn Qwen4 chat/serve).
- **Qwen3 non-think:** generation prompt ends with the `think` scaffold
  (`<think>\n\n</think>\n\n`), while history renders `<|im_start|>assistant\n`
  + content; the LCP still ends at the assistant header, so token-id history
  does **not** extend `cached_tokens` there (harmless no-op; prefill suffix
  token count may differ by re-tokenization only). Qwen35 is template-dependent
  (verify live); ERNIE uses its own response wrapper (safe checks; verify if
  ERNIE is ever on disk again).
- Content with think tags / tools / images / stop strings / `n>1` is not
  recorded or sanitized; `INF_TOKEN_HISTORY=0` disables everything; unsupported
  archs disabled. `Default` is disabled; use `for_arch`/`from_env_for_arch`.
- Sentinels are per-call unique PUA strings verified absent from all message
  fields; static template text contains no `U+E000 DSHTOK... U+E001` strings.
  If a template/scaffold ever transformed assistant content (Muse `esc()`,
  Inkling format), the arch gate disables history.
- Multi-turn chain: each turn records its assistant content; older turns remain
  in the LRU; sanitize replaces each matching assistant history message with
  its own sentinel, and `encode_with_overrides` splices them all in order.

## Files / tests
- `crates/inferdna2-tokenizer/src/lib.rs` (+~360 lines incl. tests)
- `crates/inferdna2-serve/src/history.rs` (new, ~600 lines incl. tests)
- `crates/inferdna2-serve/src/lib.rs` (+1 `pub mod history;`)
- Logs: `scan_work/r131_hist_tok_test.log` (11 passed),
  `scan_work/r131_hist_serve_test.log` (6 passed, 59 filtered; tokenizer and
  history tests both green). No server.rs edits, no docs/commit.
