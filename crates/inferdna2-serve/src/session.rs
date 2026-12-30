//! Model session shared by the CLI (`run`, `chat`, `bench`, `calibrate`) and the
//! HTTP server (`serve`): opens the model (dense or MoE), builds the tokenizer and
//! chat template, applies YaRN/context/KV options and an optional calibrated expert
//! profile, and generates tokens with sampling and stop handling.

/// `serve` log lines go to stdout by default (matching `server.rs::srv_log!`);
/// `INF_SERVE_LOG_STDERR=1` restores stderr.
macro_rules! srv_log {
    ($($arg:tt)*) => {{
        if std::env::var_os("INF_SERVE_LOG_STDERR").is_some() {
            eprintln!($($arg)*);
        } else {
            println!($($arg)*);
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }};
}

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use inferdna2_engine::{
    Deepseek4Cpu, Dory2Backend, Dory2Cpu, Dory2Gpu, Engine, EngineOpts, FemtoCpu, KvFormat, MoeEngine, MoeOpts,
    MoeProfile, RopeScale, Runner,
    Sampler, SamplingParams, argmax, build_dist, prob_of, residual_dist, yarn_params, MuseCpu,
    Qwen35Cpu, Qwen35Engine, Qwen35MoeEngine, Qwen4Cpu, MuseDraft, DFLASH_TAP_ROW,
    SPEC_MAX_DRAFTS,
};

use inferdna2_gguf::{Gguf, GgufSet};
use inferdna2_model::ModelConfig;
use inferdna2_tokenizer::{ChatMessage, Tokenizer};
use inferdna2_vulkan::Vulkan;

use crate::json_grammar::{Constraint, JsonConstraint, JsonSchema, SchemaConstraint};

/// Maximum number of MTP-drafted tokens after the target's own next token
/// (verify block = 1 + this <= BATCH_MAX = 16 for dense qwen35).
const MTP_MAX_DRAFTS: usize = 15;

/// Speculative decoding mode for `Session::generate` (greedy generation only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecMode {
    /// No speculative decoding (default).
    Off,
    /// Prompt-lookup / n-gram self-speculation (no extra model; helps repeated text).
    Prompt,
    /// Draft model (`--draft`) proposes tokens; target verifies them in one batch.
    Draft,
    /// Use Draft when a draft model is given, otherwise Prompt.
    Auto,
    /// Native MTP head of the target model (dense qwen35 `blk.N.nextn.*`):
    /// target hidden state + token feed the MTP block which drafts the next
    /// tokens; greedy only for now.
    Mtp,
}

impl SpecMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Ok(SpecMode::Off),
            "prompt" | "ngram" | "lookup" => Ok(SpecMode::Prompt),
            "draft" | "simple" | "model" => Ok(SpecMode::Draft),
            "auto" | "on" | "1" => Ok(SpecMode::Auto),
            "mtp" | "nextn" | "native" => Ok(SpecMode::Mtp),
            other => Err(format!(
                "bad --spec '{other}' (expected off|prompt|draft|auto|mtp)"
            )),
        }
    }
}

/// Options for opening a model. Defaults mirror the CLI (`kv=q8`, MoE ctx 16384,
/// dense ctx 4096, expert cache 6144 MiB, auto-YaRN beyond native context,
/// auto-load `<model>.profile.json`).
#[derive(Clone, Debug)]
pub struct ModelConfigOpts {
    pub ctx: Option<u32>,
    pub kv: KvFormat,
    /// Dense prefill chunk size (tokens).
    pub chunk: u32,
    /// MoE grouped-prefill chunk size (tokens; 0 = token-by-token prefill).
    pub moe_chunk: u32,
    pub expert_cache_mib: u32,
    /// `None` = auto (on when ctx > native context); `Some(f)` forces factor `f`.
    pub yarn_factor: Option<f32>,
    pub yarn_orig_max: u32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_mscale: f32,
    pub no_yarn: bool,
    /// Advanced YaRN overrides (applied after `yarn_params`; for parity probes).
    pub yarn_low: Option<f32>,
    pub yarn_high: Option<f32>,
    pub yarn_attn_factor: Option<f32>,
    /// Expert profile: `None` = auto (`<model>.profile.json` if present),
    /// `Some("")` = disabled, `Some(path)` = explicit path.
    pub profile: Option<String>,
    /// Speculative decoding mode (round 24; default off).
    pub spec_mode: SpecMode,
    /// Draft model GGUF path for `--spec draft|auto` (must share the target tokenizer).
    pub draft_model: Option<String>,
    /// Qwen4 native MTP block GGUF path for `--spec mtp` (`blk.40`).
    pub mtp_model: Option<String>,
    /// Number of draft tokens proposed per speculative step (1..=8; default 4).
    pub spec_k: u32,
    /// Prompt-lookup n-gram length (default 3).
    pub spec_ngram: u32,
    /// CPU-share worker threads for missed MoE experts during decode (0 = off).
    pub cpu_share: u32,
    /// Dory 2.0 (`dory2`) loop count override (`--loops N`; `None` = fall back
    /// to `INF_DORY_LOOPS`, then the GGUF `dory2.num_loops` = 4).
    pub dory_loops: Option<u32>,
    /// Dory 2.0 (`dory2`) backend override (`--dory-gpu` / `--dory-cpu`;
    /// `None` = fall back to `INF_DORY_GPU`, default Vulkan).
    pub dory_gpu: Option<bool>,
    /// Muse-Glimmer: decoder layers whose projections/FFN (and LM head) run on
    /// Vulkan instead of the AVX2 CPU path. `None` = default (31 layers + GPU
    /// head when VRAM allows, greedy fallback otherwise; chosen because it
    /// matches CPU greedy ids on the short and 24-token checks); `Some(0)` =
    /// CPU-only; `Some(40)` requests max layers (faster, near-ties may flip).
    pub ngl: Option<u32>,
}

impl Default for ModelConfigOpts {
    fn default() -> Self {
        Self {
            ctx: None,
            kv: KvFormat::Q8,
            chunk: 128,
            moe_chunk: 512,
            expert_cache_mib: 6144,
            yarn_factor: None,
            yarn_orig_max: 32768,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_mscale: 1.0,
            no_yarn: false,
            yarn_low: None,
            yarn_high: None,
            yarn_attn_factor: None,
            profile: None,
            spec_mode: SpecMode::Off,
            draft_model: None,
            mtp_model: None,
            spec_k: 4,
            spec_ngram: 3,
            cpu_share: 0,
            dory_loops: None,
            dory_gpu: None,
            ngl: None,
        }
    }
}

/// Generation parameters (sampling + limits + stops).
#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_new: usize,
    pub sampling: SamplingParams,
    pub stop_strings: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub stop_on_eos: bool,
    /// Include per-generated-token log probabilities (`logprobs` request field).
    pub logprobs: bool,
    /// Number of top alternatives per token (0 = chosen token only, max 20).
    pub top_logprobs: usize,
    /// Also capture per-prompt-token logprobs (completions `echo:true` +
    /// `logprobs`, round 134). Prompt token 0 has no preceding context
    /// (`None`); prompt token `j >= 1` is
    /// `log_softmax(logits after token j-1)[prompt[j]]` with the same
    /// `top_logprobs` alternatives as a generated token. This forces a full
    /// prompt replay through `Runner::decode_token` (no prefix reuse, no
    /// snapshot restore/save) because batched prefill only exposes the final
    /// position's logits; see `Session::generate_with_prompt_logprobs`.
    pub prompt_logprobs: bool,
    /// Constrain generation to a JSON object (`response_format: json_object`).
    pub json_object: bool,
    /// Constrain generation to a value satisfying this schema
    /// (`response_format: json_schema`; round 129).
    pub json_schema: Option<Arc<JsonSchema>>,
    /// Additive logit bias `(token_id, bias)` (`logit_bias` request field);
    /// applied to raw logits before logprobs/JSON masking/sampling (baseline
    /// loop only; rejected with speculative decoding).
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_new: 128,
            sampling: SamplingParams::default(),
            stop_strings: Vec::new(),
            stop_token_ids: Vec::new(),
            stop_on_eos: true,
            logprobs: false,
            top_logprobs: 0,
            prompt_logprobs: false,
            json_object: false,
            json_schema: None,
            logit_bias: Vec::new(),
        }
    }
}

/// One generated token's log probability plus its top alternatives.
#[derive(Clone, Debug)]
pub struct TokenLogprob {
    pub token: u32,
    /// log-softmax of the raw model logits at this step.
    pub logprob: f32,
    /// Top `top_logprobs` alternatives, highest logprob first.
    pub top: Vec<(u32, f32)>,
}

/// Log-softmax over raw logits; returns `(logsumexp, top_n [(id, logprob)])`.
fn log_softmax_topk(logits: &[f32], top_n: usize) -> (f64, Vec<(u32, f32)>) {
    let mut mx = f32::NEG_INFINITY;
    for &v in logits {
        if v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return (0.0, Vec::new());
    }
    let mut sum = 0f64;
    for &v in logits {
        sum += ((v - mx) as f64).exp();
    }
    let lse = mx as f64 + sum.ln();
    let n = top_n.min(logits.len());
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(n);
    if n > 0 {
        for (i, &v) in logits.iter().enumerate() {
            if top.len() < n || v > top[top.len() - 1].0 {
                let pos = top.partition_point(|&(tv, _)| tv >= v);
                top.insert(pos, (v, i as u32));
                if top.len() > n {
                    top.pop();
                }
            }
        }
    }
    let top = top
        .into_iter()
        .map(|(v, i)| (i, (v as f64 - lse) as f32))
        .collect();
    (lse, top)
}

/// Logprob entry for the prompt token `token` given the raw logits after the
/// preceding prompt token: log-softmax over `logits` plus the `top_n` highest
/// alternatives (same construction as a generated-token entry in the baseline
/// loop). Prompt token 0 never calls this (it has no preceding context; its
/// entry is `None`).
fn prompt_token_logprob(logits: &[f32], token: u32, top_n: usize) -> TokenLogprob {
    let (lse, top) = log_softmax_topk(logits, top_n);
    let v = logits
        .get(token as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    TokenLogprob {
        token,
        logprob: (v as f64 - lse) as f32,
        top,
    }
}

/// Additive `logit_bias`: add each `(token_id, bias)` to the raw logits in
/// place. Unknown token ids are ignored (validated at the API boundary).
pub fn apply_logit_bias(logits: &mut [f32], bias: &[(u32, f32)]) {
    for &(id, b) in bias {
        if let Some(v) = logits.get_mut(id as usize) {
            *v += b;
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenResult {
    pub tokens: Vec<u32>,
    pub text: String,
    /// Full prompt length in tokens.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the cached KV prefix (not re-prefilled).
    pub cached_tokens: usize,
    /// Prompt tokens actually processed by prefill this call.
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish_reason: String,
    /// Speculative decoding: draft tokens proposed (0 when spec is off).
    pub spec_drafted: usize,
    /// Speculative decoding: draft tokens accepted by target greedy verification.
    pub spec_accepted: usize,
    /// Per-generated-token logprobs (`logprobs: true`); empty otherwise.
    pub logprobs: Vec<TokenLogprob>,
    /// Per-prompt-token logprobs when `GenParams::prompt_logprobs` is set:
    /// one entry per prompt token, `None` for prompt token 0 (no preceding
    /// context) and `Some` for tokens `1..`; empty otherwise. The `token`
    /// field of each `Some` entry is the prompt token being scored.
    pub prompt_logprobs: Vec<Option<TokenLogprob>>,
}

/// Length of the longest common prefix of two token sequences.
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Positions (token counts) right after each ChatML assistant header
/// `<|im_start|>assistant\n` in `prompt`. These are the natural reuse points
/// for multi-turn chat: assistant history is rendered without the generation
/// scaffold (`thinking\n\n` etc.), so the LCP with the previous KV usually ends
/// at the last assistant header; a snapshot there lets the next turn restore
/// and prefill only the new content.
fn assistant_header_ends(tok: &Tokenizer, prompt: &[u32], arch: &str) -> Vec<usize> {
    let markers: &[&str] = if matches!(arch, "muse-glimmer" | "muse_glimmer") {
        &["<|start|>assistant"]
    } else {
        &["<|im_start|>assistant\n"]
    };
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for marker in markers {
        let mut seq = tok.encode(marker);
        // GPT-2 tokenizers with add_bos_token prepend BOS; strip it so the
        // marker can match inside the prompt.
        if seq.len() > 1 && Some(seq[0]) == tok.bos_id {
            seq.remove(0);
        }
        if seq.len() >= 2 {
            seqs.push(seq);
        }
    }
    let mut out = Vec::new();
    for seq in &seqs {
        let mut i = 0;
        while i + seq.len() <= prompt.len() {
            if prompt[i..i + seq.len()] == seq[..] {
                out.push(i + seq.len());
                i += seq.len();
            } else {
                i += 1;
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

/// Pick up to `m` entries spread evenly across `vals` (sorted). With a single
/// slot, headers keep the latest boundary while periodic points keep the middle.
fn pick_spread(vals: &[usize], m: usize, prefer_last: bool) -> Vec<usize> {
    if m == 0 || vals.is_empty() {
        return Vec::new();
    }
    if vals.len() <= m {
        return vals.to_vec();
    }
    if m == 1 {
        return vec![if prefer_last {
            vals[vals.len() - 1]
        } else {
            vals[vals.len() / 2]
        }];
    }
    (0..m)
        .map(|i| vals[i * (vals.len() - 1) / (m - 1)])
        .collect()
}

/// Choose which prefix-snapshot points to capture during a suffix prefill.
/// Assistant-header boundaries are prioritized (multi-turn chat reuse); the
/// remaining slots are filled with periodic points spread over the suffix so
/// arbitrary prompt branches can resume from the closest earlier snapshot.
fn select_snapshot_points(headers: &[usize], periodic: &[usize], keep: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if headers.len() >= keep {
        out.extend(pick_spread(headers, keep, true));
    } else {
        out.extend_from_slice(headers);
        let slots = keep - headers.len();
        out.extend(pick_spread(periodic, slots, false));
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Visible text with trailing U+FFFD replacement characters held back: byte-level
/// BPE decoding of a multi-byte character split across tokens yields a trailing
/// `ï¿½` until the next token completes it. Holding it back makes streamed output
/// clean; a genuinely trailing U+FFFD is simply not streamed.
pub fn stream_visible(visible: &str) -> &str {
    let mut s = visible;
    while let Some(stripped) = s.strip_suffix('\u{FFFD}') {
        s = stripped;
    }
    s
}

/// Text to append when the visible decoded text changes from `prev` to `cur`.
/// Byte-level BPE can decode an incomplete UTF-8 sequence as U+FFFD and then
/// replace it when the next token completes the character, so `cur` is not always
/// an extension of `prev`; fall back to the suffix after their common char-boundary
/// prefix in that case.
pub fn stream_delta(prev: &str, cur: &str) -> String {
    if cur.starts_with(prev) {
        return cur[prev.len()..].to_string();
    }
    let pb = prev.as_bytes();
    let cb = cur.as_bytes();
    let mut n = 0usize;
    while n < pb.len() && n < cb.len() && pb[n] == cb[n] {
        n += 1;
    }
    while n > 0 && !cur.is_char_boundary(n) {
        n -= 1;
    }
    if n == 0 {
        cur.to_string()
    } else {
        cur[n..].to_string()
    }
}

/// Earliest byte offset at which any non-empty stop string occurs in `text`.
pub fn earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(p) = text.find(s.as_str()) {
            best = Some(best.map(|b| b.min(p)).unwrap_or(p));
        }
    }
    best
}

enum EmitResult {
    Continue,
    Stop,
}

/// Emit one candidate token exactly like the baseline greedy loop: stop on EOS /
/// configured stop ids without emitting; otherwise push to history/generated,
/// decode text, apply stop strings and call `on_token` with the token's
/// [`TokenLogprob`] (baseline loop only; speculative paths pass `None`).
fn emit_candidate(
    tok: u32,
    params: &GenParams,
    tokz: &Tokenizer,
    history: &mut Vec<u32>,
    generated: &mut Vec<u32>,
    text: &mut String,
    logprob: Option<&TokenLogprob>,
    on_token: &mut dyn FnMut(u32, &str, Option<&TokenLogprob>),
) -> EmitResult {
    if params.stop_on_eos && (tok == tokz.eos_id || tok == tokz.eot_id) {
        return EmitResult::Stop;
    }
    if params.stop_token_ids.contains(&tok) {
        return EmitResult::Stop;
    }
    history.push(tok);
    generated.push(tok);
    *text = tokz.decode(generated);
    let mut visible_end = text.len();
    let mut stopped = false;
    if !params.stop_strings.is_empty() {
        if let Some(p) = earliest_stop(text, &params.stop_strings) {
            visible_end = p;
            stopped = true;
        }
    }
    let visible = text[..visible_end].to_string();
    on_token(tok, &visible, logprob);
    if stopped {
        *text = visible;
        EmitResult::Stop
    } else {
        EmitResult::Continue
    }
}

/// Prompt-lookup / n-gram drafter: find the most recent earlier occurrence of the
/// last `ngram` history tokens and copy up to `k` tokens that followed it.
pub fn prompt_lookup_draft(history: &[u32], ngram: usize, k: usize) -> Vec<u32> {
    let n = history.len();
    if k == 0 || ngram == 0 || n <= ngram {
        return Vec::new();
    }
    let needle = &history[n - ngram..];
    // Need at least one continuation token after the matched n-gram, and the
    // match must start strictly before the current suffix.
    let mut found = None;
    for pos in (0..n - ngram).rev() {
        if &history[pos..pos + ngram] == needle {
            if pos + ngram < n {
                found = Some(pos);
                break;
            }
        }
    }
    let Some(pos) = found else {
        return Vec::new();
    };
    let src = pos + ngram;
    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        if src + j >= n {
            break;
        }
        out.push(history[src + j]);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapKind {
    /// Snapshot after generation: `tokens = kv_tokens`, `logits` = next-token
    /// distribution after the last KV token.
    End = 0,
    /// Snapshot right after prefill: `tokens = prompt`, `logits` = prompt logits.
    Prefill = 1,
    /// Assistant-header / periodic checkpoint: `tokens = prompt[..pos]`, no logits.
    Boundary = 2,
}

struct StateSnapshot {
    pos: u32,
    data: Vec<u8>,
    logits: Vec<f32>,
    /// Token prefix `0..pos` this snapshot restores. Self-keyed so snapshots
    /// from different conversation tracks can be matched against a new prompt
    /// and retained side by side.
    tokens: Vec<u32>,
    kind: SnapKind,
    /// Monotonic LRU stamp (higher = more recently used/saved).
    last_used: u64,
    /// Persisted file backing this snapshot (only set with `INF_SNAP_DIR` and
    /// for prefill/end kinds; boundary checkpoints stay RAM-only).
    file: Option<PathBuf>,
}

const SNAP_FILE_MAGIC: &[u8; 8] = b"INFSNP01";

fn snap_dir_from_env() -> Option<PathBuf> {
    let raw = std::env::var_os("INF_SNAP_DIR")?;
    if raw.is_empty() {
        return None;
    }
    let dir = PathBuf::from(raw);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        srv_log!("[snap] INF_SNAP_DIR {dir:?}: {e}");
        return None;
    }
    Some(dir)
}

/// Stable identity for persisted snapshots: canonical model path when possible.
fn snap_model_key(model: &str) -> String {
    std::fs::canonicalize(model)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| model.to_string())
}

fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn snap_file_name(
    model_key: &str,
    arch: &str,
    ctx: u32,
    kind: SnapKind,
    tokens: &[u32],
) -> String {
    let mut h = 0xcbf29ce484222325u64;
    h = fnv_mix(h, model_key.as_bytes());
    h = fnv_mix(h, &[0]);
    h = fnv_mix(h, arch.as_bytes());
    h = fnv_mix(h, &[0]);
    h = fnv_mix(h, &ctx.to_le_bytes());
    h = fnv_mix(h, &[kind as u8]);
    h = fnv_mix(h, &(tokens.len() as u32).to_le_bytes());
    for t in tokens {
        h = fnv_mix(h, &t.to_le_bytes());
    }
    format!("snap-{h:016x}.bin")
}

fn rd_bytes<'a>(b: &'a [u8], p: &mut usize, n: usize) -> Option<&'a [u8]> {
    let end = p.checked_add(n)?;
    if end > b.len() {
        return None;
    }
    let s = &b[*p..end];
    *p = end;
    Some(s)
}

fn rd_u32(b: &[u8], p: &mut usize) -> Option<u32> {
    Some(u32::from_le_bytes(rd_bytes(b, p, 4)?.try_into().ok()?))
}

fn rd_u64(b: &[u8], p: &mut usize) -> Option<u64> {
    Some(u64::from_le_bytes(rd_bytes(b, p, 8)?.try_into().ok()?))
}

/// Persisted snapshot file layout: magic | model key | arch | ctx | kind | pos
/// | tokens | logits (f32 LE) | data. Logits are persisted so a full-reuse
/// restore (`pos == prompt.len()`) works after a restart.
fn encode_snapshot_file(
    snap: &StateSnapshot,
    model_key: &str,
    arch: &str,
    ctx: u32,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + snap.tokens.len() * 4 + snap.logits.len() * 4 + snap.data.len());
    out.extend_from_slice(SNAP_FILE_MAGIC);
    for s in [model_key, arch] {
        let b = s.as_bytes();
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    out.extend_from_slice(&ctx.to_le_bytes());
    out.push(match snap.kind {
        SnapKind::End => 0,
        SnapKind::Prefill => 1,
        SnapKind::Boundary => 2,
    });
    out.extend_from_slice(&snap.pos.to_le_bytes());
    out.extend_from_slice(&(snap.tokens.len() as u32).to_le_bytes());
    for t in &snap.tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(&(snap.logits.len() as u32).to_le_bytes());
    for &v in &snap.logits {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(snap.data.len() as u64).to_le_bytes());
    out.extend_from_slice(&snap.data);
    out
}

fn decode_snapshot_file(
    bytes: &[u8],
    model_key: &str,
    arch: &str,
    ctx: u32,
) -> Option<StateSnapshot> {
    let mut p = 0usize;
    if rd_bytes(bytes, &mut p, 8)? != SNAP_FILE_MAGIC {
        return None;
    }
    let mut rd_str = |p: &mut usize| -> Option<String> {
        let n = rd_u32(bytes, p)? as usize;
        let b = rd_bytes(bytes, p, n)?;
        std::str::from_utf8(b).ok().map(|s| s.to_string())
    };
    let m = rd_str(&mut p)?;
    if m != model_key {
        return None;
    }
    let a = rd_str(&mut p)?;
    if a != arch {
        return None;
    }
    if rd_u32(bytes, &mut p)? != ctx {
        return None;
    }
    let kind = match rd_bytes(bytes, &mut p, 1)?[0] {
        0 => SnapKind::End,
        1 => SnapKind::Prefill,
        2 => SnapKind::Boundary,
        _ => return None,
    };
    let pos = rd_u32(bytes, &mut p)?;
    let nt = rd_u32(bytes, &mut p)? as usize;
    if nt != pos as usize || nt > 1_000_000 {
        return None;
    }
    let mut tokens = Vec::with_capacity(nt);
    for _ in 0..nt {
        tokens.push(rd_u32(bytes, &mut p)?);
    }
    let nl = rd_u32(bytes, &mut p)? as usize;
    if nl > 4_000_000 {
        return None;
    }
    let mut logits = Vec::with_capacity(nl);
    for _ in 0..nl {
        logits.push(f32::from_le_bytes(rd_bytes(bytes, &mut p, 4)?.try_into().ok()?));
    }
    let nd = rd_u64(bytes, &mut p)? as usize;
    let data = rd_bytes(bytes, &mut p, nd)?.to_vec();
    if p != bytes.len() {
        return None;
    }
    Some(StateSnapshot {
        pos,
        data,
        logits,
        tokens,
        kind,
        last_used: 0,
        file: None,
    })
}
fn snap_budget_bytes() -> usize {
    env_usize("INF_SNAP_CACHE_MIB", 2048).max(1).saturating_mul(1024 * 1024)
}

fn snap_max_entries() -> usize {
    env_usize("INF_SNAP_MAX", 48).clamp(2, 1024)
}

/// Stateful engines whose `set_pos` cannot rewind recurrent state must replay
/// the prompt from position 0 unless full-state snapshots are available.
fn engine_requires_full_prefix_replay(arch: &str, supports_snapshot: bool) -> bool {
    matches!(arch, "inkling2_loop" | "inkling2" | "qwen4exp" | "dory2" | "deepseek4")
        && !supports_snapshot
}

/// Candidate snapshots for `prompt`, best first: longest matching token prefix,
/// ties prefer End > Prefill > Boundary and newer use. Snapshots at
/// `prompt.len()` must carry logits (prefill/end do; boundary ones do not).
/// When `draft_prefix` is set (a draft model is attached), only snapshots that
/// are prefixes of the live KV sequence are eligible so the draft KV can be
/// rewound with `set_pos(reuse)`.
fn snapshot_candidates(
    snaps: &[StateSnapshot],
    prompt: &[u32],
    draft_prefix: Option<&[u32]>,
) -> Vec<usize> {
    let mut v: Vec<usize> = snaps
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let p = s.pos as usize;
            if p == 0 || p > prompt.len() || s.tokens.len() != p {
                return None;
            }
            if !prompt.starts_with(&s.tokens) {
                return None;
            }
            if let Some(cur) = draft_prefix {
                if p > cur.len() || cur[..p] != s.tokens[..] {
                    return None;
                }
            }
            if p == prompt.len() && s.logits.is_empty() {
                return None;
            }
            Some(i)
        })
        .collect();
    v.sort_by_key(|&i| {
        let s = &snaps[i];
        (std::cmp::Reverse(s.pos), s.kind as u8, std::cmp::Reverse(s.last_used))
    });
    v
}

/// Drop least-recently-used snapshots until the pool fits the entry and byte
/// budgets; always keep at least one snapshot even if it alone exceeds budget.
fn prune_snapshots(
    snaps: &mut Vec<StateSnapshot>,
    max_entries: usize,
    budget_bytes: usize,
) -> Vec<StateSnapshot> {
    let mut removed = Vec::new();
    loop {
        let total: usize = snaps.iter().map(|s| s.data.len()).sum();
        if snaps.len() <= max_entries && (total <= budget_bytes || snaps.len() <= 1) {
            break;
        }
        let victim = snaps
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| (s.last_used, s.kind as u8, s.pos))
            .map(|(i, _)| i);
        match victim {
            Some(i) => {
                removed.push(snaps.remove(i));
            }
            None => break,
        }
    }
    removed
}

/// Public diagnostic view of one retained snapshot slot (`/slots`).
#[derive(Clone, Debug)]
pub struct SnapshotSlot {
    pub pos: u32,
    pub tokens: usize,
    pub bytes: usize,
    pub kind: &'static str,
    pub last_used: u64,
}

pub struct Session {
    pub model: String,
    pub runner: Runner<'static>,
    pub cfg: ModelConfig,
    pub tok: Arc<Tokenizer>,
    /// Cached raw bytes per token id for JSON grammar masking (built on the
    /// first `response_format: json_object` request; round 123).
    json_token_bytes: Option<Arc<Vec<Vec<u8>>>>,
    pub kv: KvFormat,
    pub ctx: u32,
    pub yarn: RopeScale,
    pub profile_loaded: Option<String>,
    /// Exact token sequence currently valid in the KV cache (positions
    /// `0..kv_tokens.len()`). Used for prompt-prefix reuse across calls: a new
    /// prompt resumes from its longest common prefix with this sequence.
    kv_tokens: Vec<u32>,
    /// Multi-track full-state snapshot cache for hybrid / snapshot-capable
    /// engines (qwen4 / qwen35 / qwen35moe / femto). Each entry is self-keyed by
    /// its token prefix, so snapshots from several conversations/workspaces can
    /// coexist: a new prompt restores the longest matching snapshot from any
    /// track, and previously seen tracks stay warm for a switch back. Bounded
    /// by `INF_SNAP_CACHE_MIB` (default 2048) and `INF_SNAP_MAX` (default 48)
    /// with LRU eviction.
    snapshots: Vec<StateSnapshot>,
    snap_clock: u64,
    /// Optional persistence directory (`INF_SNAP_DIR`): prefill/end snapshots
    /// are written here and reloaded at startup across process restarts.
    snap_dir: Option<PathBuf>,
    /// Canonical model identity recorded in persisted snapshot files.
    snap_model_key: String,
    /// Optional dense draft model for speculative decoding (kept KV-synced with
    /// the target in every generate call).
    draft: Option<Runner<'static>>,
    /// Muse-Glimmer DFlash2 draft runtime (`--spec draft --draft dflash.gguf`).
    muse_draft: Option<MuseDraft>,
    spec_mode: SpecMode,
    spec_k: u32,
    /// Adaptive draft length (starts at `spec_k`, grows on full acceptance up
    /// to `SPEC_MAX_DRAFTS`, shrinks to accepted+1 on a rejection).
    spec_k_cur: u32,
    spec_ngram: u32,
}

/// Wrapper allowing a Session to be moved to the server worker thread. The engine
/// holds raw host pointers into its own mapped buffers and is only ever used from
/// one thread at a time; the leaked `Vulkan` handle is `'static`.
pub struct SendSession(pub Session);
unsafe impl Send for SendSession {}

impl Session {
    /// Qwen4-35B-A3B (`qwen4exp`, split GGUF): the engine opens the shard set
    /// itself; host mHC/GDN/QSA/PLE state + Vulkan dense/MoE/head projections.
    /// Stateful GDN/QSA means no prompt-prefix reuse (full replay per call),
    /// and speculative decoding is not wired yet.
    fn open_qwen4(
        model: &str,
        o: &ModelConfigOpts,
        tok: Arc<Tokenizer>,
        cfg: ModelConfig,
    ) -> Result<Self, String> {
        if !matches!(o.spec_mode, SpecMode::Off | SpecMode::Auto | SpecMode::Mtp) {
            return Err(
                "qwen4exp supports --spec off, auto, or mtp (opt-in --mtp <path>)"
                    .into(),
            );
        }
        let native_ctx = cfg.context_length.max(1);
        let ctx = o.ctx.unwrap_or(16384).max(1).min(native_ctx);
        #[cfg(feature = "qwen4-mtp")]
        if matches!(o.spec_mode, SpecMode::Mtp) {
            if let Some(path) = o.mtp_model.as_deref() {
                // Qwen4Gpu::open reads INF_QWEN4_MTP to size/load the GPU
                // draft head before the host engine is constructed.
                unsafe { std::env::set_var("INF_QWEN4_MTP", path) };
            }
        }
        let mut eng = Qwen4Cpu::open_with_ctx(model, ctx as usize)?;
        eng.set_max_ctx(ctx as usize);
        #[cfg(feature = "qwen4-mtp")]
        if matches!(o.spec_mode, SpecMode::Mtp) {
            let path = o
                .mtp_model
                .as_deref()
                .ok_or("--spec mtp requires --mtp <mtp.gguf> for qwen4exp")?;
            eng.enable_mtp(path)?;
        }
        #[cfg(not(feature = "qwen4-mtp"))]
        if matches!(o.spec_mode, SpecMode::Mtp) {
            return Err("--spec mtp for qwen4exp requires the qwen4-mtp feature".into());
        }
        srv_log!(
            "[inferdna2] qwen4exp {} backend; ctx={} (stateful GDN/QSA; prefix snapshots when GPU MoE+QSA active, else full replay)",
            if eng.gpu_enabled() {
                "GPU dense+MoE+head"
            } else {
                "CPU reference"
            },
            ctx
        );
        let spec_k = o.spec_k.max(1).min(SPEC_MAX_DRAFTS as u32);
        let mut s = Self {
            model: model.to_string(),
            runner: Runner::Qwen4(eng),
            cfg,
            tok,
            kv: KvFormat::F16,
            ctx,
            yarn: RopeScale::default(),
            profile_loaded: None,
            kv_tokens: Vec::new(),
            snapshots: Vec::new(),
            snap_clock: 0,
            snap_dir: snap_dir_from_env(),
            snap_model_key: snap_model_key(model),
            draft: None,
            muse_draft: None,
            spec_mode: if matches!(o.spec_mode, SpecMode::Mtp) {
                SpecMode::Mtp
            } else {
                SpecMode::Off
            },
            spec_k,
            spec_k_cur: spec_k,
            spec_ngram: o.spec_ngram.max(1),
            json_token_bytes: None,
        };
        s.load_persisted_snapshots();
        Ok(s)
    }

    /// Inkling-2-Looped (`inkling2_loop`, femto-mini-1.0_26B): CPU reference
    /// with per-slot K/V + short-conv state and full-state snapshots for
    /// prompt-prefix reuse (capped at 256 tokens; longer prompts replay).
    fn open_femto(
        model: &str,
        o: &ModelConfigOpts,
        tok: Arc<Tokenizer>,
        cfg: ModelConfig,
        g: Gguf,
    ) -> Result<Self, String> {
        if !matches!(o.spec_mode, SpecMode::Off | SpecMode::Auto) {
            return Err(
                "inkling2_loop supports --spec off only (speculative decoding is not wired for the CPU reference)"
                    .into(),
            );
        }
        let native_ctx = cfg.context_length.max(1);
        let ctx = o.ctx.unwrap_or(4096).max(1).min(native_ctx);
        // Round 133: GPU forward is the CLI/serve default for inkling2_loop
        // (`INF_FEMTO_GPU=0` / CLI `--femto-cpu` selects the CPU reference);
        // GPU init/allocation failures fall back to CPU inside open_default_gpu.
        let eng = FemtoCpu::open_default_gpu(g, ctx as usize)?;
        let nthreads = eng.nthreads();
        if eng.gpu_enabled() {
            srv_log!(
                "[inferdna2] inkling2_loop GPU forward (f32 glue; 48 cache slots; {} threads); ctx={} (SWA 1024); snapshots disabled (replay); sample 200006 is EOS",
                nthreads, ctx
            );
        } else {
            srv_log!(
                "[inferdna2] inkling2_loop CPU reference (f32; 48 cache slots; {} threads); ctx={} (SWA 1024); sample 200006 is EOS",
                nthreads, ctx
            );
        }
        let spec_k = o.spec_k.max(1).min(SPEC_MAX_DRAFTS as u32);
        let mut s = Self {
            model: model.to_string(),
            runner: Runner::FemtoCpu(eng),
            cfg,
            tok,
            kv: KvFormat::F16,
            ctx,
            yarn: RopeScale::default(),
            profile_loaded: None,
            kv_tokens: Vec::new(),
            snapshots: Vec::new(),
            snap_clock: 0,
            snap_dir: snap_dir_from_env(),
            snap_model_key: snap_model_key(model),
            draft: None,
            muse_draft: None,
            spec_mode: SpecMode::Off,
            spec_k,
            spec_k_cur: spec_k,
            spec_ngram: o.spec_ngram.max(1),
            json_token_bytes: None,
        };
        s.load_persisted_snapshots();
        Ok(s)
    }

    /// Dory 2.0 4B (`dory2`): looped-depth hybrid. Vulkan engine by default
    /// (single-token steps; f16 KV; GDP/conv state), CPU f32 reference with
    /// `--dory-cpu` / `INF_DORY_GPU=0`. `--loops N` (preferred) overrides
    /// `INF_DORY_LOOPS`; `--dory-gpu`/`--dory-cpu` override `INF_DORY_GPU`.
    /// The Vulkan engine saves/restores full state (used KV rows for every
    /// slot, GDP delta state and conv history) for Session prompt-prefix reuse
    /// and periodic/header checkpoints; the CPU reference replays from 0.
    /// No speculation/draft support.
    fn open_dory2(
        model: &str,
        o: &ModelConfigOpts,
        tok: Arc<Tokenizer>,
        cfg: ModelConfig,
    ) -> Result<Self, String> {
        if !matches!(o.spec_mode, SpecMode::Off | SpecMode::Auto) || o.draft_model.is_some() {
            return Err(
                "dory2 supports --spec off only (no draft/MTP/prompt-lookup speculation yet)".into(),
            );
        }
        let native_ctx = cfg.context_length.max(1);
        let ctx = o.ctx.unwrap_or(4096).max(1).min(native_ctx);
        let loops: u32 = o.dory_loops.unwrap_or_else(|| {
            std::env::var("INF_DORY_LOOPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        });
        let kv_mode = std::env::var("INF_DORY_KV_MODE")
            .ok()
            .filter(|s| !s.is_empty());
        let gpu = o.dory_gpu.unwrap_or_else(|| {
            std::env::var("INF_DORY_GPU")
                .map(|v| v != "0")
                .unwrap_or(true)
        });
        let runner = if gpu {
            let eng = Dory2Gpu::load(model, loops, kv_mode.as_deref(), ctx as usize)?;
            srv_log!(
                "[inferdna2] dory2 Vulkan engine: {} physical layers ({} virtual at L={}), kv_mode={}, {} KV slots, {} GDP states, max_ctx {}; chat/serve session (f16 KV; replay, no snapshots/spec)",
                eng.config().n_layers,
                eng.virtual_layers(),
                eng.loop_count(),
                eng.kv_cache_mode(),
                eng.n_kv_slots(),
                eng.n_gdp_states(),
                eng.max_ctx()
            );
            Runner::Dory2(Dory2Backend::Gpu(eng))
        } else {
            let mut eng = Dory2Cpu::load_with(model, loops, kv_mode.as_deref())?;
            eng.reserve_ctx(ctx as usize);
            srv_log!(
                "[inferdna2] dory2 CPU f32 reference: {} loops, kv_mode={}, ctx {}; slow oracle path",
                eng.loop_count(),
                eng.kv_cache_mode(),
                ctx
            );
            Runner::Dory2(Dory2Backend::Cpu {
                eng,
                cfg: cfg.clone(),
                max_ctx: ctx,
            })
        };
        let spec_k = 1u32;
        let mut s = Self {
            model: model.to_string(),
            runner,
            cfg,
            tok,
            kv: KvFormat::F16,
            ctx,
            yarn: RopeScale::default(),
            profile_loaded: None,
            kv_tokens: Vec::new(),
            snapshots: Vec::new(),
            snap_clock: 0,
            snap_dir: snap_dir_from_env(),
            snap_model_key: snap_model_key(model),
            draft: None,
            muse_draft: None,
            spec_mode: SpecMode::Off,
            spec_k,
            spec_k_cur: spec_k,
            spec_ngram: o.spec_ngram.max(1),
            json_token_bytes: None,
        };
        s.load_persisted_snapshots();
        Ok(s)
    }

    /// DeepSeek-V4-Flash (`deepseek4`, split GGUF): CPU f32 reference over
    /// mmap'd quantized weights (mHC + absorbed MLA + top-6 MoE). No Vulkan
    /// device, no state snapshots, no speculative decoding.
    fn open_deepseek4(
        model: &str,
        o: &ModelConfigOpts,
        tok: Arc<Tokenizer>,
        cfg: ModelConfig,
    ) -> Result<Self, String> {
        if !matches!(o.spec_mode, SpecMode::Off | SpecMode::Auto) {
            return Err("deepseek4 CPU supports --spec off only".into());
        }
        let native_ctx = cfg.context_length.max(1);
        let ctx = o.ctx.unwrap_or(4096).max(1).min(native_ctx);
        let eng = Deepseek4Cpu::open(model, ctx as usize)?;
        srv_log!(
            "[inferdna2] deepseek4 CPU reference (mmap weights, on-demand row dequant); ctx={}; no snapshots/spec",
            ctx
        );
        let mut s = Self {
            model: model.to_string(),
            runner: Runner::Deepseek4Cpu(eng),
            cfg,
            tok,
            kv: KvFormat::F16,
            ctx,
            yarn: RopeScale::default(),
            profile_loaded: None,
            kv_tokens: Vec::new(),
            snapshots: Vec::new(),
            snap_clock: 0,
            snap_dir: snap_dir_from_env(),
            snap_model_key: snap_model_key(model),
            draft: None,
            muse_draft: None,
            spec_mode: SpecMode::Off,
            spec_k: 1,
            spec_k_cur: 1,
            spec_ngram: o.spec_ngram.max(1),
            json_token_bytes: None,
        };
        s.load_persisted_snapshots();
        Ok(s)
    }

    pub fn open(model: &str, o: &ModelConfigOpts) -> Result<Self, String> {
        let g = Gguf::open(model)?;
        let tok = Arc::new(Tokenizer::from_gguf(&g)?);
        let cfg0 = ModelConfig::from_gguf(&g)?;
        if cfg0.arch == "qwen4exp" {
            return Self::open_qwen4(model, o, tok, cfg0);
        }
        if cfg0.arch == "deepseek4" {
            return Self::open_deepseek4(model, o, tok, cfg0);
        }
        if cfg0.arch == "inkling2_loop" || cfg0.arch == "inkling2" {
            return Self::open_femto(model, o, tok, cfg0, g);
        }
        if cfg0.arch == "dory2" {
            return Self::open_dory2(model, o, tok, cfg0);
        }
        let vk: &'static Vulkan = Box::leak(Box::new(Vulkan::new()?));
        let is_qwen35 = cfg0.arch == "qwen35" || cfg0.arch == "qwen35moe";
        let is_muse = cfg0.arch == "muse-glimmer" || cfg0.arch == "muse_glimmer";
        if is_muse {
            // Muse supports prompt-lookup speculation and DFlash2 draft
            // speculation (`--draft dflash.gguf`); MTP is not available.
            let ok = match o.spec_mode {
                SpecMode::Off | SpecMode::Prompt => true,
                SpecMode::Auto => true,
                SpecMode::Draft => o.draft_model.is_some(),
                _ => false,
            };
            if !ok {
                return Err(
                    "muse-glimmer CPU supports --spec prompt (greedy) or --spec draft --draft <dflash.gguf> (greedy); no MTP"
                        .into(),
                );
            }
        }
        if cfg0.arch == "qwen35moe"
            && !matches!(o.spec_mode, SpecMode::Off | SpecMode::Mtp)
        {
            return Err(
                "speculative decoding for qwen35moe supports only --spec mtp (greedy)".into(),
            );
        }
        if cfg0.arch == "qwen35" {
            let q35_draft_unsupported = matches!(o.spec_mode, SpecMode::Draft)
                || (matches!(o.spec_mode, SpecMode::Auto) && o.draft_model.is_some());
            if q35_draft_unsupported {
                return Err(
                    "draft-model speculation is not supported for qwen35 (use --spec prompt or --spec mtp)"
                        .into(),
                );
            }
        }
        if o.spec_mode == SpecMode::Mtp && cfg0.arch != "qwen35" && cfg0.arch != "qwen35moe" {
            return Err(
                "--spec mtp requires a qwen35/qwen35moe model with an MTP block (blk.N.nextn.*)"
                    .into(),
            );
        }
        let is_moe = cfg0.is_moe;
        let ctx = o
            .ctx
            .unwrap_or(if is_moe { 16384 } else { 4096 })
            .max(1);
        let native_ctx = cfg0.context_length.max(1);
        let yarn: RopeScale = if o.no_yarn {
            RopeScale::default()
        } else if let Some(f) = o.yarn_factor {
            yarn_params(
                f,
                o.yarn_orig_max,
                o.yarn_beta_fast,
                o.yarn_beta_slow,
                o.yarn_mscale,
                cfg0.rope_theta,
                cfg0.head_dim,
            )
        } else if ctx > native_ctx {
            yarn_params(4.0, 32768, 32.0, 1.0, 1.0, cfg0.rope_theta, cfg0.head_dim)
        } else {
            RopeScale::default()
        };
        let mut yarn = yarn;
        if let Some(l) = o.yarn_low {
            yarn.low = l;
        }
        if let Some(h) = o.yarn_high {
            yarn.high = h;
        }
        if let Some(a) = o.yarn_attn_factor {
            yarn.attn_factor = a;
        }
        // ---- speculative draft model (loaded before the target so the MoE
        // expert-cache auto-fit sees the VRAM already taken by the draft) ----
        let want_draft = matches!(o.spec_mode, SpecMode::Draft)
            || (matches!(o.spec_mode, SpecMode::Auto) && o.draft_model.is_some());
        let mut draft: Option<Runner<'static>> = None;
        let mut muse_draft: Option<MuseDraft> = None;
        if want_draft {
            let path = o
                .draft_model
                .as_deref()
                .ok_or("--spec draft requires --draft <model.gguf>")?;
            let gd = Gguf::open(path)?;
            let darch = gd.architecture().unwrap_or("").to_string();
            if darch == "dflash" {
                if !is_muse {
                    return Err(format!(
                        "draft '{path}' is a dflash draft; it requires a muse-glimmer target"
                    ));
                }
                let md = MuseDraft::open(path)?;
                srv_log!(
                    "[spec] Muse DFlash2 draft '{}' loaded ({} layers, block 16, max {} drafts, mask {}); mode=draft-dflash2 greedy-only spec_k={}",
                    path,
                    md.target_layers().len(),
                    md.n_draft_max(),
                    md.mask_token(),
                    o.spec_k
                );
                muse_draft = Some(md);
            } else if is_muse {
                return Err(format!(
                    "Muse --draft requires a DFlash2 draft GGUF (arch dflash), got '{darch}' at '{path}'"
                ));
            } else {
                let dcfg = ModelConfig::from_gguf(&gd)?;
                if dcfg.is_moe {
                    return Err(format!(
                        "draft model '{path}' is MoE; --draft currently expects a dense draft (e.g. Qwen3-0.6B)"
                    ));
                }
                if dcfg.vocab != cfg0.vocab {
                    return Err(format!(
                        "draft vocab {} != target vocab {}: draft must share the target tokenizer",
                        dcfg.vocab, cfg0.vocab
                    ));
                }
                let dtok = Tokenizer::from_gguf(&gd)?;
                for probe in ["The capital of France is 123.", "Hello, world!\n", "  multiple  spaces"] {
                    if dtok.encode(probe) != tok.encode(probe) {
                        return Err(format!(
                            "draft tokenizer differs from target on probe {probe:?}; must share the target tokenizer"
                        ));
                    }
                }
                let de = Engine::new(
                    vk,
                    &gd,
                    EngineOpts {
                        max_ctx: ctx,
                        kv: o.kv,
                        chunk: o.chunk,
                        yarn,
                    },
                )
                .map_err(|e| format!("draft model '{path}': {e}"))?;
                srv_log!(
                    "[spec] draft model '{}' loaded ({} layers, hidden {}, vocab {}); mode=draft target_k={}",
                    path, dcfg.n_layers, dcfg.hidden, dcfg.vocab, o.spec_k
                );
                draft = Some(Runner::Dense(de));
            }
        }
        let have_draft = draft.is_some() || muse_draft.is_some();
        let spec_mode = match (o.spec_mode, have_draft) {
            (SpecMode::Off, _) => SpecMode::Off,
            (SpecMode::Draft, false) => return Err("--spec draft requires --draft <model.gguf>".into()),
            (SpecMode::Draft, true) | (SpecMode::Auto, true) => SpecMode::Draft,
            (SpecMode::Auto, false) | (SpecMode::Prompt, _) => SpecMode::Prompt,
            (SpecMode::Mtp, _) => SpecMode::Mtp,
        };
        if matches!(spec_mode, SpecMode::Prompt) {
            srv_log!(
                "[spec] prompt-lookup mode (ngram={}, k={}); greedy generation only",
                o.spec_ngram.max(1),
                o.spec_k.max(1)
            );
        }
        let mut runner = if cfg0.arch == "qwen35moe" {
            Runner::Qwen35Moe(Qwen35MoeEngine::new(vk, g, ctx)?)
        } else if is_moe {
            Runner::Moe(MoeEngine::new(
                vk,
                g,
                MoeOpts {
                    max_ctx: ctx,
                    kv: o.kv,
            expert_cache_mib: o.expert_cache_mib,
            yarn,
            chunk: o.moe_chunk,
            cpu_share: o.cpu_share,
        },
            )?)
        } else if is_muse {
            let ngl = o
                .ngl
                .or_else(|| {
                    std::env::var("INF_MUSE_NGL")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                })
                .unwrap_or(32);
            Runner::MuseCpu(MuseCpu::new_with_ngl(g, ctx, ngl as usize)?)
        } else if is_qwen35 {
            // Vulkan hybrid engine by default; the validated CPU forward is the
            // fallback (INF_QWEN35_CPU=1) until the Vulkan path is fully
            // optimized / broadened to more qwen35 variants.
            let force_cpu = std::env::var("INF_QWEN35_CPU")
                .map(|v| v != "0")
                .unwrap_or(false);
            let use_gpu = !force_cpu
                && std::env::var("INF_QWEN35_GPU")
                    .map(|v| v != "0")
                    .unwrap_or(true);
            if use_gpu {
                Runner::Qwen35(Qwen35Engine::new(vk, &g, ctx)?)
            } else {
                Runner::Qwen35Cpu(Qwen35Cpu::new(&g, ctx)?)
            }
        } else {
            Runner::Dense(Engine::new(
                vk,
                &g,
                EngineOpts {
                    max_ctx: ctx,
                    kv: o.kv,
                    chunk: o.chunk,
                    yarn,
                },
            )?)
        };
        if matches!(&runner, Runner::Qwen35Cpu(_)) && spec_mode != SpecMode::Off {
            return Err("speculative decoding is not supported with the qwen35 CPU backend".into());
        }
        if muse_draft.is_some() {
            runner.set_tap_capture(true)?;
        }
        // ---- calibrated profile ----
        let profile_path: Option<String> = match o.profile.as_deref() {
            Some("") => None,
            Some(p) => Some(p.to_string()),
            None => {
                let auto = format!("{model}.profile.json");
                if Path::new(&auto).exists() {
                    Some(auto)
                } else {
                    None
                }
            }
        };
        let mut profile_loaded = None;
        if let Some(path) = profile_path {
            match load_profile(&path, &cfg0) {
                Ok(prof) => {
                    if runner.apply_profile(&prof)? {
                        let bytes = runner.preload_profile()?;
                        srv_log!(
                            "[profile] loaded {} ({} layers x {} experts); preloaded {:.0} MiB of hot experts into slots (one-time load)",
                            path,
                            prof.n_layers,
                            prof.n_experts,
                            bytes as f64 / 1048576.0
                        );
                        profile_loaded = Some(path);
                    }
                }
                Err(e) => {
                    if o.profile.is_some() {
                        return Err(format!("profile '{path}': {e}"));
                    }
                    srv_log!("[profile] ignoring auto profile '{path}': {e}");
                }
            }
        }
        if matches!(spec_mode, SpecMode::Mtp) {
            if !matches!(
                &runner,
                Runner::Qwen35(_) | Runner::Qwen35Moe(_) | Runner::Qwen4(_)
            ) {
                return Err("--spec mtp requires the qwen35/qwen35moe Vulkan engine".into());
            }
            runner.enable_mtp()?;
            srv_log!(
                "[spec] native MTP mode (blk.{} MTP head; greedy only; snapshots disabled)",
                cfg0.n_layers
            );
        }
        let spec_k_cap = if muse_draft.is_some() || matches!(spec_mode, SpecMode::Mtp) {
            MTP_MAX_DRAFTS as u32
        } else {
            SPEC_MAX_DRAFTS as u32
        };
        let mut s = Self {
            model: model.to_string(),
            runner,
            cfg: cfg0,
            tok,
            // The qwen35 / muse-glimmer CPU backends keep f32 KV state; --kv is ignored.
            kv: if is_qwen35 || is_muse { KvFormat::F16 } else { o.kv },
            ctx,
            yarn,
            profile_loaded,
            kv_tokens: Vec::new(),
            snapshots: Vec::new(),
            snap_clock: 0,
            snap_dir: snap_dir_from_env(),
            snap_model_key: snap_model_key(model),
            draft,
            muse_draft,
            spec_mode,
            spec_k: o.spec_k.max(1).min(spec_k_cap),
            spec_k_cur: o.spec_k.max(1).min(spec_k_cap),
            spec_ngram: o.spec_ngram.max(1),
            json_token_bytes: None,
        };
        s.load_persisted_snapshots();
        Ok(s)
    }

    pub fn yarn_str(&self) -> String {
        if self.yarn.is_on() {
            format!(
                "on(factor={:.1},low={:.0},high={:.0},attn={:.4})",
                self.yarn.factor, self.yarn.low, self.yarn.high, self.yarn.attn_factor
            )
        } else {
            "off".into()
        }
    }

    pub fn encode_messages(&self, msgs: &[ChatMessage], think: bool) -> Result<Vec<u32>, String> {
        let text = self.tok.render_chat(msgs, think)?;
        Ok(self.tok.encode(&text))
    }

    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text)
    }

    /// Reset KV position and clear the prompt-prefix cache (expert cache stays warm).
    pub fn reset(&mut self) {
        self.runner.reset();
        self.kv_tokens.clear();
        self.clear_snapshots();
    }

    /// Tokens currently valid in the KV prompt-prefix cache (for diagnostics).
    pub fn cached_prefix_len(&self) -> usize {
        self.kv_tokens.len()
    }

    /// Snapshot-pool contents for `/slots` diagnostics, sorted by position.
    pub fn snapshot_slots(&self) -> Vec<SnapshotSlot> {
        let mut v: Vec<SnapshotSlot> = self
            .snapshots
            .iter()
            .map(|s| SnapshotSlot {
                pos: s.pos,
                tokens: s.tokens.len(),
                bytes: s.data.len(),
                kind: match s.kind {
                    SnapKind::End => "end",
                    SnapKind::Prefill => "prefill",
                    SnapKind::Boundary => "boundary",
                },
                last_used: s.last_used,
            })
            .collect();
        v.sort_by_key(|s| (s.pos, s.kind, s.last_used));
        v
    }

    /// `(byte budget, max entries)` of the multi-track snapshot pool.
    pub fn snapshot_pool_limits() -> (usize, usize) {
        (snap_budget_bytes(), snap_max_entries())
    }

    /// Prefill `prompt` and generate up to `params.max_new` tokens. `on_token` is
    /// called for each generated token with the visible text so far (stop strings
    /// already trimmed). Prompt tokens shared with the previous KV content are
    /// reused without re-prefilling (longest-common-prefix resume); the expert cache
    /// is retained.
    /// Reset target + draft KV and the prompt-prefix cache (error path).
    fn reset_state(&mut self) {
        self.runner.reset();
        self.kv_tokens.clear();
        self.clear_snapshots();
        if let Some(d) = self.draft.as_mut() {
            d.reset();
        }
    }

    fn clear_snapshots(&mut self) {
        // Memory-only clear: persisted files stay for the next process start
        // (LRU eviction is what removes files). Remove INF_SNAP_DIR to purge.
        self.snapshots.clear();
        self.snap_clock = 0;
    }

    fn next_snap_clock(&mut self) -> u64 {
        self.snap_clock = self.snap_clock.wrapping_add(1).max(1);
        self.snap_clock
    }

    /// Insert/replace one retained snapshot and enforce the LRU byte/entry cap.
    fn store_snapshot(&mut self, mut snap: StateSnapshot) {
        snap.last_used = self.next_snap_clock();
        // Persist prefill/end snapshots when INF_SNAP_DIR is set; boundary
        // checkpoints are cheap to rebuild and stay RAM-only.
        if snap.kind != SnapKind::Boundary {
            if let Some(dir) = self.snap_dir.clone() {
                let path = dir.join(snap_file_name(
                    &self.snap_model_key,
                    &self.cfg.arch,
                    self.ctx,
                    snap.kind,
                    &snap.tokens,
                ));
                let bytes = encode_snapshot_file(
                    &snap,
                    &self.snap_model_key,
                    &self.cfg.arch,
                    self.ctx,
                );
                match std::fs::write(&path, &bytes) {
                    Ok(()) => snap.file = Some(path),
                    Err(e) => srv_log!("[snap] write {} failed: {e}", path.display()),
                }
            }
        }
        if let Some(existing) = self
            .snapshots
            .iter_mut()
            .find(|e| e.kind == snap.kind && e.tokens == snap.tokens)
        {
            if let Some(old) = existing.file.take() {
                if Some(&old) != snap.file.as_ref() {
                    let _ = std::fs::remove_file(old);
                }
            }
            *existing = snap;
        } else {
            self.snapshots.push(snap);
        }
        for dead in prune_snapshots(&mut self.snapshots, snap_max_entries(), snap_budget_bytes()) {
            if let Some(f) = dead.file {
                let _ = std::fs::remove_file(f);
            }
        }
        if std::env::var("INF_SNAP_DEBUG").is_ok() {
            let bytes: usize = self.snapshots.iter().map(|s| s.data.len()).sum();
            srv_log!(
                "[snap] cache entries={} bytes={} (max {} / {} MiB)",
                self.snapshots.len(),
                bytes,
                snap_max_entries(),
                snap_budget_bytes() / (1024 * 1024)
            );
        }
    }

    /// Load persisted prefill/end snapshots (`INF_SNAP_DIR`) at startup.
    /// Files are validated against the canonical model key, arch and ctx;
    /// mismatched/corrupt files are skipped (left for another configuration).
    /// Newest mtime wins duplicates, and the normal LRU caps apply (evicted
    /// files are deleted).
    fn load_persisted_snapshots(&mut self) {
        let Some(dir) = self.snap_dir.clone() else {
            return;
        };
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return;
        };
        let mut entries: Vec<(SystemTime, PathBuf)> = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("bin") {
                continue;
            }
            let t = e
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            entries.push((t, p));
        }
        entries.sort_by_key(|(t, _)| *t);
        let mut loaded = 0usize;
        for (_, path) in entries {
            let Ok(raw) = std::fs::read(&path) else {
                continue;
            };
            let Some(mut snap) =
                decode_snapshot_file(&raw, &self.snap_model_key, &self.cfg.arch, self.ctx)
            else {
                // Leave files from other models/contexts/versions alone (a
                // different launch configuration may still use them).
                continue;
            };
            snap.file = Some(path);
            snap.last_used = self.next_snap_clock();
            if let Some(existing) = self
                .snapshots
                .iter_mut()
                .find(|e| e.kind == snap.kind && e.tokens == snap.tokens)
            {
                if let Some(old) = existing.file.take() {
                    let _ = std::fs::remove_file(old);
                }
                *existing = snap;
            } else {
                self.snapshots.push(snap);
            }
            loaded += 1;
        }
        for dead in prune_snapshots(&mut self.snapshots, snap_max_entries(), snap_budget_bytes()) {
            if let Some(f) = dead.file {
                let _ = std::fs::remove_file(f);
            }
        }
        if loaded > 0 {
            let bytes: usize = self.snapshots.iter().map(|s| s.data.len()).sum();
            srv_log!(
                "[snap] loaded {} persisted snapshots ({} bytes) from {} ({} retained)",
                loaded,
                bytes,
                dir.display(),
                self.snapshots.len()
            );
        }
    }

    /// Prefill `prompt` and generate up to `params.max_new` tokens. `on_token` is
    /// called for each generated token with the visible text so far (stop strings
    /// already trimmed).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32, &str),
    ) -> Result<GenResult, String> {
        self.generate_with_logprobs(prompt, params, &mut |tok, visible, _lp| {
            on_token(tok, visible)
        })
    }

    /// Like [`Session::generate`], but `on_token` also receives the token's
    /// [`TokenLogprob`] entry (exactly the entry later returned in
    /// [`GenResult::logprobs`]) when `params.logprobs` is enabled. It is `Some`
    /// only for the baseline/non-spec loop, where non-streaming `logprobs` are
    /// exact; speculative decoding is rejected for `logprobs` before generation,
    /// and constrained/other paths pass `None`. Entries arrive in generation
    /// order, one per emitted token, just before that token's text.
    pub fn generate_with_logprobs(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32, &str, Option<&TokenLogprob>),
    ) -> Result<GenResult, String> {
        self.generate_capture(prompt, params, on_token, &mut |_| {})
    }

    /// Like [`Session::generate_with_logprobs`], and additionally invokes
    /// `on_prompt_logprobs` once with the per-prompt-token entries (see
    /// [`GenParams::prompt_logprobs`]) right after the prompt has been replayed
    /// and before any generated token is emitted. The entries are also returned
    /// in [`GenResult::prompt_logprobs`]. Called only when
    /// `params.prompt_logprobs` is set.
    pub fn generate_with_prompt_logprobs(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32, &str, Option<&TokenLogprob>),
        on_prompt_logprobs: &mut dyn FnMut(&[Option<TokenLogprob>]),
    ) -> Result<GenResult, String> {
        self.generate_capture(prompt, params, on_token, on_prompt_logprobs)
    }

    fn generate_capture(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32, &str, Option<&TokenLogprob>),
        on_prompt_logprobs: &mut dyn FnMut(&[Option<TokenLogprob>]),
    ) -> Result<GenResult, String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if prompt.len() >= self.ctx as usize {
            return Err(format!(
                "prompt ({} tokens) does not fit in context {}; raise --ctx",
                prompt.len(),
                self.ctx
            ));
        }
        let tokz = self.tok.clone();
        // Prompt-lookup speculation is greedy-only; draft-model speculation also
        // supports non-greedy sampling via rejection sampling (round 37).
        let greedy_sampling = params.sampling.is_greedy();
        let spec_active = params.max_new > 0
            && match self.spec_mode {
                SpecMode::Prompt => greedy_sampling,
                SpecMode::Draft => {
                    self.draft.is_some()
                        || (self.muse_draft.is_some() && greedy_sampling)
                }
                SpecMode::Mtp => greedy_sampling && self.runner.mtp_available(),
                _ => false,
            };
        if (params.logprobs || params.prompt_logprobs) && spec_active {
            return Err(
                "logprobs are not supported with speculative decoding; run with --spec off".into(),
            );
        }
        if !params.logit_bias.is_empty() && spec_active {
            return Err(
                "logit_bias is not supported with speculative decoding; run with --spec off"
                    .into(),
            );
        }
        if params.json_object || params.json_schema.is_some() {
            let what = if params.json_schema.is_some() {
                "json_schema"
            } else {
                "json_object"
            };
            if spec_active {
                return Err(format!(
                    "response_format {what} is not supported with speculative decoding; run with --spec off"
                ));
            }
            if params.logprobs || params.prompt_logprobs {
                return Err(format!(
                    "response_format {what} is not supported together with logprobs"
                ));
            }
            if !params.stop_on_eos
                || !params.stop_strings.is_empty()
                || !params.stop_token_ids.is_empty()
            {
                return Err(format!(
                    "response_format {what} does not support stop strings, stop token ids or stop_on_eos=false"
                ));
            }
        }
        let mut token_logprobs: Vec<TokenLogprob> = Vec::new();
        let dflash = self.muse_draft.is_some();
        if dflash {
            // Only capture target taps on greedy DFlash generation; baseline
            // fallback (non-greedy) skips taps entirely.
            self.runner.set_tap_capture(spec_active)?;
        }
        // ---- prompt-prefix reuse ----
        // Resume from the longest common prefix with the token sequence currently in
        // the KV cache. For legacy backends always leave at least the last prompt
        // token to prefill so the final prompt logits come from a fresh forward
        // pass. Hybrid Vulkan engines (qwen35/qwen35moe) restore an exact
        // full-state snapshot when its position matches the common prefix; a
        // prefill snapshot at `prompt.len()` also allows fully-reused identical
        // prompts (the snapshot carries the prefill logits).
        let lcp = common_prefix_len(&self.kv_tokens, prompt);
        // Engines that cannot rewind their recurrent state on `set_pos` must
        // not resume from a partial prefix when snapshots are unavailable:
        // force full replay (`reset`, reuse=0, cached_tokens=0). This covers
        // the GPU femto forward (`inkling2_loop`), Dory2 GPU without
        // snapshots, and Qwen4 host-MoE/host-QSA/CPU fallbacks (their `set_pos`
        // is ignored; previously they were wrongly marked as cached and
        // appended the suffix to stale GDN/QSA state, corrupting repeat and
        // multi-turn requests). With full-state snapshots, qwen35/qwen4 GPU/
        // dory2 GPU restore exact prefixes instead.
        let no_rewind_state = engine_requires_full_prefix_replay(
            self.cfg.arch.as_str(),
            self.runner.supports_state_snapshot(),
        );
        // Prompt-position logprobs need every prompt position's logits, which
        // batched prefill does not expose; force a full token-by-token replay
        // (no prefix reuse, no snapshot restore/save) for this request.
        let force_prompt_replay = params.prompt_logprobs;
        let mut reuse = if force_prompt_replay || no_rewind_state {
            0
        } else if lcp >= prompt.len() {
            prompt.len().saturating_sub(1)
        } else {
            lcp
        };
        let hybrid = (matches!(self.cfg.arch.as_str(), "qwen35" | "qwen35moe")
            || self.runner.supports_state_snapshot())
            && self.muse_draft.is_none();
        if dflash {
            // DFlash draft context is rebuilt from the live target taps; do
            // not restore KV snapshots without the matching draft ring.
            reuse = 0;
        }
        let snap_stride = env_usize("INF_SNAP_STRIDE", 16);
        let snap_keep = env_usize("INF_SNAP_KEEP", 8).clamp(1, 16);
        let mut restored = false;
        let mut restored_logits: Option<Vec<f32>> = None;
        if !force_prompt_replay && hybrid && self.runner.supports_state_snapshot() {
            // Multi-track: restore the longest retained full-state snapshot
            // whose token prefix matches the new prompt (any conversation
            // track). With a draft model attached, only snapshots along the
            // live KV sequence are eligible (draft KV is rewound with set_pos).
            let draft_prefix = self.draft.as_ref().map(|_| self.kv_tokens.clone());
            for idx in snapshot_candidates(&self.snapshots, prompt, draft_prefix.as_deref()) {
                let c = &self.snapshots[idx];
                let p = c.pos as usize;
                let lg = if p == prompt.len() {
                    c.logits.clone()
                } else {
                    Vec::new()
                };
                let ts = Instant::now();
                if self.runner.restore_state(&c.data).is_ok() {
                    if std::env::var("INF_SNAP_DEBUG").is_ok() {
                        srv_log!(
                            "[snap] restore pos={} {:.1} ms ({} bytes; {} tracked)",
                            c.pos,
                            ts.elapsed().as_secs_f64() * 1000.0,
                            c.data.len(),
                            self.snapshots.len()
                        );
                    }
                    reuse = p;
                    restored = true;
                    if reuse == prompt.len() {
                        restored_logits = Some(lg);
                    }
                    let clk = self.next_snap_clock();
                    self.snapshots[idx].last_used = clk;
                    break;
                }
            }
        }
        if hybrid && !restored {
            reuse = 0;
        }
        if reuse == 0 {
            self.runner.reset();
            self.kv_tokens.clear();
            if let Some(d) = self.draft.as_mut() {
                d.reset();
            }
        } else {
            if !restored {
                self.runner.set_pos(reuse as u32);
            }
            self.kv_tokens.clear();
            self.kv_tokens.extend_from_slice(&prompt[..reuse]);
            if let Some(d) = self.draft.as_mut() {
                d.set_pos(reuse as u32);
            }
        }
        let prefill_ids = &prompt[reuse..];
        // Snapshot points in the suffix being prefilled: assistant headers first
        // (chat reuse), then periodic points every `INF_SNAP_STRIDE` tokens
        // (arbitrary prefix branches). At most `INF_SNAP_KEEP` points are saved.
        let snap_points: Vec<usize> = if !force_prompt_replay
            && hybrid
            && self.runner.supports_state_snapshot()
        {
            let headers: Vec<usize> = assistant_header_ends(&self.tok, prompt, &self.cfg.arch)
                .into_iter()
                .filter(|&p| p > reuse && p < prompt.len())
                .collect();
            let periodic: Vec<usize> = if snap_stride > 0 {
                let first = ((reuse / snap_stride) + 1) * snap_stride;
                (first..prompt.len()).step_by(snap_stride).collect()
            } else {
                Vec::new()
            };
            select_snapshot_points(&headers, &periodic, snap_keep)
        } else {
            Vec::new()
        };
        let snap_after: Vec<usize> = snap_points.iter().map(|&p| p - reuse).collect();
        let t0 = Instant::now();
        let mut prompt_logprobs: Vec<Option<TokenLogprob>> = Vec::new();
        let mut logits: Vec<f32>;
        let prefill_ms;
        if params.prompt_logprobs {
            // Prompt-position logprobs (`echo:true` + `logprobs`, round 134):
            // replay the prompt token-by-token through `decode_token` so the
            // logits after every prompt token are available (batched prefill
            // only exposes the final position). `reuse` was forced to 0 above,
            // so `runner.reset()` already ran and `kv_tokens` is empty.
            //   prompt token 0: no preceding context -> `None`;
            //   prompt token j>=1: log_softmax(logits after token j-1)[prompt[j]].
            // The logits after the final prompt token drive generation exactly
            // as a normal prefill would.
            prompt_logprobs.reserve(prompt.len());
            prompt_logprobs.push(None);
            let mut prev_logits: Vec<f32> = Vec::new();
            for (j, &t) in prompt.iter().enumerate() {
                if j > 0 {
                    prompt_logprobs.push(Some(prompt_token_logprob(
                        &prev_logits,
                        t,
                        params.top_logprobs,
                    )));
                }
                if let Err(e) = self.runner.decode_token(t) {
                    self.reset_state();
                    return Err(e);
                }
                if let Some(d) = self.draft.as_mut() {
                    if let Err(e) = d.decode_token(t) {
                        self.reset_state();
                        return Err(format!("draft decode: {e}"));
                    }
                }
                prev_logits = self.runner.logits();
            }
            logits = prev_logits;
            prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            // Deliver prompt entries before any generated token is emitted.
            on_prompt_logprobs(&prompt_logprobs);
        } else {
            let mut boundary_snaps: Vec<StateSnapshot> = Vec::new();
            if dflash && spec_active {
                let _ = self.runner.take_taps()?;
            }
            if !prefill_ids.is_empty() {
                match self.runner.prefill_with_snapshots(prefill_ids, &snap_after) {
                    Ok(states) => {
                        for (pos, data) in states {
                            boundary_snaps.push(StateSnapshot {
                                pos,
                                data,
                                logits: Vec::new(),
                                tokens: prompt[..pos as usize].to_vec(),
                                kind: SnapKind::Boundary,
                                last_used: 0,
                                file: None,
                            });
                        }
                    }
                    Err(e) => {
                        self.reset_state();
                        return Err(e);
                    }
                }
                // Keep the draft model's KV in lockstep with the target (it is loaded only
                // when --spec draft/auto with --draft; all tokens share the target tokenizer).
                if let Some(d) = self.draft.as_mut() {
                    if let Err(e) = d.prefill(prefill_ids) {
                        self.reset_state();
                        return Err(format!("draft prefill: {e}"));
                    }
                }
                if dflash && spec_active {
                    let taps = self.runner.take_taps()?;
                    let n = taps.len() / DFLASH_TAP_ROW;
                    if n != prompt.len() {
                        self.reset_state();
                        return Err(format!(
                            "dflash prompt taps: got {n} tokens, expected {}",
                            prompt.len()
                        ));
                    }
                    let positions: Vec<usize> = (0..n).collect();
                    let enc = match (&self.runner, self.muse_draft.as_mut()) {
                        (Runner::MuseCpu(t), Some(md)) => md.encode_inject(t, &taps, &positions),
                        _ => Ok(()),
                    };
                    if let Err(e) = enc {
                        self.reset_state();
                        return Err(format!("dflash prompt encode: {e}"));
                    }
                }
            }
            // Retain the new boundary/periodic checkpoints in the multi-track pool
            // (dedup same token prefix + kind inside store_snapshot; LRU cap).
            for s in boundary_snaps {
                self.store_snapshot(s);
            }
            prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            logits = match restored_logits {
                Some(lg) => lg,
                None => self.runner.logits(),
            };
            // Save the post-prefill state (position must equal the full prompt length).
            if self.runner.supports_state_snapshot() && self.runner.pos() as usize == prompt.len() {
                let ts = Instant::now();
                match self.runner.snapshot_state() {
                    Ok(data) => {
                        if std::env::var("INF_SNAP_DEBUG").is_ok() {
                            srv_log!(
                                "[snap] prefill save pos={} {:.1} ms ({} bytes)",
                                self.runner.pos(),
                                ts.elapsed().as_secs_f64() * 1000.0,
                                data.len()
                            );
                        }
                        self.store_snapshot(StateSnapshot {
                            pos: self.runner.pos(),
                            data,
                            logits: logits.clone(),
                            tokens: prompt[..self.runner.pos() as usize].to_vec(),
                            kind: SnapKind::Prefill,
                            last_used: 0,
                            file: None,
                        });
                    }
                    Err(e) => srv_log!("[snapshot] prefill save failed: {e}"),
                }
            }
        }
        let mut history: Vec<u32> = prompt.to_vec();
        let mut generated: Vec<u32> = Vec::new();
        // Exact token sequence currently in the KV cache (target + draft).
        let mut kv_tokens: Vec<u32> = prompt.to_vec();
        let mut sampler = Sampler::new(params.sampling.seed);
        let mut text = String::new();
        let mut finish_reason = "length".to_string();
        let mut spec_drafted = 0usize;
        let mut spec_accepted = 0usize;
        let t1 = Instant::now();
        let rf_what = if params.json_schema.is_some() {
            "json_schema"
        } else {
            "json_object"
        };
        let mut json_constraint: Option<Constraint> =
            if params.json_object || params.json_schema.is_some() {
                if tokz.is_spm() {
                    return Err(format!(
                        "response_format {rf_what} is not supported for SPM tokenizers (BPE only)"
                    ));
                }
                let bytes = match &self.json_token_bytes {
                    Some(b) => b.clone(),
                    None => {
                        let b = Arc::new(JsonConstraint::build_token_bytes(&tokz));
                        self.json_token_bytes = Some(b.clone());
                        b
                    }
                };
                if let Some(schema) = params.json_schema.clone() {
                    Some(Constraint::Schema(SchemaConstraint::new(
                        tokz.clone(),
                        bytes,
                        schema,
                    )?))
                } else {
                    Some(Constraint::Object(JsonConstraint::new(
                        tokz.clone(),
                        bytes,
                    )?))
                }
            } else {
                None
            };
        // Round 138 greedy fast path: when the request is plain greedy sampling
        // (no bias, penalties, logprobs or JSON constraints) and no draft model
        // is attached, decode steps can use the engine's on-device argmax and
        // skip the full logits readback. Falls back transparently if the engine
        // reports the fast path unavailable.
        let mut greedy_fast = !spec_active
            && greedy_sampling
            && params.logit_bias.is_empty()
            && !params.logprobs
            && !params.prompt_logprobs
            && json_constraint.is_none()
            && self.draft.is_none()
            && self.muse_draft.is_none();
        let mut greedy_pending: Option<u32> = None;
        let mut logits_stale = false;

        if !spec_active {
            // ---- baseline loop (non-spec / non-greedy) ----
            for _ in 0..params.max_new {
                // Greedy fast path: the token may already have been computed on
                // device by the previous step's argmax epilogue.
                let precomputed = greedy_pending.take();
                let mut lp: Option<(f64, Vec<(u32, f32)>)> = None;
                let tok = if let Some(t) = precomputed {
                    t
                } else {
                    if !params.logit_bias.is_empty() {
                        apply_logit_bias(&mut logits, &params.logit_bias);
                    }
                    let mut constrained: Option<Vec<f32>> = None;
                    if let Some(c) = json_constraint.as_mut() {
                        let ids = c.current_allowed();
                        if ids.is_empty() {
                            self.reset_state();
                            return Err(if params.json_schema.is_some() {
                                "response_format json_schema: no token satisfies the JSON schema grammar"
                                    .into()
                            } else {
                                "response_format json_object: no token satisfies the JSON grammar"
                                    .into()
                            });
                        }
                        let mut l = vec![f32::NEG_INFINITY; logits.len()];
                        for &id in ids {
                            if let Some(&v) = logits.get(id as usize) {
                                l[id as usize] = v;
                            }
                        }
                        constrained = Some(l);
                    }
                    lp = if params.logprobs {
                        Some(log_softmax_topk(&logits, params.top_logprobs))
                    } else {
                        None
                    };
                    sampler.sample(
                        constrained.as_deref().unwrap_or(&logits),
                        &history,
                        &params.sampling,
                    )
                };
                // Build the logprob entry before emitting so the streaming
                // callback can carry it with this token's visible text; it is
                // only recorded when the token is actually emitted.
                let lp_entry = lp.map(|(lse, top)| {
                    let v = logits
                        .get(tok as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY);
                    TokenLogprob {
                        token: tok,
                        logprob: (v as f64 - lse) as f32,
                        top,
                    }
                });
                let gen_before = generated.len();
                let stop = matches!(
                    emit_candidate(
                        tok,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        lp_entry.as_ref(),
                        on_token,
                    ),
                    EmitResult::Stop
                );
                if let Some(entry) = lp_entry {
                    if generated.len() > gen_before {
                        token_logprobs.push(entry);
                    }
                }
                if let Some(c) = json_constraint.as_mut() {
                    if generated.len() > gen_before {
                        if let Err(e) = c.push_token(tok) {
                            self.reset_state();
                            return Err(e);
                        }
                    }
                }
                if stop {
                    finish_reason = "stop".into();
                    break;
                }
                if generated.len() >= params.max_new {
                    break;
                }
                let mut decoded_fast = false;
                if greedy_fast {
                    match self.runner.decode_token_argmax(tok) {
                        Ok(Some(next)) => {
                            greedy_pending = Some(next);
                            decoded_fast = true;
                            logits_stale = true;
                        }
                        Ok(None) => greedy_fast = false,
                        Err(e) => {
                            self.reset_state();
                            return Err(e);
                        }
                    }
                }
                kv_tokens.push(tok);
                if decoded_fast {
                    // argmax token already queued in `greedy_pending`; no host
                    // logits readback for this step.
                } else {
                    if let Err(e) = self.runner.decode_token(tok) {
                        self.reset_state();
                        return Err(e);
                    }
                    if let Some(d) = self.draft.as_mut() {
                        if let Err(e) = d.decode_token(tok) {
                            self.reset_state();
                            return Err(format!("draft decode: {e}"));
                        }
                    }
                    logits = self.runner.logits();
                    logits_stale = false;
                }
            }
        } else {
            // ---- speculative loop: greedy path is argmax-exact; the draft-model
            // path with non-greedy sampling uses rejection sampling ----
            while generated.len() < params.max_new {
                // Qwen4's stateful GDN/QSA engine has no partial `set_pos`
                // rollback: capture the full snapshot before verify, then
                // restore it and decode only the accepted prefix (O(snapshot),
                // no full prefix replay).
                #[cfg(feature = "qwen4-mtp")]
                let q4_dev_snap = std::env::var("INF_QWEN4_MTP_DEV_SNAP")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true);
                #[cfg(feature = "qwen4-mtp")]
                let q4_snap: Option<Vec<u8>> =
                    if matches!(self.spec_mode, SpecMode::Mtp)
                        && matches!(self.runner, Runner::Qwen4(_))
                    {
                        Some(if q4_dev_snap {
                            self.runner.qwen4_snapshot_dev(0)?
                        } else {
                            self.runner.qwen4_snapshot()?
                        })
                    } else {
                        None
                    };
                if dflash {
                    // ---- Muse DFlash2 greedy step ----
                    // State: target KV holds positions 0..base-1; `logits`
                    // predicts the token at position `base` (the anchor).
                    let dbg = std::env::var("INF_SPEC_DEBUG").is_ok();
                    let t_step = Instant::now();
                    let remaining = params.max_new - generated.len();
                    let base = kv_tokens.len() as u32;
                    let anchor = argmax(&logits);
                    let ctx_room = (self.ctx as usize).saturating_sub(kv_tokens.len());
                    let n_draft_max = self
                        .muse_draft
                        .as_ref()
                        .map(|d| d.n_draft_max())
                        .unwrap_or(0);
                    let k = (self.spec_k_cur as usize)
                        .min(n_draft_max)
                        .min(remaining.saturating_sub(2))
                        .min(ctx_room.saturating_sub(1));
                    let t_draft = Instant::now();
                    let drafts: Vec<u32> = if k > 0 {
                        let res = match (&self.runner, self.muse_draft.as_mut()) {
                            (Runner::MuseCpu(t), Some(d)) => {
                                d.draft_block(t, anchor, base as usize, k)
                            }
                            _ => Ok(Vec::new()),
                        };
                        match res {
                            Ok(v) => v,
                            Err(e) => {
                                self.reset_state();
                                return Err(format!("dflash draft: {e}"));
                            }
                        }
                    } else {
                        Vec::new()
                    };
                    let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
                    if drafts.is_empty() {
                        // No room to draft (max_new reached or ctx full):
                        // ordinary single-token step.
                        let mut stopped = false;
                        if let EmitResult::Stop = emit_candidate(
                            anchor,
                            params,
                            &tokz,
                            &mut history,
                            &mut generated,
                            &mut text,
                            None,
                            on_token,
                        ) {
                            finish_reason = "stop".into();
                            stopped = true;
                        }
                        if stopped || generated.len() >= params.max_new {
                            break;
                        }
                        if let Err(e) = self.runner.decode_token(anchor) {
                            self.reset_state();
                            return Err(e);
                        }
                        kv_tokens.push(anchor);
                        let taps = self.runner.take_taps()?;
                        let enc = match (&self.runner, self.muse_draft.as_mut()) {
                            (Runner::MuseCpu(t), Some(d)) => {
                                d.encode_inject(t, &taps, &[base as usize])
                            }
                            _ => Ok(()),
                        };
                        if let Err(e) = enc {
                            self.reset_state();
                            return Err(format!("dflash encode: {e}"));
                        }
                        logits = self.runner.logits();
                        if dbg {
                            srv_log!(
                                "[spec-debug] dflash single base={base} anchor={anchor} step_ms={:.1}",
                                t_step.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        continue;
                    }
                    let t_verify = Instant::now();
                    let lds = match self.runner.verify_anchor_drafts(anchor, &drafts) {
                        Ok(v) => v,
                        Err(e) => {
                            self.reset_state();
                            return Err(e);
                        }
                    };
                    let vtaps = self.runner.take_taps()?;
                    let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
                    let kk = drafts.len();
                    let mut r = kk;
                    let mut next = 0u32;
                    for i in 0..kk {
                        let pred = argmax(&lds[i]);
                        if pred != drafts[i] {
                            r = i;
                            next = pred;
                            break;
                        }
                    }
                    if r == kk {
                        next = argmax(&lds[kk]);
                    }
                    spec_drafted += kk;
                    spec_accepted += r;
                    // Emit the anchor, accepted drafts, then the target's next
                    // token (replacement at a mismatch, or the bonus token).
                    let mut stopped = false;
                    if let EmitResult::Stop = emit_candidate(
                        anchor,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        None,
                        on_token,
                    ) {
                        finish_reason = "stop".into();
                        stopped = true;
                    }
                    let mut emitted_drafts = 0usize;
                    if !stopped {
                        for &t in drafts.iter().take(r) {
                            if generated.len() >= params.max_new {
                                break;
                            }
                            match emit_candidate(
                                t,
                                params,
                                &tokz,
                                &mut history,
                                &mut generated,
                                &mut text,
                                None,
                                on_token,
                            ) {
                                EmitResult::Continue => emitted_drafts += 1,
                                EmitResult::Stop => {
                                    finish_reason = "stop".into();
                                    stopped = true;
                                    break;
                                }
                            }
                        }
                    }
                    let mut emitted_next = false;
                    if !stopped && generated.len() < params.max_new {
                        match emit_candidate(
                            next,
                            params,
                            &tokz,
                            &mut history,
                            &mut generated,
                            &mut text,
                            None,
                            on_token,
                        ) {
                            EmitResult::Continue => emitted_next = true,
                            EmitResult::Stop => {
                                finish_reason = "stop".into();
                                stopped = true;
                            }
                        }
                    }
                    // Roll back target KV past rejected/un-emitted drafts; the
                    // anchor (verified and emitted) is always kept.
                    let keep = emitted_drafts;
                    let new_pos = base + 1 + keep as u32;
                    self.runner.set_pos(new_pos);
                    kv_tokens.truncate(base as usize);
                    kv_tokens.push(anchor);
                    kv_tokens.extend_from_slice(&drafts[..keep]);
                    logits = lds[keep].clone();
                    let committed = 1 + keep;
                    let enc = match (&self.runner, self.muse_draft.as_mut()) {
                        (Runner::MuseCpu(t), Some(d)) => {
                            let positions: Vec<usize> =
                                (base as usize..base as usize + committed).collect();
                            d.encode_inject(
                                t,
                                &vtaps[..committed * DFLASH_TAP_ROW],
                                &positions,
                            )
                        }
                        _ => Ok(()),
                    };
                    if let Err(e) = enc {
                        self.reset_state();
                        return Err(format!("dflash encode: {e}"));
                    }
                    if dbg {
                        srv_log!(
                            "[spec-debug] dflash base={base} anchor={anchor} drafts={:?} r={r}/{kk} next={next} keep={keep} emitted_next={emitted_next} draft_ms={:.1} verify_ms={:.1}",
                            drafts, draft_ms, verify_ms
                        );
                    }
                    if stopped || generated.len() >= params.max_new {
                        break;
                    }
                    if !emitted_next {
                        break;
                    }
                    // Feed `next` so target/draft state end at the full
                    // generated prefix; inject its tap at position new_pos.
                    if let Err(e) = self.runner.decode_token(next) {
                        self.reset_state();
                        return Err(e);
                    }
                    kv_tokens.push(next);
                    let taps = self.runner.take_taps()?;
                    let enc = match (&self.runner, self.muse_draft.as_mut()) {
                        (Runner::MuseCpu(t), Some(d)) => {
                            d.encode_inject(t, &taps, &[new_pos as usize])
                        }
                        _ => Ok(()),
                    };
                    if let Err(e) = enc {
                        self.reset_state();
                        return Err(format!("dflash encode: {e}"));
                    }
                    logits = self.runner.logits();
                    if dbg {
                        srv_log!(
                            "[spec-debug] dflash step total={:.1} ms",
                            t_step.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    continue;
                }
                let dbg = std::env::var("INF_SPEC_DEBUG").is_ok();
                let greedy = greedy_sampling;
                let t_step = Instant::now();
                let remaining = params.max_new - generated.len();
                // Never verify past the context limit: position `base + k` must
                // fit in ctx. When no room remains, drafts stays empty and the
                // normal single-token path reports the ctx error (or finishes).
                let ctx_room = (self.ctx as usize).saturating_sub(kv_tokens.len());
                let k_eff = (self.spec_k_cur as usize).min(remaining).min(ctx_room);
                let mut drafts: Vec<u32> = Vec::new();
                // For non-greedy draft-model speculation: the filtered draft
                // distribution at each drafted position.
                let mut draft_dists: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();
                let t_draft = Instant::now();
                if remaining > 1 && k_eff > 0 {
                    match self.spec_mode {
                        SpecMode::Draft => {
                            if let Some(d) = self.draft.as_mut() {
                                let mut d_logits = d.logits();
                                let mut draft_sampler = Sampler::new(
                                    params.sampling.seed ^ 0x9E37_79B9_7F4A_7C15,
                                );
                                for j in 0..k_eff {
                                    let t = if greedy {
                                        argmax(&d_logits)
                                    } else {
                                        let mut hd = history.clone();
                                        hd.extend_from_slice(&drafts);
                                        let dist = build_dist(&d_logits, &hd, &params.sampling);
                                        let t = draft_sampler.sample_dist(&dist.0, &dist.1);
                                        draft_dists.push(dist);
                                        t
                                    };
                                    drafts.push(t);
                                    if let Err(e) = d.decode_token(t) {
                                        self.reset_state();
                                        return Err(format!("draft decode: {e}"));
                                    }
                                    if j + 1 < k_eff {
                                        d_logits = d.logits();
                                    }
                                }
                            }
                        }
                        SpecMode::Prompt => {
                            if greedy {
                                drafts = prompt_lookup_draft(
                                    &history,
                                    self.spec_ngram as usize,
                                    k_eff,
                                );
                            }
                        }
                        SpecMode::Mtp => {
                            if greedy {
                                let base = kv_tokens.len() as u32;
                                let x0 = argmax(&logits);
                                drafts.push(x0);
                                // MTP drafts after the target's own next token:
                                // drafts = [x0, x1, ..., x_m]; verify checks x0
                                // against the current logits and x1.. against the
                                // batched target logits. Keep total drafts <= 8.
                                let m = self
                                    .spec_k_cur
                                    .min(MTP_MAX_DRAFTS as u32)
                                    .min(remaining.saturating_sub(1) as u32)
                                    as usize;
                                let mut tok = x0;
                                for j in 0..m {
                                    let nt = if let Some(r) = self.runner.mtp_qwen4_draft(j == 0, base + j as u32, tok) {
                                        match r {
                                            Ok(t) => t,
                                            Err(e) => {
                                                self.reset_state();
                                                return Err(format!("MTP draft: {e}"));
                                            }
                                        }
                                    } else {
                                        let lg = if j == 0 {
                                            self.runner.mtp_draft_first(tok)
                                        } else {
                                            self.runner.mtp_draft_next(base + j as u32, tok)
                                        };
                                        let lg = match lg {
                                            Ok(v) => v,
                                            Err(e) => {
                                                self.reset_state();
                                                return Err(format!("MTP draft: {e}"));
                                            }
                                        };
                                        argmax(&lg)
                                    };
                                    drafts.push(nt);
                                    tok = nt;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let draft_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
                if drafts.is_empty() {
                    // Normal single-token step (also keeps draft KV synced).
                    let tok = if greedy {
                        argmax(&logits)
                    } else {
                        sampler.sample(&logits, &history, &params.sampling)
                    };
                    if let EmitResult::Stop = emit_candidate(
                        tok,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        None,
                        on_token,
                    ) {
                        finish_reason = "stop".into();
                        break;
                    }
                    if generated.len() >= params.max_new {
                        break;
                    }
                    if let Err(e) = self.runner.decode_token(tok) {
                        self.reset_state();
                        return Err(e);
                    }
                    kv_tokens.push(tok);
                    if let Some(d) = self.draft.as_mut() {
                        if let Err(e) = d.decode_token(tok) {
                            self.reset_state();
                            return Err(format!("draft decode: {e}"));
                        }
                    }
                    logits = self.runner.logits();
                    continue;
                }
                // Verify the draft block in one target forward pass.
                let base = kv_tokens.len() as u32;
                let t_verify = Instant::now();
                let (lds, verify_snaps) = match self.runner.verify_drafts_with_snaps(&drafts) {
                    Ok(v) => v,
                    Err(e) => {
                        self.reset_state();
                        return Err(e);
                    }
                };
                let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
                let k = drafts.len();
                let mut r = k;
                let mut next = 0u32;
                if greedy {
                    for i in 0..k {
                        let pred = argmax(if i == 0 { &logits } else { &lds[i - 1] });
                        if pred != drafts[i] {
                            r = i;
                            next = pred;
                            break;
                        }
                    }
                    if r == k {
                        next = argmax(&lds[k - 1]);
                    }
                } else {
                    // Rejection sampling: for each drafted position i, build the
                    // target distribution q_i (logits before draft i, history +
                    // drafts[..i]) and accept draft[i] with prob min(1, q/p).
                    let vocab = logits.len();
                    for i in 0..k {
                        let tl: &[f32] = if i == 0 { &logits } else { &lds[i - 1] };
                        let mut hi = history.clone();
                        hi.extend_from_slice(&drafts[..i]);
                        let q = build_dist(tl, &hi, &params.sampling);
                        let qtok = prob_of(&q, drafts[i]);
                        let ptok = prob_of(&draft_dists[i], drafts[i]);
                        let accept = ptok <= 0.0
                            || (qtok as f64 / ptok as f64) >= sampler.next_uniform();
                        if !accept {
                            r = i;
                            let res = residual_dist(&q, &draft_dists[i], vocab);
                            next = sampler.sample_dist(&res.0, &res.1);
                            break;
                        }
                    }
                    if r == k {
                        // All drafts accepted: bonus token from the target after
                        // the whole draft block.
                        let mut hk = history.clone();
                        hk.extend_from_slice(&drafts);
                        let q = build_dist(&lds[k - 1], &hk, &params.sampling);
                        next = sampler.sample_dist(&q.0, &q.1);
                    }
                }
                // Adaptive draft length: grow after a fully accepted block, shrink
                // to accepted+1 after a rejection (clamped to 1..SPEC_MAX_DRAFTS).
                // MTP: grow to MTP_MAX_DRAFTS; on a rejection keep the requested
                // block length (batched verify cost is nearly flat for blocks up
                // to 16 and MTP acceptance can recover on the next token).
                if matches!(self.spec_mode, SpecMode::Mtp) {
                    let adaptive = std::env::var("INF_MTP_ADAPTIVE")
                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false);
                    if adaptive && r == k {
                        self.spec_k_cur = (self.spec_k_cur + 1).min(MTP_MAX_DRAFTS as u32).max(1);
                    } else {
                        self.spec_k_cur = self.spec_k;
                    }
                } else if r == k {
                    self.spec_k_cur = (self.spec_k_cur + 1).min(SPEC_MAX_DRAFTS as u32).max(1);
                } else {
                    self.spec_k_cur = (r as u32).max(1);
                }
                if std::env::var("INF_SPEC_DEBUG").is_ok() {
                    let preds: Vec<u32> = if greedy {
                        lds.iter().map(|l| argmax(l)).collect()
                    } else {
                        Vec::new()
                    };
                    srv_log!(
                        "[spec-debug] base={} drafts={:?} lds_argmax={:?} r={} next={} genlen={} k_next={} draft_ms={:.1} verify_ms={:.1}",
                        base,
                        drafts,
                        preds,
                        r,
                        next,
                        generated.len(),
                        self.spec_k_cur,
                        draft_ms,
                        verify_ms
                    );
                }
                spec_drafted += k;
                spec_accepted += r;
                // Emit accepted drafts then the target's own token (replacement at a
                // mismatch, or the bonus token when the whole block was accepted).
                let max_emit = params.max_new - generated.len();
                let mut emitted = 0usize;
                let mut stopped = false;
                for &t in drafts.iter().take(r) {
                    if emitted >= max_emit {
                        break;
                    }
                    match emit_candidate(
                        t,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        None,
                        on_token,
                    ) {
                        EmitResult::Continue => emitted += 1,
                        EmitResult::Stop => {
                            stopped = true;
                            break;
                        }
                    }
                }
                if !stopped && emitted < max_emit {
                    match emit_candidate(
                        next,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        None,
                        on_token,
                    ) {
                        EmitResult::Continue => emitted += 1,
                        EmitResult::Stop => stopped = true,
                    }
                }
                if stopped {
                    finish_reason = "stop".into();
                }
                // Roll back target/draft KV past rejected drafts (and any un-emitted
                // accepted drafts when max_new cut the block short).
                let keep_drafts = emitted.min(r);
                let new_pos = base + keep_drafts as u32;
                // Qwen4 MTP rollback: restore the pre-verify snapshot and feed
                // only the accepted drafts (no rejected-suffix contamination,
                // no full prefix replay).
                // Fast rollback: restore the snapshot captured mid-verify at
                // the accepted prefix (or at `next` if it was already fed as a
                // draft), avoiding 1-3 full `decode_token` replay steps.
                // Full-acceptance fast path: `verify_drafts` already fed every
                // accepted draft in order, so the target/draft KV is already at
                // `base + keep_drafts` — no Q4SN restore and no replay needed.
                #[cfg(feature = "qwen4-mtp")]
                let skip_restore = keep_drafts == k;
                #[cfg(feature = "qwen4-mtp")]
                let mut snap_hit = false;
                #[cfg(feature = "qwen4-mtp")]
                if !verify_snaps.is_empty() {
                    let idx = if keep_drafts < drafts.len() && next == drafts[keep_drafts] {
                        keep_drafts
                    } else {
                        keep_drafts.saturating_sub(1)
                    };
                    if idx < verify_snaps.len() {
                        if let Err(e) = self.runner.qwen4_restore(&verify_snaps[idx]) {
                            self.reset_state();
                            return Err(format!("Qwen4 MTP verify-snap restore: {e}"));
                        }
                        if idx == keep_drafts {
                            snap_hit = true;
                        }
                    }
                }
                #[cfg(feature = "qwen4-mtp")]
                if !snap_hit && !skip_restore {
                    if let Some(snap) = q4_snap {
                        let res = if q4_dev_snap {
                            self.runner.qwen4_restore_dev(&snap, 0)
                        } else {
                            self.runner.qwen4_restore(&snap)
                        };
                        if let Err(e) = res {
                            self.reset_state();
                            return Err(format!("Qwen4 MTP rollback restore: {e}"));
                        }
                        for &t in &drafts[..keep_drafts] {
                            if let Err(e) = self.runner.decode_token(t) {
                                self.reset_state();
                                return Err(format!("Qwen4 MTP rollback decode: {e}"));
                            }
                        }
                    }
                }
                self.runner.set_pos(new_pos);
                if let Some(d) = self.draft.as_mut() {
                    d.set_pos(new_pos);
                }
                kv_tokens.truncate(base as usize + keep_drafts);
                // Accepted drafts were fed by `verify_drafts` directly into the KV
                // caches; record them in the tracked KV token sequence as well.
                kv_tokens.extend_from_slice(&drafts[..keep_drafts]);
                // Target logits at the rolled-back position (local copy; the
                // runner's own `last_logits` may still be at the end of the
                // rejected verify block for backends that don't restore it).
                // keep==0 -> pre-verify logits at `base`; keep>0 -> lds[keep-1]
                // (after feeding draft `keep-1` at base+keep-1).
                logits = if keep_drafts == 0 {
                    logits.clone()
                } else {
                    lds[keep_drafts - 1].clone()
                };
                if stopped || generated.len() >= params.max_new {
                    break;
                }
                // Continuing: emitted == r + 1 and `next` is the last emitted token,
                // not yet in either KV cache. Feed it so both caches end at the full
                // generated prefix and the target logits predict the following token.
                if emitted <= r {
                    break;
                }
                #[cfg(feature = "qwen4-mtp")]
                let skip_feed = snap_hit;
                #[cfg(not(feature = "qwen4-mtp"))]
                let skip_feed = false;
                if !skip_feed {
                    if let Err(e) = self.runner.decode_token(next) {
                        self.reset_state();
                        return Err(e);
                    }
                }
                let t_feed_end = t_step.elapsed().as_secs_f64() * 1000.0;
                if dbg {
                    srv_log!(
                        "[spec-debug] step_total_ms={:.1} (draft {:.1} + verify {:.1} + rest {:.1})",
                        t_feed_end,
                        draft_ms,
                        verify_ms,
                        (t_feed_end - draft_ms - verify_ms).max(0.0)
                    );
                }
                if let Some(d) = self.draft.as_mut() {
                    if let Err(e) = d.decode_token(next) {
                        self.reset_state();
                        return Err(format!("draft decode: {e}"));
                    }
                }
                kv_tokens.push(next);
                logits = self.runner.logits();
            }
        }
        // Round 138: after greedy fast-path steps the host logits buffer holds
        // only the argmax pair; copy the full last-step logits back so an
        // end-of-generation snapshot (and restored logits) stays exact. This
        // is counted in decode_ms, mirroring the per-step readback it replaces.
        if logits_stale && !params.prompt_logprobs && self.runner.supports_state_snapshot() {
            self.runner.refresh_logits()?;
            logits = self.runner.logits();
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        // KV content after generation: prompt + every token fed through decode /
        // accepted-and-verified (the last emitted token on a stop/max_new boundary is
        // often not fed, matching the baseline bookkeeping).
        self.kv_tokens.clear();
        self.kv_tokens.extend_from_slice(&kv_tokens);
        // Prompt-logprob requests force a token-by-token replay and do not
        // populate the snapshot pool (round 134); normal requests keep the
        // existing end-state snapshot behavior.
        if !params.prompt_logprobs && self.runner.supports_state_snapshot() {
            let ts = Instant::now();
            match self.runner.snapshot_state() {
                Ok(data) => {
                    if std::env::var("INF_SNAP_DEBUG").is_ok() {
                        srv_log!(
                            "[snap] end save pos={} {:.1} ms ({} bytes)",
                            self.runner.pos(),
                            ts.elapsed().as_secs_f64() * 1000.0,
                            data.len()
                        );
                    }
                    let pos = self.runner.pos();
                    // `logits` tracks the target distribution at the current KV
                    // position (incl. after a speculative rollback); do not read
                    // runner.last_logits, which can be stale after partial
                    // acceptance / a stop token inside the draft block.
                    let logits_snap = logits.clone();
                    let mut end_tokens = self.kv_tokens.clone();
                    end_tokens.truncate(pos as usize);
                    self.store_snapshot(StateSnapshot {
                        pos,
                        data,
                        logits: logits_snap,
                        tokens: end_tokens,
                        kind: SnapKind::End,
                        last_used: 0,
                        file: None,
                    });
                }
                Err(e) => srv_log!("[snapshot] save failed: {e}"),
            }
        }
        let text_final = if finish_reason == "stop" {
            // Trim a trailing stop string if it was matched on the last token.
            match earliest_stop(&text, &params.stop_strings) {
                Some(p) => text[..p].to_string(),
                None => text,
            }
        } else {
            text
        };
        Ok(GenResult {
            tokens: generated,
            text: text_final,
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
            prefill_tokens: prefill_ids.len(),
            prefill_ms,
            decode_ms,
            finish_reason,
            spec_drafted,
            spec_accepted,
            logprobs: token_logprobs,
            prompt_logprobs,
        })
    }
}

/// Parse a profile JSON file: `{ "n_layers":N, "n_experts":M, "hot":[[...],...] }`
/// (extra keys such as `counts`/`model` are ignored).
pub fn load_profile(path: &str, cfg: &ModelConfig) -> Result<MoeProfile, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse JSON: {e}"))?;
    let n_layers = v.get("n_layers").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let n_experts = v.get("n_experts").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    if n_layers != cfg.n_layers || n_experts != cfg.n_experts {
        return Err(format!(
            "profile is for {n_layers} layers x {n_experts} experts, model has {} x {}",
            cfg.n_layers, cfg.n_experts
        ));
    }
    let hot_v = v
        .get("hot")
        .and_then(|x| x.as_array())
        .ok_or("missing 'hot' array")?;
    if hot_v.len() != n_layers as usize {
        return Err(format!(
            "'hot' has {} layers, expected {n_layers}",
            hot_v.len()
        ));
    }
    let mut hot = Vec::with_capacity(n_layers as usize);
    for (l, row) in hot_v.iter().enumerate() {
        let arr = row
            .as_array()
            .ok_or_else(|| format!("hot[{l}] is not an array"))?;
        let mut r = Vec::with_capacity(arr.len());
        for e in arr {
            r.push(
                e.as_u64()
                    .ok_or_else(|| format!("hot[{l}] contains a non-integer"))? as u32,
            );
        }
        hot.push(r);
    }
    Ok(MoeProfile {
        n_layers,
        n_experts,
        hot,
    })
}

/// Build the profile JSON value from raw counts (for `inferdna2 calibrate`).
pub fn profile_to_json(
    model: &str,
    cfg: &ModelConfig,
    counts: &[u64],
    timeout_secs: u64,
) -> serde_json::Value {
    let nl = cfg.n_layers as usize;
    let ne = cfg.n_experts as usize;
    let prof = MoeProfile::from_counts(cfg.n_layers, cfg.n_experts, counts);
    let counts_layers: Vec<Vec<u64>> = (0..nl)
        .map(|l| counts[l * ne..(l + 1) * ne].to_vec())
        .collect();
    serde_json::json!({
        "format": "inferdna2-moe-profile-v1",
        "model": {
            "name": model,
            "size": std::fs::metadata(model).map(|m| m.len()).unwrap_or(0),
            "arch": cfg.arch,
            "unix_time": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        },
        "n_layers": cfg.n_layers,
        "n_experts": cfg.n_experts,
        "n_experts_used": cfg.n_experts_used,
        "tokens": counts.iter().sum::<u64>() / (cfg.n_experts_used.max(1) as u64),
        "timeout_secs": timeout_secs,
        "counts": counts_layers,
        "hot": prof.hot,
    })
}

#[cfg(test)]
mod spec_tests {
use super::{
    apply_logit_bias,
    decode_snapshot_file, encode_snapshot_file, pick_spread, prompt_lookup_draft, prune_snapshots,
    engine_requires_full_prefix_replay, log_softmax_topk, prompt_token_logprob,
    select_snapshot_points, snap_file_name, snapshot_candidates, SnapKind, SpecMode, StateSnapshot,
    TokenLogprob,
};

fn snap_entry(pos: usize, tokens: &[u32], kind: SnapKind, last_used: u64, bytes: usize) -> StateSnapshot {
    StateSnapshot {
        pos: pos as u32,
        data: vec![0u8; bytes],
        logits: match kind {
            SnapKind::Boundary => Vec::new(),
            _ => vec![1.0],
        },
        tokens: tokens.to_vec(),
        kind,
        last_used,
        file: None,
    }
}

    #[test]
    fn lookup_copies_continuation_of_last_ngram() {
        let h = [1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(prompt_lookup_draft(&h, 3, 2), vec![4, 5]);
        // Continuation may overlap the current suffix (repeated pattern): the
        // source segment after the earlier match is `4,5,1,2,...`.
        assert_eq!(prompt_lookup_draft(&h, 3, 4), vec![4, 5, 1, 2]);
    }

    #[test]
    fn lookup_uses_most_recent_match_and_handles_misses() {
        let h = [1, 2, 3, 9, 1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(prompt_lookup_draft(&h, 3, 2), vec![4, 5]);
        assert_eq!(prompt_lookup_draft(&h, 3, 5), vec![4, 5, 1, 2, 3]);
        // No earlier occurrence with a continuation token.
        assert!(prompt_lookup_draft(&[7, 8, 9, 1, 2, 3], 3, 4).is_empty());
        assert!(prompt_lookup_draft(&[1, 2, 3], 3, 4).is_empty());
        assert!(prompt_lookup_draft(&[1, 2, 3, 4], 0, 4).is_empty());
        assert!(prompt_lookup_draft(&[1, 2, 3, 4], 2, 0).is_empty());
    }

    #[test]
    fn snapshot_points_prioritize_headers_then_spread_periodic() {
        // Two headers + 11 periodic points, keep 8: both headers kept, 6
        // periodic points spread over the range, sorted and unique.
        let periodic: Vec<usize> = (16..192).step_by(16).collect();
        let pts = select_snapshot_points(&[34, 58], &periodic, 8);
        assert_eq!(pts.len(), 8);
        assert!(pts.contains(&34) && pts.contains(&58));
        assert!(pts.windows(2).all(|w| w[0] < w[1]));
        assert!(pts
            .iter()
            .all(|p| *p == 34 || *p == 58 || (16..192).contains(p) && p % 16 == 0));
        // Headers fewer than keep are all kept; periodic fills the rest.
        let pts = select_snapshot_points(&[9, 34, 58], &(16..100).step_by(16).collect::<Vec<_>>(), 8);
        assert!(pts.contains(&9) && pts.contains(&34) && pts.contains(&58));
        // More headers than slots: spread keeps first and last.
        let hs: Vec<usize> = (10..=90).step_by(10).collect();
        let p = select_snapshot_points(&hs, &[], 4);
        assert_eq!(p.len(), 4);
        assert_eq!(p[0], 10);
        assert_eq!(p[3], 90);
        assert!(select_snapshot_points(&[], &[], 8).is_empty());
        // One periodic slot picks the middle; one header slot picks the latest.
        assert_eq!(pick_spread(&[10, 20, 30, 40, 50], 1, false), vec![30]);
        assert_eq!(pick_spread(&[10, 20, 30, 40, 50], 1, true), vec![50]);
    }

    #[test]
    fn spec_mode_parses_mtp_and_rejects_unknown() {
        assert_eq!(SpecMode::parse("off").unwrap(), SpecMode::Off);
        assert_eq!(SpecMode::parse("mtp").unwrap(), SpecMode::Mtp);
        assert_eq!(SpecMode::parse("NEXTN").unwrap(), SpecMode::Mtp);
        assert_eq!(SpecMode::parse("native").unwrap(), SpecMode::Mtp);
        assert!(SpecMode::parse("bogus").is_err());
    }

    #[test]
    fn snapshot_candidates_prefer_longest_then_end_prefill_boundary() {
        // Track A: shared prefix [1,2,3,4,5] at pos 5 (prefill), extended to
        // [1,2,3,4,5,6,7] at pos 7 (end); periodic boundary at pos 3.
        // Track B: [1,2,9,9] (different branch at token 3).
        let mut snaps = vec![
            snap_entry(5, &[1, 2, 3, 4, 5], SnapKind::Prefill, 1, 10),
            snap_entry(7, &[1, 2, 3, 4, 5, 6, 7], SnapKind::End, 2, 10),
            snap_entry(3, &[1, 2, 3], SnapKind::Boundary, 3, 10),
            snap_entry(4, &[1, 2, 9, 9], SnapKind::Prefill, 4, 10),
            // A boundary at prompt length without logits must be skipped.
            snap_entry(5, &[1, 2, 3, 4, 5], SnapKind::Boundary, 5, 10),
        ];
        // Prompt branches to [1,2,3,4,5,9,9]: best is pos 5 prefill, then pos 3
        // boundary candidates (pos-5 boundary has no logits but is valid for a
        // longer prompt); track B does not match.
        let prompt = [1u32, 2, 3, 4, 5, 9, 9];
        let c = snapshot_candidates(&snaps, &prompt, None);
        assert_eq!(c[0], 0);
        assert_eq!(c[1], 4);
        assert_eq!(c[2], 2);
        assert!(!c.contains(&3));
        // Exact track-A prefix [1..5]: prefill pos 5 wins (boundary at 5 skipped).
        let p5 = [1u32, 2, 3, 4, 5];
        let c = snapshot_candidates(&snaps, &p5, None);
        assert_eq!(c[0], 0);
        assert!(!c.contains(&4));
        // Exact end-of-track prefix [1..7]: End wins over Prefill (same pos rule
        // aside; pos 7 > pos 5); boundary pos 3 follows.
        let p7 = [1u32, 2, 3, 4, 5, 6, 7];
        let c = snapshot_candidates(&snaps, &p7, None);
        assert_eq!(c[0], 1);
        assert_eq!(c[1], 0);
        assert_eq!(c[2], 4);
        assert_eq!(c[3], 2);
        // Draft-attached session: only snapshots along the live KV sequence.
        let cur = [1u32, 2, 3, 4, 5, 6];
        let c = snapshot_candidates(&snaps, &[1, 2, 3, 4, 5, 9], Some(&cur));
        assert!(c.contains(&0));
        assert!(!c.contains(&3)); // [1,2,9,9] is not on the live sequence
        // Longer snapshot on the branch is not live: pos 7 > cur.len().
        assert!(!c.contains(&1));
        // Tie at the same pos: End > Prefill > Boundary (newer first among same kind).
        snaps.push(snap_entry(5, &[1, 2, 3, 4, 5], SnapKind::End, 9, 10));
        let c = snapshot_candidates(&snaps, &p5, None);
        assert_eq!(c[0], 5);
        assert_eq!(c[1], 0);
    }

    #[test]
    fn prune_snapshots_enforces_lru_and_keeps_newest() {
        let mk = || {
            vec![
                snap_entry(1, &[1], SnapKind::Boundary, 1, 10),
                snap_entry(2, &[1, 2], SnapKind::Boundary, 2, 20),
                snap_entry(3, &[1, 2, 3], SnapKind::Prefill, 3, 30),
                snap_entry(4, &[1, 2, 3, 4], SnapKind::End, 4, 40),
            ]
        };
        // Entry cap keeps the two most recently used (last_used 3,4).
        let mut s = mk();
        prune_snapshots(&mut s, 2, usize::MAX);
        assert_eq!(s.iter().map(|x| x.last_used).collect::<Vec<_>>(), vec![3, 4]);
        // Byte cap 65: evict 10 (total 90), 20 (70), 30 (40) -> keep End(4).
        let mut s = mk();
        prune_snapshots(&mut s, 10, 65);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].last_used, 4);
        // Tiny budget still keeps the newest single snapshot.
        let mut s = mk();
        prune_snapshots(&mut s, 10, 5);
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].last_used, 4);
        // Within both limits nothing is evicted.
        let mut s = mk();
        prune_snapshots(&mut s, 4, 100);
        assert_eq!(s.len(), 4);
    }

    #[test]
    fn persisted_snapshot_round_trip_and_header_validation() {
        let mut snap = snap_entry(4, &[7, 8, 9, 10], SnapKind::Prefill, 0, 24);
        snap.pos = 4;
        snap.data = (0u8..24).collect();
        snap.logits = vec![1.5, -2.25, 0.0];
        let enc = encode_snapshot_file(&snap, "S:/m.gguf", "qwen4exp", 4096);
        let dec = decode_snapshot_file(&enc, "S:/m.gguf", "qwen4exp", 4096).unwrap();
        assert_eq!(dec.pos, 4);
        assert_eq!(dec.tokens, vec![7, 8, 9, 10]);
        assert_eq!(dec.kind, SnapKind::Prefill);
        assert_eq!(dec.logits, vec![1.5, -2.25, 0.0]);
        assert_eq!(dec.data, snap.data);
        assert!(dec.file.is_none());
        // Wrong model / arch / ctx / magic / truncation are rejected.
        assert!(decode_snapshot_file(&enc, "S:/other.gguf", "qwen4exp", 4096).is_none());
        assert!(decode_snapshot_file(&enc, "S:/m.gguf", "qwen35", 4096).is_none());
        assert!(decode_snapshot_file(&enc, "S:/m.gguf", "qwen4exp", 2048).is_none());
        let mut bad = enc.clone();
        bad[0] = b'X';
        assert!(decode_snapshot_file(&bad, "S:/m.gguf", "qwen4exp", 4096).is_none());
        assert!(decode_snapshot_file(&enc[..enc.len() - 1], "S:/m.gguf", "qwen4exp", 4096).is_none());
        // File names are stable and content-keyed.
        let n1 = snap_file_name("S:/m.gguf", "qwen4exp", 4096, SnapKind::Prefill, &[7, 8, 9, 10]);
        let n2 = snap_file_name("S:/m.gguf", "qwen4exp", 4096, SnapKind::Prefill, &[7, 8, 9, 10]);
        let n3 = snap_file_name("S:/m.gguf", "qwen4exp", 4096, SnapKind::End, &[7, 8, 9, 10]);
        let n4 = snap_file_name("S:/m.gguf", "qwen4exp", 4096, SnapKind::Prefill, &[7, 8, 9, 11]);
        assert_eq!(n1, n2);
        assert!(n1.starts_with("snap-") && n1.ends_with(".bin"));
        assert_ne!(n1, n3);
        assert_ne!(n1, n4);
    }

    #[test]
    fn log_softmax_topk_orders_and_normalizes() {
        let logits = [0.0f32, 1.0, 2.0, -1.0, 2.0];
        let (lse, top) = log_softmax_topk(&logits, 3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].0, 2); // ties keep scanning order (2 before 4)
        assert_eq!(top[1].0, 4);
        assert_eq!(top[2].0, 1);
        for w in top.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
        // logprob == logit - logsumexp; probabilities sum to 1 over full vocab.
        assert!((top[0].1 - (2.0 - lse as f32)).abs() < 1e-6);
        assert!((top[2].1 - (1.0 - lse as f32)).abs() < 1e-6);
        let probs: f64 = logits.iter().map(|&v| ((v as f64) - lse).exp()).sum();
        assert!((probs - 1.0).abs() < 1e-9);
        // top_n=0 returns only the logsumexp; top_n > len clamps.
        let (_, none) = log_softmax_topk(&logits, 0);
        assert!(none.is_empty());
        let (_, all) = log_softmax_topk(&logits, 99);
        assert_eq!(all.len(), logits.len());
    }

    #[test]
    fn prompt_token_logprob_uses_log_softmax_of_preceding_logits() {
        // Synthetic raw logits after the preceding prompt token (4-token vocab).
        let logits = [1.0f32, 2.0, 0.0, -1.0];
        let (lse, _) = log_softmax_topk(&logits, 0);
        // Chosen prompt token 1 (logit 2.0): logprob = 2.0 - logsumexp.
        let e = prompt_token_logprob(&logits, 1, 2);
        assert_eq!(e.token, 1);
        assert!((e.logprob - (2.0 - lse as f32)).abs() < 1e-6);
        // top-2 alternatives: token 1 then token 0, highest-first.
        assert_eq!(e.top.len(), 2);
        assert_eq!(e.top[0].0, 1);
        assert_eq!(e.top[1].0, 0);
        assert!((e.top[0].1 - e.logprob).abs() < 1e-6);
        // top_n = 0 -> no alternatives, chosen logprob still valid.
        let none = prompt_token_logprob(&logits, 2, 0);
        assert!(none.top.is_empty());
        assert!((none.logprob - (0.0 - lse as f32)).abs() < 1e-6);
        // The scored token need not appear in the top-N alternatives.
        let low = prompt_token_logprob(&logits, 3, 1);
        assert_eq!(low.token, 3);
        assert_eq!(low.top.len(), 1);
        assert_eq!(low.top[0].0, 1);
        assert!((low.logprob - (-1.0 - lse as f32)).abs() < 1e-6);
        // Full-vocab probabilities sum to 1 (entry logprobs are normalized).
        let mut sum = 0f64;
        for t in 0..logits.len() as u32 {
            sum += (prompt_token_logprob(&logits, t, 3).logprob as f64).exp();
        }
        // logprobs are stored as f32, so the f64 sum is only ~1e-7 accurate.
        assert!((sum - 1.0).abs() < 1e-6, "sum={sum}");

        // Prompt-position convention used by the replay loop: token 0 has no
        // preceding context (`None`); entry j>=1 scores prompt[j] against the
        // logits after prompt[j-1].
        let prompt = [3u32, 1, 0];
        let after = |j: usize| -> Vec<f32> {
            match j {
                0 => vec![0.0, 0.0, 0.0, 0.0], // uniform after prompt[0]
                _ => vec![10.0, 1.0, 0.0, -5.0], // after prompt[1]
            }
        };
        let mut lps: Vec<Option<TokenLogprob>> = vec![None];
        for j in 1..prompt.len() {
            lps.push(Some(prompt_token_logprob(&after(j - 1), prompt[j], 1)));
        }
        assert!(lps[0].is_none(), "first prompt token has no logprob");
        let e1 = lps[1].as_ref().unwrap();
        assert_eq!(e1.token, 1);
        assert!((e1.logprob + (4.0f32).ln()).abs() < 1e-5, "uniform: {}", e1.logprob);
        let e2 = lps[2].as_ref().unwrap();
        assert_eq!(e2.token, 0, "entry j scores prompt[j], not prompt[j-1]");
        let (lse2, _) = log_softmax_topk(&after(1), 0);
        assert!((e2.logprob - (10.0 - lse2 as f32)).abs() < 1e-5);
    }

    #[test]
    fn logit_bias_adds_in_place_and_ignores_unknown_ids() {
        let mut logits = vec![0.5f32, 1.0, -2.0];
        apply_logit_bias(&mut logits, &[(1, 2.5), (99, -100.0), (2, -0.5)]);
        assert_eq!(logits, vec![0.5, 3.5, -2.5]);
        apply_logit_bias(&mut logits, &[]);
        assert_eq!(logits, vec![0.5, 3.5, -2.5]);
        // -100 bias on the top logit changes the argmax deterministically.
        let mut blocked = vec![10.0f32, 5.0, 1.0];
        apply_logit_bias(&mut blocked, &[(0, -100.0)]);
        let best = blocked
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(best, 1);
    }

    #[test]
    fn full_prefix_replay_gating_for_stateful_backends() {
        // Without snapshots, engines whose set_pos cannot rewind GDN/QSA/KV
        // state must replay the prompt from position 0 (never claim cached
        // tokens); with snapshots they may restore exact prefixes.
        for arch in ["inkling2_loop", "inkling2", "qwen4exp", "dory2"] {
            assert!(engine_requires_full_prefix_replay(arch, false), "{arch}");
            assert!(!engine_requires_full_prefix_replay(arch, true), "{arch}");
        }
        // Engines that rewind via set_pos / other state keep their old path.
        for arch in ["qwen35", "qwen35moe", "qwen3", "muse-glimmer", "qwen4"] {
            assert!(!engine_requires_full_prefix_replay(arch, false), "{arch}");
            assert!(!engine_requires_full_prefix_replay(arch, true), "{arch}");
        }
    }
}
