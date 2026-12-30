//! OpenAI-compatible HTTP server (v1): `GET /health`, `GET /v1/models`,
//! `POST /v1/chat/completions` (SSE streaming + non-streaming),
//! `POST /v1/completions` (SSE streaming + non-streaming), plus diagnostics
//! `GET /slots` (snapshot pool / request counters, JSON) and `GET /metrics`
//! (Prometheus text).
//!
//! Implementation: one `std::net::TcpListener`, a thread per connection, and a
//! single worker thread that owns the engine and processes jobs from an mpsc queue
//! (single-flight; queued requests wait). Streaming responses are SSE with
//! `Connection: close`. `Authorization` headers are accepted and ignored.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use inferdna2_engine::{
    decode_image_bytes, expand_femto_image_placeholders, expand_image_placeholders, FemtoVision,
    MuseVision, SamplingParams, VisionEmbeddings,
};
use inferdna2_tokenizer::{ChatMessage, FunctionCall, Tokenizer, ToolCall};
use serde_json::{Value, json};

use crate::session::{
    GenParams, GenResult, ModelConfigOpts, SendSession, Session, SnapshotSlot, TokenLogprob,
};
use crate::json_grammar::{JsonSchema, ResponseFormat};
use crate::history::{
    TokenHistory, derive_content_ids, env_cap, think_history_answer, think_template_compatible,
};

/// `serve` writes its log lines to stdout by default (the listening URL,
/// model config, and request stats); `INF_SERVE_LOG_STDERR=1` restores stderr.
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

#[derive(Clone, Debug)]
pub struct ServerOpts {
    pub host: String,
    pub port: u16,
    pub model: String,
    pub model_id: String,
    pub config: ModelConfigOpts,
    pub default_think: bool,
    pub default_max_tokens: usize,
    pub quiet: bool,
    /// Muse-Glimmer-1.5 vision mmproj (enables OpenAI `image_url` content parts).
    pub mmproj: Option<String>,
    pub image_max_tokens: usize,
}

impl Default for ServerOpts {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            model: String::new(),
            model_id: "inferdna2".into(),
            config: ModelConfigOpts::default(),
            default_think: false,
            default_max_tokens: 256,
            quiet: false,
            mmproj: None,
            image_max_tokens: 1024,
        }
    }
}

enum Event {
    /// Per-prompt-token logprob entries (completions `echo:true` + `logprobs`,
    /// round 134): one entry per prompt token, `None` for prompt token 0.
    /// Sent once, right after the prompt replay and before any `Token` event.
    PromptLogprobs(Vec<Option<TokenLogprob>>),
    /// One generated token: cumulative visible text so far plus its logprob
    /// entry when `params.logprobs` is enabled (baseline loop only).
    Token {
        text: String,
        logprob: Option<TokenLogprob>,
    },
    Done(GenResult),
    Error(String),
}

struct Job {
    prompt: Vec<u32>,
    params: GenParams,
    image_ranges: Vec<(usize, Vec<f32>)>,
    tx: Sender<Event>,
}

/// Live server counters + latest session snapshot-pool view, shared by the
/// worker thread (writer) and HTTP handlers (`/slots`, `/metrics` readers).
#[derive(Default)]
struct ServerState {
    requests_total: u64,
    errors_total: u64,
    prompt_tokens_total: u64,
    cached_prompt_tokens_total: u64,
    generated_tokens_total: u64,
    queue_depth: u64,
    last_prompt_tokens: usize,
    last_cached_tokens: usize,
    last_prefill_ms: f64,
    last_decode_ms: f64,
    last_error: Option<String>,
    cached_prefix_tokens: usize,
    snapshot_budget_bytes: usize,
    snapshot_max: usize,
    snapshot_entries: usize,
    snapshot_bytes: usize,
    slots: Vec<SnapshotSlot>,
}

impl ServerState {
    fn refresh_from_session(&mut self, sess: &Session) {
        let (budget, max) = Session::snapshot_pool_limits();
        self.cached_prefix_tokens = sess.cached_prefix_len();
        self.snapshot_budget_bytes = budget;
        self.snapshot_max = max;
        self.slots = sess.snapshot_slots();
        self.snapshot_entries = self.slots.len();
        self.snapshot_bytes = self.slots.iter().map(|s| s.bytes).sum();
    }
}

/// Vision tower selected by the mmproj's `clip.vision.projector_type`.
enum VisionTower {
    Muse(MuseVision),
    Femto(FemtoVision),
}

impl VisionTower {
    fn config_summary(&self) -> String {
        match self {
            Self::Muse(v) => v.config_summary(),
            Self::Femto(v) => v.config_summary(),
        }
    }
    fn dims(&self) -> usize {
        match self {
            Self::Muse(_) => 6656,
            Self::Femto(_) => 2304,
        }
    }
    fn encode_rgb(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        max_tokens: usize,
    ) -> Result<VisionEmbeddings, String> {
        match self {
            Self::Muse(v) => v.encode_rgb(rgb, w, h, max_tokens),
            Self::Femto(v) => v.encode_rgb(rgb, w, h, max_tokens),
        }
    }
    fn expand_placeholders(
        &self,
        tokens: Vec<u32>,
        images: &[VisionEmbeddings],
    ) -> Result<(Vec<u32>, Vec<(usize, Vec<f32>)>), String> {
        match self {
            Self::Muse(_) => expand_image_placeholders(tokens, images),
            Self::Femto(_) => expand_femto_image_placeholders(tokens, images),
        }
    }
}

struct Shared {
    model_id: String,
    /// Model ids discoverable in the model's directory (`*.gguf` file stems); the
    /// loaded model is always included. Requests are always served by the loaded
    /// model regardless of the requested `model` string.
    models: Vec<String>,
    created: u64,
    job_tx: Sender<Job>,
    tok: std::sync::Arc<inferdna2_tokenizer::Tokenizer>,
    default_think: bool,
    default_max_tokens: usize,
    quiet: bool,
    vision: Option<Arc<VisionTower>>,
    image_max_tokens: usize,
    image_cache: Arc<Mutex<HashMap<(usize, u64), Arc<VisionEmbeddings>>>>,
    /// Assistant token-id history for multi-turn prompt reuse (round 131):
    /// exact generated content ids keyed by assistant text; disabled for
    /// architectures whose templates do not insert assistant content verbatim
    /// (`INF_TOKEN_HISTORY=0` also disables).
    history: Arc<TokenHistory>,
    /// Token-id history for assistant tool-call turns (round 133). Separate
    /// map keyed by the canonical `(content, calls)` key; enabled only for
    /// Qwen4 (`qwen4exp`) effort-off generations, where the recorded raw
    /// generated ids (prose + tool-call markup) splice back at the assistant
    /// content position of the next request's history. `INF_TOKEN_HISTORY`
    /// (cap; `0` disables) gates it as well.
    tool_history: Arc<TokenHistory>,
    /// Token-id history for thinking-mode assistant turns (round 134). Separate
    /// map keyed by the full raw generated text (including `...`); enabled only
    /// for `qwen3`/`qwen3moe`, where the generation prompt ends at the assistant
    /// header and the history renderer emits `assistant\n` before the content
    /// position, so replaying the raw full-turn ids splices the reasoning back
    /// into history and extends prefix reuse through the whole think turn.
    /// Gated by `INF_TOKEN_HISTORY` (cap; `0` disables) and only recorded/replayed
    /// when the request has thinking enabled and no tools.
    think_history: Arc<TokenHistory>,
    state: Arc<Mutex<ServerState>>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn worker_loop(send: SendSession, rx: Receiver<Job>, state: Arc<Mutex<ServerState>>) {
    let mut sess = send.0;
    while let Ok(job) = rx.recv() {
        {
            let mut st = state.lock().unwrap();
            st.queue_depth = st.queue_depth.saturating_sub(1);
        }
        let Job {
            prompt,
            params,
            image_ranges,
            tx,
        } = job;
        if let Err(e) = sess.runner.set_image_embeddings(image_ranges) {
            {
                let mut st = state.lock().unwrap();
                st.errors_total += 1;
                st.last_error = Some(e.clone());
                st.refresh_from_session(&sess);
            }
            let _ = tx.send(Event::Error(e));
            continue;
        }
        let mut cb = |_tok: u32, visible: &str, lp: Option<&TokenLogprob>| {
            let _ = tx.send(Event::Token {
                text: visible.to_string(),
                logprob: lp.cloned(),
            });
        };
        let res = sess.generate_with_prompt_logprobs(
            &prompt,
            &params,
            &mut cb,
            &mut |plps| {
                // Only sent when `params.prompt_logprobs` is set (completions
                // `echo:true` + `logprobs`); arrives before any `Token` event.
                let _ = tx.send(Event::PromptLogprobs(plps.to_vec()));
            },
        );
        match res {
            Ok(r) => {
                {
                    let mut st = state.lock().unwrap();
                    st.requests_total += 1;
                    st.prompt_tokens_total += r.prompt_tokens as u64;
                    st.cached_prompt_tokens_total += r.cached_tokens as u64;
                    st.generated_tokens_total += r.tokens.len() as u64;
                    st.last_prompt_tokens = r.prompt_tokens;
                    st.last_cached_tokens = r.cached_tokens;
                    st.last_prefill_ms = r.prefill_ms;
                    st.last_decode_ms = r.decode_ms;
                    st.last_error = None;
                    st.refresh_from_session(&sess);
                }
                let _ = tx.send(Event::Done(r));
            }
            Err(e) => {
                {
                    let mut st = state.lock().unwrap();
                    st.errors_total += 1;
                    st.last_error = Some(e.clone());
                    st.refresh_from_session(&sess);
                }
                let _ = tx.send(Event::Error(e));
            }
        }
    }
}

/// Open the model, spawn the single-flight worker and serve HTTP until the process
/// is stopped.
pub fn run_server(opts: ServerOpts) -> Result<(), String> {
    if opts.model.is_empty() {
        return Err("serve: model path is required".into());
    }
    let sess = Session::open(&opts.model, &opts.config)?;
    let cfg = sess.cfg.clone();
    let vision = match &opts.mmproj {
        Some(p) => {
            let mg = inferdna2_gguf::Gguf::open(p)
                .map_err(|e| format!("open mmproj {p}: {e}"))?;
            let proj = mg.get_str("clip.vision.projector_type").unwrap_or("");
            let tower = match proj {
                "inkling2v" if matches!(cfg.arch.as_str(), "inkling2_loop" | "inkling2") => {
                    VisionTower::Femto(FemtoVision::open(p)?)
                }
                "muse-glimmer-1.5" if matches!(cfg.arch.as_str(), "muse-glimmer" | "muse_glimmer") => {
                    VisionTower::Muse(MuseVision::open(p)?)
                }
                other => {
                    return Err(format!(
                        "serve --mmproj projector_type '{other}' is unsupported for architecture '{}' (expected inkling2v for inkling2_loop or muse-glimmer-1.5 for muse-glimmer)",
                        cfg.arch
                    ))
                }
            };
            srv_log!("[serve] vision mmproj {} ({})", p, tower.config_summary());
            Some(Arc::new(tower))
        }
        None => None,
    };
    srv_log!(
        "[serve] model {} ({} layers, hidden {}, heads {}/{}, vocab {}{})",
        opts.model,
        cfg.n_layers,
        cfg.hidden,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab,
        if cfg.is_moe {
            format!(
                ", experts top-{}/{}",
                cfg.n_experts_used, cfg.n_experts
            )
        } else {
            String::new()
        }
    );
    srv_log!(
        "[serve] kv={} ctx={} yarn={} chat_template={}",
        sess.kv.name(),
        sess.ctx,
        sess.yarn_str(),
        if sess.tok.chat_template().is_some() {
            "GGUF Jinja"
        } else {
            "built-in Qwen3 fallback"
        }
    );
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let tok_shared = sess.tok.clone();
    let (snap_budget, snap_max) = Session::snapshot_pool_limits();
    let state = Arc::new(Mutex::new(ServerState {
        snapshot_budget_bytes: snap_budget,
        snapshot_max: snap_max,
        ..Default::default()
    }));
    // Token-id history is enabled only for template families that render plain
    // assistant history content verbatim (qwen3*/qwen35*/qwen4exp/ernie4_5-moe);
    // Muse/Inkling/unknown stay disabled.
    let history = Arc::new(TokenHistory::from_env_for_arch(&sess.cfg.arch));
    // Tool-call-turn history: only Qwen4 effort-off replays generated tool
    // markup exactly (`assistant\n<think></think>` generation prompt ==
    // history prefix, markup rendered from our recorded raw ids). Other
    // architectures keep it disabled (empty map).
    let tool_history = Arc::new(if sess.cfg.arch == "qwen4exp" {
        TokenHistory::for_arch(env_cap(), "qwen4exp")
    } else {
        TokenHistory::new(0)
    });
    // Thinking-turn history: Qwen3/Qwen3-MoE only (template family inspected:
    // generation prompt ends `<|im_start|>assistant\n`; history renders
    // `<|im_start|>assistant\n` + content with reasoning stripped, so raw
    // full-turn ids can be spliced at the content position). Disabled for
    // other families (Qwen4/Qwen3.5 templates insert think scaffold/reasoning
    // fields that raw content replay cannot reproduce; see r134 report).
    let think_history = Arc::new(
        if sess.cfg.arch.starts_with("qwen3") && think_template_compatible(&sess.tok) {
            TokenHistory::for_arch(env_cap(), "qwen3")
        } else {
            TokenHistory::new(0)
        },
    );
    let send = SendSession(sess);
    let worker_state = Arc::clone(&state);
    std::thread::Builder::new()
        .name("inferdna2-worker".into())
        .spawn(move || worker_loop(send, job_rx, worker_state))
        .map_err(|e| format!("spawn worker: {e}"))?;

    let mut models: Vec<String> = Vec::new();
    if let Some(dir) = std::path::Path::new(&opts.model).parent() {
        let dir = if dir.as_os_str().is_empty() {
            std::path::Path::new(".")
        } else {
            dir
        };
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("gguf"))
                    == Some(true)
                {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        models.push(stem.to_string());
                    }
                }
            }
        }
    }
    models.sort();
    models.dedup();
    if !models.contains(&opts.model_id) {
        models.insert(0, opts.model_id.clone());
    }
    let shared = Arc::new(Shared {
        model_id: opts.model_id.clone(),
        models,
        created: unix_now(),
        job_tx,
        tok: tok_shared,
        default_think: opts.default_think,
        default_max_tokens: opts.default_max_tokens,
        quiet: opts.quiet,
        vision,
        image_max_tokens: opts.image_max_tokens.max(4),
        image_cache: Arc::new(Mutex::new(HashMap::new())),
        history,
        tool_history,
        think_history,
        state,
    });
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    srv_log!("[serve] listening on http://{addr}  (OpenAI-compatible)");
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let sh = Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name("inferdna2-http".into())
                    .spawn(move || {
                        if let Err(e) = handle_conn(stream, &sh) {
                            srv_log!("[serve] connection error: {e}");
                        }
                    });
            }
            Err(e) => srv_log!("[serve] accept error: {e}"),
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ HTTP I/O

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Result<Option<Request>, String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let hdr_end;
    loop {
        let n = stream.read(&mut tmp).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(p) = find_subslice(&buf, b"\r\n\r\n") {
            hdr_end = p + 4;
            break;
        }
        if buf.len() > 1 << 20 {
            return Err("request headers too large".into());
        }
    }
    let head = String::from_utf8_lossy(&buf[..hdr_end - 4]).to_string();
    let mut lines = head.split("\r\n");
    let req_line = lines.next().ok_or("empty request")?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().ok_or("bad request line")?.to_string();
    let path_full = parts.next().ok_or("bad request line")?.to_string();
    let path = path_full
        .split('?')
        .next()
        .unwrap_or(&path_full)
        .to_string();
    let mut content_len: usize = 0;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_len > 64 << 20 {
        return Err("request body too large".into());
    }
    let mut body = buf[hdr_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).map_err(|e| format!("read body: {e}"))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok(Some(Request { method, path, body }))
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn send_json(stream: &mut TcpStream, code: u16, v: &Value) -> Result<(), String> {
    let body = serde_json::to_vec(v).map_err(|e| e.to_string())?;
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        status_text(code),
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(&body))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
}

fn send_text(stream: &mut TcpStream, code: u16, content_type: &str, body: &str) -> Result<(), String> {
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        status_text(code),
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.write_all(body.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
}

/// `/slots` view: list of retained prefix snapshots + pool limits/counters.
fn slots_json(st: &ServerState, model: &str) -> Value {
    let data: Vec<Value> = st
        .slots
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "id": i,
                "pos": s.pos,
                "tokens": s.tokens,
                "bytes": s.bytes,
                "kind": s.kind,
                "last_used": s.last_used,
            })
        })
        .collect();
    json!({
        "object": "list",
        "model": model,
        "data": data,
        "snapshot_entries": st.snapshot_entries,
        "snapshot_bytes": st.snapshot_bytes,
        "snapshot_budget_bytes": st.snapshot_budget_bytes,
        "snapshot_budget_mib": st.snapshot_budget_bytes / (1024 * 1024),
        "snapshot_max": st.snapshot_max,
        "cached_prefix_tokens": st.cached_prefix_tokens,
        "requests_total": st.requests_total,
        "generated_tokens_total": st.generated_tokens_total,
        "queue_depth": st.queue_depth,
        "errors_total": st.errors_total,
    })
}

/// `/metrics` view: Prometheus text format (counters + gauges).
fn metrics_text(st: &ServerState, created: u64, now: u64) -> String {
    let uptime = now.saturating_sub(created);
    let mut s = String::new();
    let mut add = |name: &str, help: &str, kind: &str, value: String| {
        s.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n"));
    };
    add("inferdna2_up", "Always 1 while the server is responding", "gauge", "1".into());
    add("inferdna2_uptime_seconds", "Seconds since server start", "gauge", uptime.to_string());
    add("inferdna2_requests_total", "Completed generation requests", "counter", st.requests_total.to_string());
    add("inferdna2_errors_total", "Failed generation requests", "counter", st.errors_total.to_string());
    add("inferdna2_prompt_tokens_total", "Prompt tokens processed", "counter", st.prompt_tokens_total.to_string());
    add("inferdna2_cached_prompt_tokens_total", "Prompt tokens served from cached prefix", "counter", st.cached_prompt_tokens_total.to_string());
    add("inferdna2_generated_tokens_total", "Generated tokens", "counter", st.generated_tokens_total.to_string());
    add("inferdna2_queue_depth", "Queued generation requests", "gauge", st.queue_depth.to_string());
    add("inferdna2_cached_prefix_tokens", "Live KV token prefix length", "gauge", st.cached_prefix_tokens.to_string());
    add("inferdna2_snapshot_entries", "Retained prefix snapshots", "gauge", st.snapshot_entries.to_string());
    add("inferdna2_snapshot_bytes", "Bytes held by retained snapshots", "gauge", st.snapshot_bytes.to_string());
    add("inferdna2_snapshot_budget_bytes", "Snapshot pool byte budget", "gauge", st.snapshot_budget_bytes.to_string());
    add("inferdna2_snapshot_max", "Snapshot pool max entries", "gauge", st.snapshot_max.to_string());
    add("inferdna2_last_prompt_tokens", "Prompt tokens of the last request", "gauge", st.last_prompt_tokens.to_string());
    add("inferdna2_last_cached_prompt_tokens", "Cached prompt tokens of the last request", "gauge", st.last_cached_tokens.to_string());
    add("inferdna2_last_prefill_ms", "Prefill time of the last request (ms)", "gauge", format!("{:.3}", st.last_prefill_ms));
    add("inferdna2_last_decode_ms", "Decode time of the last request (ms)", "gauge", format!("{:.3}", st.last_decode_ms));
    s
}

fn send_error(stream: &mut TcpStream, code: u16, msg: &str) -> Result<(), String> {
    send_json(
        stream,
        code,
        &json!({"error": {"message": msg, "type": "invalid_request_error", "code": code}}),
    )
}

fn write_sse_head(stream: &mut TcpStream) -> Result<(), String> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    stream
        .write_all(head.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
}

fn write_sse(stream: &mut TcpStream, v: &Value) -> Result<(), String> {
    let s = format!("data: {}\n\n", serde_json::to_string(v).map_err(|e| e.to_string())?);
    stream
        .write_all(s.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write sse: {e}"))
}

fn handle_conn(mut stream: TcpStream, sh: &Shared) -> Result<(), String> {
    let Some(req) = read_request(&mut stream)? else {
        return Ok(());
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            send_text(&mut stream, 200, "text/html; charset=utf-8", include_str!("chat_ui.html"))
        }
        ("GET", "/health") => send_json(
            &mut stream,
            200,
            &json!({"status": "ok", "model": sh.model_id, "backend": "inferdna2"}),
        ),
        ("GET", "/v1/models") => {
            let data: Vec<Value> = sh
                .models
                .iter()
                .map(|id| {
                    json!({
                        "id": id, "object": "model", "created": sh.created,
                        "owned_by": "inferdna2"
                    })
                })
                .collect();
            send_json(&mut stream, 200, &json!({"object": "list", "data": data}))
        }
        ("GET", "/slots") => {
            let st = sh.state.lock().unwrap();
            send_json(&mut stream, 200, &slots_json(&st, &sh.model_id))
        }
        ("GET", "/metrics") => {
            let st = sh.state.lock().unwrap();
            let body = metrics_text(&st, sh.created, unix_now());
            send_text(&mut stream, 200, "text/plain; version=0.0.4; charset=utf-8", &body)
        }
        ("POST", "/v1/chat/completions") => handle_chat(&mut stream, sh, &req.body),
        ("POST", "/v1/completions") => handle_completions(&mut stream, sh, &req.body),
        ("OPTIONS", _) => {
            let head = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
            stream
                .write_all(head.as_bytes())
                .and_then(|_| stream.flush())
                .map_err(|e| format!("write: {e}"))
        }
        (m, p) => send_error(
            &mut stream,
            404,
            &format!("unknown route {m} {p} (try /health, /v1/models, /v1/chat/completions, /v1/completions, /slots, /metrics)"),
        ),
    }
}

// ------------------------------------------------------------------ request parsing

fn get_f32(v: &Value, k: &str) -> Option<f32> {
    v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32)
}
fn get_u32(v: &Value, k: &str) -> Option<u32> {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32)
}
fn get_bool(v: &Value, k: &str) -> Option<bool> {
    v.get(k).and_then(|x| x.as_bool())
}
fn get_str(v: &Value, k: &str) -> Option<String> {
    v.get(k).and_then(|x| x.as_str()).map(|s| s.to_string())
}

fn parse_stops(v: &Value) -> Vec<String> {
    match v.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_sampling(v: &Value) -> SamplingParams {
    let mut p = SamplingParams::default();
    p.temperature = get_f32(v, "temperature").unwrap_or(0.7);
    p.top_p = get_f32(v, "top_p").unwrap_or(0.8);
    p.top_k = get_u32(v, "top_k").unwrap_or(20);
    p.min_p = get_f32(v, "min_p").unwrap_or(0.0);
    p.repeat_penalty = get_f32(v, "repetition_penalty")
        .or_else(|| get_f32(v, "repeat_penalty"))
        .unwrap_or(1.0);
    p.presence_penalty = get_f32(v, "presence_penalty").unwrap_or(0.0);
    p.frequency_penalty = get_f32(v, "frequency_penalty").unwrap_or(0.0);
    p.seed = v
        .get("seed")
        .and_then(|x| x.as_u64())
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1)
        });
    // exact greedy when temperature is zero
    if p.temperature <= 0.0 {
        p.top_k = 0;
        p.top_p = 1.0;
        p.min_p = 0.0;
    }
    p
}

/// OpenAI `n` (number of choices); absent/null => 1, integer 1..=8 else 400.
fn parse_n(v: &Value) -> Result<usize, String> {
    let Some(nv) = v.get("n") else { return Ok(1) };
    if nv.is_null() {
        return Ok(1);
    }
    let n = nv.as_u64().ok_or("n must be an integer between 1 and 8")? as usize;
    if !(1..=8).contains(&n) {
        return Err("n must be an integer between 1 and 8".into());
    }
    Ok(n)
}

/// Aggregate `usage` for `n` choices: prompt tokens counted once, completion
/// tokens summed across choices, cached tokens from the first choice.
fn usage_of_many(results: &[GenResult]) -> Value {
    let prompt = results.first().map(|r| r.prompt_tokens).unwrap_or(0);
    let cached = results.first().map(|r| r.cached_tokens).unwrap_or(0);
    let completion: usize = results.iter().map(|r| r.tokens.len()).sum();
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached}
    })
}

fn parse_max_tokens(v: &Value, default_max: usize) -> usize {
    v.get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default_max)
}

fn parse_stop_ids(v: &Value) -> Vec<u32> {
    v.get("stop_token_ids")
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|n| n as u32))
                .collect()
        })
        .unwrap_or_default()
}

/// Parse `response_format`: absent/`text` = no constraint; `json_object` =
/// syntax-only JSON object (round 123); `json_schema` = schema-constrained
/// decoding (round 129, subset; compiled from the raw body so property
/// declaration order is preserved). Anything else is rejected 400.
fn parse_response_format(v: &Value, body: &[u8]) -> Result<ResponseFormat, String> {
    let Some(rf) = v.get("response_format") else {
        return Ok(ResponseFormat::Text);
    };
    if rf.is_null() {
        return Ok(ResponseFormat::Text);
    }
    let ty = rf
        .get("type")
        .and_then(|t| t.as_str())
        .ok_or("response_format.type is required")?;
    match ty {
        "text" => Ok(ResponseFormat::Text),
        "json_object" => Ok(ResponseFormat::JsonObject),
        "json_schema" => crate::json_grammar::parse_json_schema_format(body),
        other => Err(format!(
            "unsupported response_format.type '{other}' (use 'text', 'json_object' or 'json_schema')"
        )),
    }
}

/// Parse OpenAI `logit_bias`: object mapping token-id strings to additive
/// biases in `-100..=100`. Absent/null => empty; values outside range or
/// non-numeric keys/values are rejected 400. Sorted by token id for
/// deterministic application/tests.
fn parse_logit_bias(v: &Value) -> Result<Vec<(u32, f32)>, String> {
    let Some(lb) = v.get("logit_bias") else {
        return Ok(Vec::new());
    };
    if lb.is_null() {
        return Ok(Vec::new());
    }
    let obj = lb
        .as_object()
        .ok_or("logit_bias must be an object mapping token id to bias")?;
    let mut out = Vec::with_capacity(obj.len());
    for (k, val) in obj {
        let id: u32 = k
            .parse()
            .map_err(|_| format!("logit_bias key '{k}' must be a token id (u32)"))?;
        let b = val
            .as_f64()
            .ok_or_else(|| format!("logit_bias['{k}'] must be a number"))?;
        if !b.is_finite() || !(-100.0..=100.0).contains(&b) {
            return Err(format!("logit_bias['{k}'] must be within -100..100"));
        }
        out.push((id, b as f32));
    }
    out.sort_by_key(|(id, _)| *id);
    Ok(out)
}

fn build_params(
    v: &Value,
    sh: &Shared,
    json_object: bool,
    json_schema: Option<Arc<JsonSchema>>,
    logit_bias: Vec<(u32, f32)>,
) -> GenParams {
    let max_new = parse_max_tokens(v, sh.default_max_tokens);
    let sampling = parse_sampling(v);
    // Chat: `logprobs: true` + optional `top_logprobs: N` (0..20).
    // Completions: `logprobs: N` selects the N top alternatives (0 = off).
    let (mut logprobs, mut top_logprobs) = match v.get("logprobs") {
        Some(Value::Bool(b)) => (*b, 0usize),
        Some(Value::Number(n)) => {
            let k = n.as_u64().unwrap_or(0) as usize;
            (k > 0, k)
        }
        _ => (false, 0),
    };
    if let Some(k) = v.get("top_logprobs").and_then(|x| x.as_u64()) {
        top_logprobs = k as usize;
        if top_logprobs > 0 {
            logprobs = true;
        }
    }
    let top_logprobs = top_logprobs.min(20);
    GenParams {
        max_new,
        sampling,
        stop_strings: parse_stops(v),
        stop_token_ids: parse_stop_ids(v),
        stop_on_eos: true,
        logprobs,
        top_logprobs,
        prompt_logprobs: false,
        json_object,
        json_schema,
        logit_bias,
    }
}

/// Chat-completions `logprobs.content` entry for one generated token.
/// Shared by non-streaming [`chat_logprobs`] and streamed chunks so both emit
/// identical `token` / `logprob` / `bytes` / `top_logprobs` values.
fn chat_logprob_entry(lp: &TokenLogprob, decode: &dyn Fn(u32) -> String) -> Value {
    let top: Vec<Value> = lp
        .top
        .iter()
        .map(|(id, p)| {
            json!({
                "token": decode(*id),
                "logprob": p,
                "bytes": null
            })
        })
        .collect();
    json!({
        "token": decode(lp.token),
        "logprob": lp.logprob,
        "bytes": null,
        "top_logprobs": top
    })
}

/// Chat-completions `logprobs` object from per-token entries:
/// `{content:[{token,logprob,bytes,top_logprobs}]}`.
fn chat_logprobs_with(lps: &[TokenLogprob], decode: &dyn Fn(u32) -> String) -> Value {
    let content: Vec<Value> = lps.iter().map(|lp| chat_logprob_entry(lp, decode)).collect();
    json!({"content": content})
}

/// Chat-completions `logprobs` object for a finished non-streaming result.
fn chat_logprobs(r: &GenResult, tok: &Tokenizer) -> Value {
    chat_logprobs_with(&r.logprobs, &|id| tok.decode(&[id]))
}

/// Legacy completions `logprobs` object for a slice of token entries: parallel
/// `tokens` / `token_logprobs` / `top_logprobs` arrays (each `top_logprobs`
/// entry maps alternative token text to its logprob). Shared by non-streaming
/// [`completion_logprobs`] and streamed chunks.
fn completion_top_map(top: &[(u32, f32)], decode: &dyn Fn(u32) -> String) -> Value {
    let mut m = serde_json::Map::new();
    for (id, p) in top {
        m.insert(decode(*id), json!(p));
    }
    Value::Object(m)
}

fn completion_logprobs_with(lps: &[TokenLogprob], decode: &dyn Fn(u32) -> String) -> Value {
    let tokens: Vec<String> = lps.iter().map(|lp| decode(lp.token)).collect();
    let token_logprobs: Vec<f32> = lps.iter().map(|lp| lp.logprob).collect();
    let top: Vec<Value> = lps
        .iter()
        .map(|lp| completion_top_map(&lp.top, decode))
        .collect();
    json!({"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top})
}

/// Legacy completions `logprobs` object for a finished non-streaming result.
fn completion_logprobs(r: &GenResult, tok: &Tokenizer) -> Value {
    completion_logprobs_with(&r.logprobs, &|id| tok.decode(&[id]))
}

/// Prompt-position prefix of the legacy completions `logprobs` object for
/// `echo:true` + `logprobs` (round 134): parallel `tokens` /
/// `token_logprobs` / `top_logprobs` arrays aligned 1:1 with the prompt tokens.
///
/// Conventions (documented in `session.rs` and the r134 report):
/// - prompt token 0 has no preceding context: `token_logprobs[0]` and
///   `top_logprobs[0]` are `null` (its `tokens[0]` entry is still the decoded
///   prompt token text, so all three arrays stay the same length);
/// - prompt token `j >= 1` carries
///   `log_softmax(logits after token j-1)[prompt[j]]` and the same
///   `top_logprobs` object shape as generated tokens (`{}` when `top=0`);
/// - `tokens` entries are `decode(&[id])` like generated entries, while the
///   completion's `text` remains the raw prompt string echoed verbatim (for a
///   token-id prompt, `decode(prompt_ids)`).
fn completion_prompt_logprobs_with(
    prompt_ids: &[u32],
    prompt_lps: &[Option<TokenLogprob>],
    decode: &dyn Fn(u32) -> String,
) -> Value {
    let mut tokens: Vec<String> = Vec::with_capacity(prompt_ids.len());
    let mut token_logprobs: Vec<Value> = Vec::with_capacity(prompt_ids.len());
    let mut top: Vec<Value> = Vec::with_capacity(prompt_ids.len());
    for (j, &id) in prompt_ids.iter().enumerate() {
        tokens.push(decode(id));
        match prompt_lps.get(j).and_then(|e| e.as_ref()) {
            Some(lp) => {
                token_logprobs.push(json!(lp.logprob));
                top.push(completion_top_map(&lp.top, decode));
            }
            None => {
                token_logprobs.push(Value::Null);
                top.push(Value::Null);
            }
        }
    }
    json!({"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top})
}

/// Full legacy completions `logprobs` object for `echo:true` + `logprobs`:
/// prompt positions (see [`completion_prompt_logprobs_with`]) followed by the
/// generated-token positions (same entries as [`completion_logprobs_with`]).
/// All three arrays have `prompt_ids.len() + gen_lps.len()` entries; the
/// non-stream object equals the concatenation of the stream echo chunk's
/// prompt payload and the generated chunks' payloads.
fn completion_echo_logprobs_with(
    prompt_ids: &[u32],
    prompt_lps: &[Option<TokenLogprob>],
    gen_lps: &[TokenLogprob],
    decode: &dyn Fn(u32) -> String,
) -> Value {
    let mut tokens: Vec<String> = Vec::with_capacity(prompt_ids.len() + gen_lps.len());
    let mut token_logprobs: Vec<Value> = Vec::with_capacity(tokens.capacity());
    let mut top: Vec<Value> = Vec::with_capacity(tokens.capacity());
    for (j, &id) in prompt_ids.iter().enumerate() {
        tokens.push(decode(id));
        match prompt_lps.get(j).and_then(|e| e.as_ref()) {
            Some(lp) => {
                token_logprobs.push(json!(lp.logprob));
                top.push(completion_top_map(&lp.top, decode));
            }
            None => {
                token_logprobs.push(Value::Null);
                top.push(Value::Null);
            }
        }
    }
    for lp in gen_lps {
        tokens.push(decode(lp.token));
        token_logprobs.push(json!(lp.logprob));
        top.push(completion_top_map(&lp.top, decode));
    }
    json!({"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top})
}

/// `true` when prompt-position entries are usable for `prompt_ids`: exactly
/// one entry per prompt token, token 0 is `None` (no preceding context), and
/// every later entry is `Some` carrying the token it scored. Used as a
/// defensive check on the session result before emitting a response.
fn prompt_logprobs_align(prompt_ids: &[u32], prompt_lps: &[Option<TokenLogprob>]) -> bool {
    if prompt_lps.len() != prompt_ids.len() {
        return false;
    }
    for (j, &id) in prompt_ids.iter().enumerate() {
        match &prompt_lps[j] {
            None if j == 0 => {}
            Some(lp) if j > 0 && lp.token == id => {}
            _ => return false,
        }
    }
    true
}

/// Per-chunk streaming logprob state shared by the chat and completions SSE
/// loops. Each `Event::Token` is one generated token: it carries cumulative
/// visible text plus (when requested) that token's one [`TokenLogprob`] entry.
/// Entries are buffered whenever a token adds no visible text yet (stop-string
/// trim, or a multi-byte character held back as U+FFFD), then emitted with the
/// next content chunk, so streamed logprobs have exactly one entry per
/// generated token even when visible deltas merge or are held back.
#[derive(Default)]
struct StreamText {
    /// Last visible (held-back-FFFD-trimmed) cumulative text.
    prev: String,
    /// Logprob entries of generated tokens not yet emitted in a chunk.
    pending: Vec<TokenLogprob>,
}

impl StreamText {
    /// Fold one generated token's cumulative visible text and optional logprob
    /// entry. Returns the new visible delta, or `None` when this token adds no
    /// visible text yet (its logprob entry, if any, stays buffered).
    fn push(&mut self, visible: &str, logprob: Option<TokenLogprob>) -> Option<String> {
        let clean = crate::session::stream_visible(visible);
        let delta = crate::session::stream_delta(&self.prev, clean);
        self.prev = clean.to_string();
        if let Some(lp) = logprob {
            self.pending.push(lp);
        }
        if delta.is_empty() {
            None
        } else {
            Some(delta)
        }
    }

    /// Drain the entries that belong to the next emitted content chunk, in
    /// generation order.
    fn take_entries(&mut self) -> Vec<TokenLogprob> {
        std::mem::take(&mut self.pending)
    }

    /// Whether tokens were generated whose logprob entries still await a chunk.
    fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }
}

/// `choices[index]` for a chat content chunk carrying `delta` text and the
/// logprob entries of every generated token whose text first becomes visible
/// in it. When `want_logprobs` is false the chunk has no `logprobs` key
/// (unchanged legacy shape). `index` is the choice index (`0` for `n=1`, `i`
/// for the i-th of `n` streaming choices).
fn chat_stream_choice_at(
    index: usize,
    delta: &str,
    entries: &[TokenLogprob],
    decode: &dyn Fn(u32) -> String,
    want_logprobs: bool,
) -> Value {
    let mut choice = json!({
        "index": index,
        "delta": {"content": delta},
        "finish_reason": null
    });
    if want_logprobs {
        choice["logprobs"] = chat_logprobs_with(entries, decode);
    }
    choice
}

/// `choices[index]` for a chat content chunk (single-choice / `n=1` wrapper;
/// index 0).
fn chat_stream_choice(
    delta: &str,
    entries: &[TokenLogprob],
    decode: &dyn Fn(u32) -> String,
    want_logprobs: bool,
) -> Value {
    chat_stream_choice_at(0, delta, entries, decode, want_logprobs)
}

/// `choices[index]` for the role-only chat chunk that opens a choice's stream
/// (`delta: {"role":"assistant"}`; `logprobs: null` when logprobs requested so
/// the chunk carries the same keys as the content chunks that follow).
fn chat_stream_role_choice(index: usize, want_logprobs: bool) -> Value {
    let mut choice = json!({"index": index, "delta": {"role": "assistant"}, "finish_reason": null});
    if want_logprobs {
        choice["logprobs"] = Value::Null;
    }
    choice
}

/// `choices[index]` for a completions content chunk carrying `text` delta and
/// (when requested) the same `{tokens, token_logprobs, top_logprobs}` object
/// shape as non-streaming [`completion_logprobs`], for the tokens first
/// visible in this chunk. `index` is the choice index.
fn completion_stream_choice_at(
    index: usize,
    delta: &str,
    entries: &[TokenLogprob],
    decode: &dyn Fn(u32) -> String,
    want_logprobs: bool,
) -> Value {
    let mut choice = json!({
        "text": delta,
        "index": index,
        "logprobs": null,
        "finish_reason": null
    });
    if want_logprobs {
        choice["logprobs"] = completion_logprobs_with(entries, decode);
    }
    choice
}

/// `choices[index]` for a completions content chunk (single-choice / `n=1`
/// wrapper; index 0).
fn completion_stream_choice(
    delta: &str,
    entries: &[TokenLogprob],
    decode: &dyn Fn(u32) -> String,
    want_logprobs: bool,
) -> Value {
    completion_stream_choice_at(0, delta, entries, decode, want_logprobs)
}

fn think_of(v: &Value, default: bool) -> bool {
    if let Some(b) = get_bool(v, "enable_thinking") {
        return b;
    }
    if let Some(b) = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool())
    {
        return b;
    }
    default
}

fn submit(
    sh: &Shared,
    prompt: Vec<u32>,
    params: GenParams,
    image_ranges: Vec<(usize, Vec<f32>)>,
) -> Result<Receiver<Event>, String> {
    let (tx, rx) = mpsc::channel::<Event>();
    {
        sh.state.lock().unwrap().queue_depth += 1;
    }
    if let Err(e) = sh
        .job_tx
        .send(Job {
            prompt,
            params,
            image_ranges,
            tx,
        })
    {
        let _ = e;
        let mut st = sh.state.lock().unwrap();
        st.queue_depth = st.queue_depth.saturating_sub(1);
        return Err("generation worker stopped".to_string());
    }
    Ok(rx)
}

/// Consume a generation's event stream to completion, ignoring token events
/// (non-streaming, and buffered tool_choice enforcement attempts). Returns the
/// generation result or the generation/worker error.
fn collect_generation(rx: Receiver<Event>) -> Result<GenResult, String> {
    let mut result: Option<GenResult> = None;
    let mut err: Option<String> = None;
    for ev in rx {
        match ev {
            Event::PromptLogprobs(_) => {}
            Event::Token { .. } => {}
            Event::Done(r) => result = Some(r),
            Event::Error(e) => {
                err = Some(e);
                break;
            }
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    result.ok_or_else(|| "generation ended without a result".to_string())
}

fn usage_of(r: &GenResult) -> Value {
    json!({
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.tokens.len(),
        "total_tokens": r.prompt_tokens + r.tokens.len(),
        "prompt_tokens_details": {"cached_tokens": r.cached_tokens}
    })
}

// ------------------------------------------------------------------ chat completions

/// Decode an OpenAI `image_url` value: base64 `data:` URL, `file://`, or a
/// local filesystem path (HTTP fetch is deliberately not supported server-side).
fn image_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err("malformed data: URL (missing comma)".into());
        };
        if !meta.contains(";base64") {
            return Err(format!(
                "image data URL must be base64-encoded (got '{meta}')"
            ));
        }
        use base64::Engine as _;
        return base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .map_err(|e| format!("bad base64 image data: {e}"));
    }
    let path: String = if let Some(p) = url.strip_prefix("file://") {
        let p = if p.len() >= 3
            && p.as_bytes()[0] == b'/'
            && p.as_bytes()[1].is_ascii_alphabetic()
            && p.as_bytes()[2] == b':'
            && cfg!(windows)
        {
            &p[1..]
        } else {
            p
        };
        p.to_string()
    } else if url.contains("://") {
        return Err(
            "image_url must be a data: base64 URL, file:// URL, or local path (HTTP fetch not supported)"
                .into(),
        );
    } else {
        url.to_string()
    };
    std::fs::read(&path).map_err(|e| format!("read image '{path}': {e}"))
}

fn image_from_url(sh: &Shared, url: &str) -> Result<Arc<VisionEmbeddings>, String> {
    let vision = sh
        .vision
        .as_ref()
        .ok_or("image input requires `serve --mmproj <mmproj.gguf>`")?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    url.hash(&mut hasher);
    let key = (url.len(), hasher.finish());
    if let Some(hit) = sh
        .image_cache
        .lock()
        .map_err(|_| "image cache poisoned".to_string())?
        .get(&key)
    {
        srv_log!("[serve] image cache hit ({} chars)", url.len());
        return Ok(hit.clone());
    }
    let bytes = image_url_bytes(url)?;
    let (rgb, w, h) = decode_image_bytes(&bytes)?;
    let t0 = Instant::now();
    let emb = Arc::new(vision.encode_rgb(&rgb, w, h, sh.image_max_tokens)?);
    srv_log!(
        "[serve] image {}x{} -> {} emb ({} dims) in {:.1} s",
        w,
        h,
        emb.n_out,
        vision.dims(),
        t0.elapsed().as_secs_f64()
    );
    let mut cache = sh
        .image_cache
        .lock()
        .map_err(|_| "image cache poisoned".to_string())?;
    if cache.len() >= 8 {
        cache.clear();
    }
    cache.insert(key, emb.clone());
    Ok(emb)
}

// ------------------------------------------------------------------ tools / function calling

/// Parsed tool call extracted from generated assistant text, before OpenAI
/// wire encoding.
#[derive(Debug, Clone, PartialEq)]
struct ParsedToolCall {
    name: String,
    arguments: Value,
}

impl ParsedToolCall {
    /// OpenAI's wire form: `function.arguments` is a JSON-encoded string.
    fn arguments_string(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_else(|_| "{}".into())
    }
}

/// A generated assistant response that contains tool-call markup: the parsed
/// calls plus any non-empty prose outside the `<tool_call>` blocks (trimmed,
/// pieces joined with `\n`). The raw markup is never part of `content`; pure
/// markup gives `content: None` (wire `content: null`).
#[derive(Debug, Clone, PartialEq)]
struct ParsedToolCalls {
    calls: Vec<ParsedToolCall>,
    content: Option<String>,
}

/// Validated request `tool_choice` values (OpenAI: `"auto"`, `"none"`,
/// `"required"`, or `{"type":"function","function":{"name":...}}`).
#[derive(Debug, Clone, PartialEq)]
enum ToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

/// Validate request `tools` (OpenAI array of function tools). Absent/null ->
/// empty. Only `type:"function"` entries with a non-empty `function.name` and
/// an optional object `function.parameters` are accepted; the original tool
/// objects are passed through to the chat template unchanged.
fn parse_tools(v: &Value) -> Result<Vec<Value>, String> {
    let Some(tv) = v.get("tools") else {
        return Ok(Vec::new());
    };
    if tv.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = tv.as_array() else {
        return Err("'tools' must be an array of function tool objects".into());
    };
    let mut tools = Vec::with_capacity(arr.len());
    for (i, t) in arr.iter().enumerate() {
        let Some(obj) = t.as_object() else {
            return Err(format!("tools[{i}] must be an object"));
        };
        let ty = obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
        if ty != "function" {
            return Err(format!(
                "tools[{i}].type must be 'function' (only function tools are supported)"
            ));
        }
        let Some(func) = obj.get("function").and_then(|x| x.as_object()) else {
            return Err(format!("tools[{i}].function must be an object"));
        };
        match func.get("name").and_then(|x| x.as_str()) {
            Some(n) if !n.trim().is_empty() => {}
            _ => return Err(format!("tools[{i}].function.name must be a non-empty string")),
        }
        if let Some(p) = func.get("parameters") {
            if !p.is_null() && !p.is_object() {
                return Err(format!(
                    "tools[{i}].function.parameters must be a JSON object"
                ));
            }
        }
        tools.push(t.clone());
    }
    Ok(tools)
}

/// Validate request `tool_choice` against the supplied `tools`. `none`
/// disables tool rendering/parsing (equivalent to no tools); `auto` and
/// `required` use the tools; a function object must name one of the supplied
/// tools. `required`/function objects require a non-empty `tools` array.
fn parse_tool_choice(v: &Value, tools: &[Value]) -> Result<ToolChoice, String> {
    let Some(tc) = v.get("tool_choice") else {
        return Ok(ToolChoice::Auto);
    };
    if tc.is_null() {
        return Ok(ToolChoice::Auto);
    }
    if let Some(s) = tc.as_str() {
        return match s {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => {
                if tools.is_empty() {
                    Err("tool_choice 'required' requires a non-empty 'tools' array".into())
                } else {
                    Ok(ToolChoice::Required)
                }
            }
            other => Err(format!(
                "unsupported tool_choice '{other}' (use 'auto', 'none', 'required', or a function object)"
            )),
        };
    }
    let Some(obj) = tc.as_object() else {
        return Err("'tool_choice' must be a string or object".into());
    };
    let ty = obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
    if ty != "function" {
        return Err("tool_choice object must have type 'function'".into());
    }
    let name = obj
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        return Err("tool_choice.function.name must be a non-empty string".into());
    }
    if tools.is_empty() {
        return Err("tool_choice function requires a non-empty 'tools' array".into());
    }
    let known = tools
        .iter()
        .any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) == Some(name));
    if !known {
        return Err(format!(
            "tool_choice function '{name}' is not one of the provided tools"
        ));
    }
    Ok(ToolChoice::Function(name.to_string()))
}

/// Tools are active for rendering/parsing unless absent or `tool_choice:"none"`.
fn tools_enabled(tools: &[Value], choice: &ToolChoice) -> bool {
    !tools.is_empty() && !matches!(choice, ToolChoice::None)
}

// ------------------------------------------------------------------ tool_choice enforcement
//
// Round 133: `tool_choice:"required"` and a named function object are now
// enforced (previously validated only and passed to the template). The engine
// exposes no per-step tool-call grammar hook, so enforcement is
// prompt + validate + bounded retry:
//   * attempt 0 renders the request exactly as `tool_choice:"auto"` would;
//   * if the parsed response does not satisfy the choice, retry (up to
//     `TOOL_ENFORCE_ATTEMPTS` total) with a directive appended to the last
//     user message telling the model which tool call is mandatory;
//   * on exhaustion a clear error is returned: non-streaming -> 500 JSON error;
//     streaming -> SSE error event (then `[DONE]`, no finish/usage chunk).
// `required` = at least one call and every emitted call must name one of the
// supplied tools; named function = at least one call and every emitted call
// must be that function. `auto` / `none` / absent are unchanged (no retries).
// Streaming `auto` with tools stays incremental; enforced streaming buffers
// each attempt and emits the parsed chunks only after validation, because a
// retry cannot retract SSE deltas already written.

/// Total attempts for an enforced `tool_choice` (attempt 0 + two nudged retries).
const TOOL_ENFORCE_ATTEMPTS: usize = 3;

/// Whether `tool_choice` demands a tool call (`required` or a named function).
fn tool_choice_enforced(choice: &ToolChoice) -> bool {
    matches!(choice, ToolChoice::Required | ToolChoice::Function(_))
}

/// User-turn directive appended for enforcement attempt `attempt` (>= 1).
fn tool_choice_directive(choice: &ToolChoice, attempt: usize) -> String {
    match choice {
        ToolChoice::Required => {
            if attempt <= 1 {
                "[Tool choice: required] You must call one of the available tools now. Do not answer in plain text; respond only with a tool call in the required format.".to_string()
            } else {
                "[Tool choice: required - mandatory] Do not write a normal answer. Your entire response must be a tool call. Call one of the available tools now.".to_string()
            }
        }
        ToolChoice::Function(name) => {
            if attempt <= 1 {
                format!(
                    "[Tool choice: required] You must call the function `{name}` now, and no other function. Do not answer in plain text; respond only with a tool call to `{name}` in the required format."
                )
            } else {
                format!(
                    "[Tool choice: required - mandatory] Your response must be a single tool call to the function `{name}`. Do not call any other function and do not write a normal answer. Call `{name}` now."
                )
            }
        }
        _ => String::new(),
    }
}

fn tool_name(t: &Value) -> Option<&str> {
    t.get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
}

/// Validate an enforced `tool_choice` against the parsed response.
fn check_tool_choice(
    choice: &ToolChoice,
    tools: &[Value],
    parsed: Option<&ParsedToolCalls>,
) -> Result<(), String> {
    match choice {
        ToolChoice::Auto | ToolChoice::None => Ok(()),
        ToolChoice::Required => {
            let Some(p) = parsed else {
                return Err("no tool call was emitted".into());
            };
            if p.calls.is_empty() {
                return Err("no tool call was emitted".into());
            }
            let known: Vec<&str> = tools.iter().filter_map(tool_name).collect();
            for c in &p.calls {
                if !known.contains(&c.name.as_str()) {
                    return Err(format!(
                        "emitted unknown tool '{}' (available: {})",
                        c.name,
                        known.join(", ")
                    ));
                }
            }
            Ok(())
        }
        ToolChoice::Function(name) => {
            let Some(p) = parsed else {
                return Err(format!("no tool call was emitted (expected '{name}')"));
            };
            if p.calls.is_empty() {
                return Err(format!("no tool call was emitted (expected '{name}')"));
            }
            for c in &p.calls {
                if c.name != *name {
                    return Err(format!(
                        "emitted tool '{}' instead of the required function '{name}'",
                        c.name
                    ));
                }
            }
            Ok(())
        }
    }
}

/// Clear error after all enforcement attempts failed.
fn tool_enforce_error(choice: &ToolChoice, attempts: usize, last_reason: &str) -> String {
    match choice {
        ToolChoice::Function(name) => format!(
            "tool_choice function '{name}' was not satisfied after {attempts} attempts (last failure: {last_reason})"
        ),
        _ => format!(
            "tool_choice 'required' was not satisfied after {attempts} attempts (last failure: {last_reason})"
        ),
    }
}

/// One completed enforcement attempt. `visibles` holds the cumulative visible
/// text of every generated token (only collected for the streaming path, to
/// replay the tool parser after validation).
struct EnforcedAttempt {
    result: GenResult,
    visibles: Vec<String>,
}

/// Run an enforced `tool_choice`: generate `prompts[0]` (the normal prompt),
/// validate, and retry subsequent prompt variants (directive-nudged) up to
/// `prompts.len()` attempts. Returns the first valid attempt and its non-stream
/// parse, or a clear error (exhaustion, generation/worker error).
fn run_enforced_tool_choice(
    sh: &Shared,
    prompts: &[(Vec<u32>, Vec<(usize, Vec<f32>)>)],
    params: &GenParams,
    tools: &[Value],
    choice: &ToolChoice,
    collect_visibles: bool,
) -> Result<(EnforcedAttempt, Option<ParsedToolCalls>), String> {
    let mut last_reason = String::from("no attempt was made");
    for (attempt, (prompt, image_ranges)) in prompts.iter().enumerate() {
        let rx = submit(sh, prompt.clone(), params.clone(), image_ranges.clone())?;
        let mut visibles: Vec<String> = Vec::new();
        let mut result: Option<GenResult> = None;
        let mut err: Option<String> = None;
        for ev in rx {
            match ev {
                Event::PromptLogprobs(_) => {}
                Event::Token { text, .. } => {
                    if collect_visibles {
                        visibles.push(text);
                    }
                }
                Event::Done(r) => result = Some(r),
                Event::Error(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = err {
            return Err(format!(
                "generation failed during tool_choice enforcement: {e}"
            ));
        }
        let Some(r) = result else {
            return Err(
                "generation ended without a result during tool_choice enforcement".into(),
            );
        };
        let parsed = parse_tool_response(&r.text);
        if let Err(reason) = check_tool_choice(choice, tools, parsed.as_ref()) {
            if !sh.quiet {
                srv_log!(
                    "[serve] tool_choice enforcement: attempt {}/{} failed ({}); retrying",
                    attempt + 1,
                    prompts.len(),
                    reason
                );
            }
            last_reason = reason;
            continue;
        }
        if collect_visibles {
            let events = tool_stream_events_for_generation(&visibles, &r.text);
            let streamed = event_call_names(&events);
            let parsed_names: Vec<&str> = parsed
                .as_ref()
                .map(|p| p.calls.iter().map(|c| c.name.as_str()).collect())
                .unwrap_or_default();
            if streamed != parsed_names {
                last_reason = format!(
                    "the streaming parser emitted calls {streamed:?} but the response parse found {parsed_names:?}"
                );
                if !sh.quiet {
                    srv_log!(
                        "[serve] tool_choice enforcement: attempt {}/{} stream parse mismatch ({}); retrying",
                        attempt + 1,
                        prompts.len(),
                        last_reason
                    );
                }
                continue;
            }
        }
        return Ok((EnforcedAttempt { result: r, visibles }, parsed));
    }
    Err(tool_enforce_error(choice, prompts.len(), &last_reason))
}

/// Parse assistant message `tool_calls` (OpenAI array) into [`ToolCall`]s for
/// template replay. `arguments` is normally a JSON-encoded string; valid JSON
/// is parsed so templates can iterate it as a mapping, while non-JSON strings
/// are preserved verbatim (Qwen3 renders string arguments as-is).
fn parse_message_tool_calls(m: &Value, i: usize) -> Result<Vec<ToolCall>, String> {
    let Some(arr) = m.get("tool_calls").and_then(|x| x.as_array()) else {
        return Err(format!("messages[{i}].tool_calls must be an array"));
    };
    let mut out = Vec::with_capacity(arr.len());
    for (j, tc) in arr.iter().enumerate() {
        let Some(obj) = tc.as_object() else {
            return Err(format!(
                "messages[{i}].tool_calls[{j}] must be an object"
            ));
        };
        let id = match obj.get("id") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(_) => {
                return Err(format!(
                    "messages[{i}].tool_calls[{j}].id must be a string"
                ))
            }
        };
        let kind = match obj.get("type") {
            None | Some(Value::Null) => "function".to_string(),
            Some(Value::String(s)) if s == "function" => s.clone(),
            Some(Value::String(s)) => {
                return Err(format!(
                    "messages[{i}].tool_calls[{j}].type '{s}' is not supported (only 'function')"
                ))
            }
            Some(_) => {
                return Err(format!(
                    "messages[{i}].tool_calls[{j}].type must be 'function'"
                ))
            }
        };
        let func = obj
            .get("function")
            .and_then(|x| x.as_object())
            .ok_or_else(|| {
                format!("messages[{i}].tool_calls[{j}].function must be an object")
            })?;
        let name = func
            .get("name")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if name.is_empty() {
            return Err(format!(
                "messages[{i}].tool_calls[{j}].function.name must be a non-empty string"
            ));
        }
        let arguments = match func.get("arguments") {
            None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
            Some(Value::String(s)) => {
                let t = s.trim();
                if t.is_empty() {
                    Value::Object(serde_json::Map::new())
                } else {
                    match serde_json::from_str::<Value>(t) {
                        Ok(v) => v,
                        // Not valid JSON: keep the raw string so Qwen3's
                        // `arguments is string` branch renders it verbatim.
                        Err(_) => Value::String(s.clone()),
                    }
                }
            }
            Some(other) => other.clone(),
        };
        out.push(ToolCall {
            id,
            kind,
            function: FunctionCall { name, arguments },
        });
    }
    Ok(out)
}

/// Parse tool calls from generated assistant text. Recognized markup:
///
///  * Qwen3 / JSON form:
///    `<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>`
///    (`arguments` may be a JSON object or a JSON-encoded string; a missing
///    arguments field means `{}`; an OpenAI-style `{"function":{...}}` wrapper
///    and a JSON array of calls are also accepted).
///  * Qwen3.5 / Qwen4 XML form:
///    `<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>`
///    (one or more `<function=...>` blocks; object/array parameter values are
///    parsed as JSON, other values stay strings).
///
/// Multiple `<tool_call>` blocks are supported. Text outside the blocks is
/// prose: non-empty trimmed pieces are preserved as
/// [`ParsedToolCalls::content`] and the blocks themselves are removed. An
/// optional leading `...` block is ignored (as before). If any
/// `<tool_call>` block is malformed (or no block parses) the whole parse fails
/// (`None`) and the caller leaves the raw generation as plain content.
fn parse_tool_response(text: &str) -> Option<ParsedToolCalls> {
    let mut scan = text.trim();
    // Thinking-enabled Qwen3 generations may end reasoning with `</think>`
    // before the tool-call section; drop the reasoning prefix in that case
    // only (the prose after `</think>` before the first block is kept).
    if let Some(pos) = scan.rfind("</think>") {
        let after = scan[pos + "</think>".len()..].trim();
        if after.contains("<tool_call>") {
            scan = after;
        }
    }
    let mut rest = scan;
    let mut calls = Vec::new();
    let mut prose: Vec<&str> = Vec::new();
    loop {
        match rest.find("<tool_call>") {
            None => {
                prose.push(rest);
                break;
            }
            Some(open) => {
                prose.push(&rest[..open]);
                let after_open = &rest[open + "<tool_call>".len()..];
                let (body, after_close) = after_open.split_once("</tool_call>")?;
                calls.extend(parse_tool_call_body(body.trim())?);
                rest = after_close;
            }
        }
    }
    if calls.is_empty() {
        return None;
    }
    let content = {
        let pieces: Vec<&str> = prose
            .iter()
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();
        if pieces.is_empty() {
            None
        } else {
            Some(pieces.join("\n"))
        }
    };
    Some(ParsedToolCalls { calls, content })
}

/// Parsed tool calls only (prose ignored); thin wrapper over
/// [`parse_tool_response`] kept for the call-parsing tests.
fn parse_tool_calls(text: &str) -> Option<Vec<ParsedToolCall>> {
    parse_tool_response(text).map(|p| p.calls)
}

/// Body of one `<tool_call>...</tool_call>` block: JSON (object/array) or the
/// Qwen3.5/Qwen4 `<function=...>` XML form.
fn parse_tool_call_body(body: &str) -> Option<Vec<ParsedToolCall>> {
    if body.starts_with('{') || body.starts_with('[') {
        let v: Value = serde_json::from_str(body).ok()?;
        match &v {
            Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(parse_json_tool_call(item)?);
                }
                if out.is_empty() {
                    None
                } else {
                    Some(out)
                }
            }
            _ => Some(vec![parse_json_tool_call(&v)?]),
        }
    } else if body.starts_with("<function=") {
        parse_xml_tool_calls(body)
    } else {
        None
    }
}

/// One JSON tool call: `{"name": "...", "arguments": ...}` (or nested in
/// `function`).
fn parse_json_tool_call(v: &Value) -> Option<ParsedToolCall> {
    let obj = v.as_object()?;
    let func = match obj.get("function") {
        Some(Value::Object(f)) => f,
        _ => obj,
    };
    let name = func.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match func.get("arguments").or_else(|| func.get("parameters")) {
        None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                Value::Object(serde_json::Map::new())
            } else {
                // A string-valued `arguments` must itself be valid JSON.
                serde_json::from_str::<Value>(t).ok()?
            }
        }
        Some(other) => other.clone(),
    };
    Some(ParsedToolCall {
        name: name.to_string(),
        arguments,
    })
}

/// Qwen3.5 / Qwen4 XML tool-call body:
/// `<function=name><parameter=key>value</parameter>...</function>` (multiple
/// functions per block allowed). Parameter values are stripped of the single
/// leading/trailing newline the template adds; objects/arrays that parse as
/// JSON become structured values, everything else stays a string.
fn parse_xml_tool_calls(body: &str) -> Option<Vec<ParsedToolCall>> {
    let mut rest = body.trim();
    let mut out = Vec::new();
    while !rest.is_empty() {
        let after = rest.strip_prefix("<function=")?;
        let (name, after_name) = after.split_once('>')?;
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        let (inner, after_fn) = after_name.split_once("</function>")?;
        let mut args = serde_json::Map::new();
        let mut r = inner.trim();
        while !r.is_empty() {
            let after_p = r.strip_prefix("<parameter=")?;
            let (key, after_key) = after_p.split_once('>')?;
            let key = key.trim();
            if key.is_empty() {
                return None;
            }
            let (val, after_val) = after_key.split_once("</parameter>")?;
            let mut v = val;
            v = v.strip_prefix('\n').unwrap_or(v);
            v = v.strip_suffix('\n').unwrap_or(v);
            v = v.strip_suffix('\r').unwrap_or(v);
            let parsed = if (v.starts_with('{') && v.ends_with('}'))
                || (v.starts_with('[') && v.ends_with(']'))
            {
                serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()))
            } else {
                Value::String(v.to_string())
            };
            args.insert(key.to_string(), parsed);
            r = after_val.trim_start();
        }
        out.push(ParsedToolCall {
            name: name.to_string(),
            arguments: Value::Object(args),
        });
        rest = after_fn.trim_start();
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// OpenAI wire id for a tool call: `call_<stamp:016x><index:04x>`. The `stamp`
/// distinguishes calls across responses; the index distinguishes multiple
/// calls in one response (global across blocks).
fn tool_call_id(stamp_us: u128, index: usize) -> String {
    format!("call_{:016x}{:04x}", stamp_us, index)
}

/// OpenAI wire encoding of parsed tool calls. `stamp_us` distinguishes calls
/// across responses; the index distinguishes multiple calls in one response.
fn tool_calls_json(calls: &[ParsedToolCall], stamp_us: u128) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            json!({
                "id": tool_call_id(stamp_us, i),
                "type": "function",
                "function": {
                    "name": &c.name,
                    "arguments": c.arguments_string(),
                }
            })
        })
        .collect()
}

// ------------------------------------------------------------------ tool-call-turn token-id history
//
// Round 133: extend assistant token-id history to tool-call turns for Qwen4
// (`qwen4exp`, effort off, the serve default). Qwen4 renders an assistant turn
// as `assistant\n thinking` + effort-off `</think>` + content + rendered
// tool-call markup + `<|im_end|>`, and the preceding generation prompt ended
// with the same `assistant\n thinking` + `</think>`. Recording the exact raw
// generated ids (prose + markup as the model emitted them) lets the next
// request splice them back at the assistant content position, so prefix reuse
// can extend through the whole tool call (the template's re-rendered XML /
// JSON arguments differ textually from the generated tokens). Only our own
// generations are replayed: the key is the canonical `(content, calls)` pair,
// so a caller-edited assistant message never matches.
//
// Deliberately not enabled for other families: Qwen3 non-think generation
// prompts append a think scaffold (`\n\n`) that history rendering omits, and
// thinking-mode generations start from `assistant\n` + `` while history
// renders `assistant\n` + `  r` + content, so raw ids would not splice
// safely. Think-enabled turns are therefore never recorded (effort off only).

/// Append the enforcement directive to the last `user` message (or add one) so
/// the retry prompt keeps the rest of the conversation unchanged.
fn messages_with_directive(msgs: &[ChatMessage], directive: &str) -> Vec<ChatMessage> {
    let mut out = msgs.to_vec();
    if let Some(last_user) = out.iter_mut().rev().find(|m| m.role == "user") {
        last_user.content.push_str("\n\n");
        last_user.content.push_str(directive);
    } else {
        out.push(ChatMessage {
            role: "user".into(),
            content: directive.to_string(),
            ..Default::default()
        });
    }
    out
}

/// Canonical key for a tool-call assistant turn: prose content plus the
/// ordered `(name, canonical arguments)` pairs. Call ids are ignored because
/// the Qwen4 template never renders them.
fn tool_history_key(content: &str, calls: &[(String, Value)]) -> String {
    let pairs: Vec<Value> = calls
        .iter()
        .map(|(name, args)| json!([name, args]))
        .collect();
    serde_json::to_string(&json!({"content": content, "calls": pairs})).unwrap_or_default()
}

fn parsed_tool_history_key(p: &ParsedToolCalls) -> String {
    let calls: Vec<(String, Value)> = p
        .calls
        .iter()
        .map(|c| (c.name.clone(), c.arguments.clone()))
        .collect();
    tool_history_key(p.content.as_deref().unwrap_or(""), &calls)
}

fn message_tool_history_key(m: &ChatMessage) -> String {
    let calls: Vec<(String, Value)> = m
        .tool_calls
        .iter()
        .map(|c| (c.function.name.clone(), c.function.arguments.clone()))
        .collect();
    tool_history_key(&m.content, &calls)
}

fn tool_history_sentinel(nonce: u64, index: usize) -> String {
    format!("\u{E000}DSHTOOL{nonce}_{index}\u{E001}")
}

/// `true` if `candidate` occurs in any serialized field of `m` (content, role,
/// name, tool-call ids/names/arguments). Mirrors `history.rs`'s collision check.
fn sentinel_in_message(candidate: &str, m: &ChatMessage) -> bool {
    m.role.contains(candidate)
        || m.content.contains(candidate)
        || m.name.as_deref().is_some_and(|s| s.contains(candidate))
        || m
            .tool_call_id
            .as_deref()
            .is_some_and(|s| s.contains(candidate))
        || m.tool_calls.iter().any(|tc| {
            tc.id.contains(candidate)
                || tc.kind.contains(candidate)
                || tc.function.name.contains(candidate)
                || tc.function.arguments.to_string().contains(candidate)
        })
}

/// Whether clearing `msgs[i].tool_calls` leaves the Qwen4 template's
/// tool-result ordering unchanged. The template sorts a contiguous run of
/// `tool` messages after an assistant call by matching `tool_call_id` against
/// the assistant's call ids; if any id is missing/unmatched it keeps the
/// original order (which is also what happens once `tool_calls` is cleared).
/// Reordering only differs when every following tool message resolves and the
/// matched positions are not already non-decreasing; skip the rewrite then.
fn tool_history_order_safe(msgs: &[ChatMessage], i: usize) -> bool {
    let call_ids: Vec<&str> = msgs[i].tool_calls.iter().map(|c| c.id.as_str()).collect();
    let mut last_pos: Option<usize> = None;
    let mut j = i + 1;
    while j < msgs.len() && msgs[j].role == "tool" {
        let Some(cid) = msgs[j].tool_call_id.as_deref() else {
            return true;
        };
        let Some(pos) = call_ids.iter().position(|id| *id == cid) else {
            return true;
        };
        if let Some(prev) = last_pos {
            if pos < prev {
                return false;
            }
        }
        last_pos = Some(pos);
        j += 1;
    }
    true
}

/// Replace matched assistant tool-call turns with private-use sentinels and
/// append overrides that splice the recorded raw generated ids back in (see
/// [`maybe_record_tool_history`]). Unlike plain assistant history, tool-call
/// turns are rewritten anywhere except as the final message: the common
/// tool-result follow-up `[user, assistant(tool_calls), tool]` has the
/// assistant call after the last `user`, and replaying the raw generated
/// markup there extends the cached prefix through the whole tool call. Only
/// assistant messages with non-empty `tool_calls`, no images, a recorded key
/// match, and a template-order-safe tool-result run are rewritten; the
/// sentinels are verified absent from every field of every message (including
/// plain-history sentinels already inserted).
fn sanitize_tool_history(
    history: &TokenHistory,
    msgs: &mut Vec<ChatMessage>,
    overrides: &mut Vec<(String, Vec<u32>)>,
) {
    if !history.is_enabled() || msgs.is_empty() {
        return;
    }
    let mut cands: Vec<(usize, Vec<u32>)> = Vec::new();
    for i in 0..msgs.len().saturating_sub(1) {
        let m = &msgs[i];
        if m.role != "assistant" || m.tool_calls.is_empty() || m.images != 0 {
            continue;
        }
        if !tool_history_order_safe(msgs, i) {
            continue;
        }
        let key = message_tool_history_key(m);
        if let Some(ids) = history.lookup(&key) {
            if !ids.is_empty() {
                cands.push((i, ids));
            }
        }
    }
    if cands.is_empty() {
        return;
    }
    let mut nonce: u64 = 0;
    loop {
        let collides = cands.iter().enumerate().any(|(k, _)| {
            let cand = tool_history_sentinel(nonce, k);
            msgs.iter().any(|m| sentinel_in_message(&cand, m))
        });
        if !collides {
            break;
        }
        nonce = nonce.wrapping_add(1);
    }
    for (k, (i, ids)) in cands.into_iter().enumerate() {
        let sentinel = tool_history_sentinel(nonce, k);
        msgs[i].content = sentinel.clone();
        msgs[i].tool_calls.clear();
        overrides.push((sentinel, ids));
    }
}

/// Remember the raw generated token ids of a plain assistant reply (no tool
/// calls) for later plain-history prefix reuse. Used for plain chat and for
/// prose-only replies inside tool-active requests (the tool-call turns
/// themselves go through [`maybe_record_tool_history`]).
fn record_plain_history(sh: &Shared, r: &GenResult, history_dbg: bool) {
    if let Some(ids) = derive_content_ids(&sh.tok, &r.tokens, &r.text, &r.finish_reason) {
        if history_dbg {
            let re = sh.tok.encode(&r.text);
            srv_log!(
                "[history] record: ids={} reencode={} equal={} content={:?}",
                ids.len(),
                re.len(),
                ids == re,
                r.text
            );
        }
        sh.history.record(&r.text, &ids);
    }
}

/// Remember the raw generated token ids of a tool-call assistant turn for
/// later prefix reuse. `eligible` is computed by the caller (tools active,
/// non-thinking single choice, no images/stop strings). The response must
/// parse into tool calls, the raw text must be recoverable exactly from the
/// generated tokens (no truncated stop text), and — for streamed responses —
/// the calls emitted by the streaming parser must match the non-stream parse.
fn maybe_record_tool_history(
    sh: &Shared,
    r: &GenResult,
    eligible: bool,
    streamed_calls: Option<&[String]>,
) {
    if !eligible || !sh.tool_history.is_enabled() {
        return;
    }
    let Some(p) = parse_tool_response(&r.text) else {
        return;
    };
    if p.calls.is_empty() {
        return;
    }
    if let Some(names) = streamed_calls {
        let parsed_names: Vec<&str> = p.calls.iter().map(|c| c.name.as_str()).collect();
        let streamed: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        if streamed != parsed_names {
            return;
        }
    }
    // `derive_content_ids` with a non-tool finish reason accepts exact
    // decode(tokens) == text or a trailing EOS/EOT bookkeeping tail.
    let Some(ids) = derive_content_ids(&sh.tok, &r.tokens, &r.text, "stop") else {
        return;
    };
    let key = parsed_tool_history_key(&p);
    if std::env::var_os("INF_TOKEN_HISTORY_DEBUG").is_some() {
        srv_log!(
            "[history] record tool: ids={} key={} content={:?} calls={}",
            ids.len(),
            key,
            r.text,
            p.calls.len()
        );
    }
    sh.tool_history.record(&key, &ids);
}

// ------------------------------------------------------------------ thinking-turn history (round 134)
//
// Qwen3 thinking-mode turns: the generation prompt with `enable_thinking=true`
// ends at `<|im_start|>assistant\n` and the model generates the full raw turn
// (`` + reasoning + `` + answer). History rendering strips the
// reasoning (`assistant\n` + answer), so text re-encoding loses the reasoning
// tokens and prefix reuse stops at the assistant header. Recording the raw
// full-turn ids keyed by the full generated text lets the next thinking
// request replace the assistant content with a sentinel and splice the raw ids
// back in: the history span becomes `assistant\n` + raw generated ids (the
// exact generation prefix + tokens), so reuse extends through the whole think
// turn; the template's `<|im_end|>` is then prefilled normally.
//
// Strict gating: recorded only for thinking requests (no tools, single choice,
// no images/stop strings); replayed only when the current request also has
// thinking enabled and no tools; exact content match only; assistant messages
// strictly before the last user message only; the map is enabled only for
// qwen3/qwen3moe (Qwen3 0.6B and Qwen3-30B-A3B templates are byte-identical).
// Qwen4 effort-high and Qwen3.5 history render `assistant\n` + think scaffold
// before the content position, which a content splice cannot reproduce, so
// they stay excluded (see r134 report).

/// Remember the raw full-turn generated token ids of a thinking-mode assistant
/// reply (including hidden reasoning) for later prefix reuse. `eligible` is
/// computed by the caller (`think`, no tools, `n==1`, no images/stop strings).
fn maybe_record_think_history(sh: &Shared, r: &GenResult, eligible: bool, history_dbg: bool) {
    if !eligible || !sh.think_history.is_enabled() || r.text.is_empty() {
        return;
    }
    let Some(ids) = derive_content_ids(&sh.tok, &r.tokens, &r.text, &r.finish_reason) else {
        return;
    };
    if ids.is_empty() {
        return;
    }
    if history_dbg {
        let re = sh.tok.encode(&r.text);
        srv_log!(
            "[history] record think: ids={} reencode={} equal={} content={:?}",
            ids.len(),
            re.len(),
            ids == re,
            r.text
        );
    }
    sh.think_history.record(&r.text, &ids);
}

/// Replace matched thinking-mode assistant history turns with private-use
/// sentinels and append overrides that splice the recorded raw full-turn ids
/// back in (see [`maybe_record_think_history`]). The caller gates this on the
/// current request having thinking enabled and no tools; a request that
/// switches thinking off keeps the template-canonical (reasoning-stripped)
/// history.
fn sanitize_think_history(
    history: &TokenHistory,
    msgs: &mut Vec<ChatMessage>,
    overrides: &mut Vec<(String, Vec<u32>)>,
) {
    if !history.is_enabled() || msgs.is_empty() {
        return;
    }
    let (rewritten, ov) = history.sanitize_messages_allow_think(msgs);
    if ov.is_empty() {
        return;
    }
    *msgs = rewritten;
    overrides.extend(ov);
}

/// Round 134 fallback for thinking-mode assistant history that was not
/// replayed from the think history map: the Qwen3 GGUF template calls Python
/// `str.split('')` on assistant content containing a close tag, but
/// minijinja only enables Python string methods in tool mode. Without tools
/// that render errors (`unknown method: string has no method named split`), so
/// rewrite such history content to the answer the template's own history
/// branch would have rendered (`assistant\n` + text after the last close tag,
/// leading newlines stripped). Matched think turns are already sentinels and
/// are not touched; tool-mode requests keep the template's native split path.
/// Trailing assistant messages after the last user are left untouched (the
/// continuation branch inserts a think scaffold, which a content rewrite
/// cannot reproduce; this is a pre-existing template limitation).
fn normalize_unmatched_think_history(msgs: &mut [ChatMessage], last_user: usize) {
    for m in msgs.iter_mut().take(last_user) {
        if m.role != "assistant" || m.images != 0 {
            continue;
        }
        if let Some(answer) = think_history_answer(&m.content) {
            m.content = answer.to_string();
        }
    }
}

/// Envelope shared by every streamed chat chunk.
fn chat_chunk_base(id: &str, created: u64, model: &str) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model
    })
}

/// SSE error event payload (existing convention: `data: {"error":{...}}`).
fn sse_error_event(message: &str) -> Value {
    json!({"error": {"message": message, "type": "server_error"}})
}

// ------------------------------------------------------------------ incremental tool-call streaming
//
// Round 131: `stream:true` with active tools no longer buffers the whole
// generation. Token events carry cumulative visible text; only the appended
// delta is fed to `ToolStreamParser`, which emits content deltas for prose
// outside `<tool_call>` blocks as it arrives and streams tool calls as they
// become known:
//
//  * Qwen3 JSON (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`):
//    the `delta.tool_calls` start chunk (index/id/type/name) goes out as soon
//    as `"name"` is parsed; `function.arguments` fragments go out as soon as
//    the argument value closes (`}` of `arguments`, normally before the
//    `</tool_call>` token and before generation ends). Fragments are the
//    canonical compact JSON emitted by `arguments_string()` (keys sorted,
//    whitespace stripped), so their concatenation is exactly the non-stream
//    `function.arguments`; an incremental byte-for-byte stream during argument
//    generation would not match that canonical form for multi-key objects
//    (key sorting is only known at the closing brace).
//  * Qwen4 XML (`<tool_call><function=...><parameter=...>`): prose streams;
//    each call is emitted when its `<tool_call>` block closes (one or more
//    `<function=...>` per block), with the full canonical argument JSON.
//  * Malformed markup before any call chunk was emitted falls back to the raw
//    text as content (markup included, nothing lost or duplicated).
//  * Fallback is not retroactive: if a block turns out malformed only after a
//    valid `"name"` was already streamed, the call start is kept (empty
//    arguments) and the raw malformed block span is still delivered as
//    content, then the rest of the response is raw content.

/// One incremental output from the streaming tool parser.
#[derive(Debug, Clone, PartialEq)]
enum ToolStreamEvent {
    /// Prose outside `<tool_call>` blocks (never raw tool-call markup).
    Content(String),
    /// First delta for a tool call: carries index and function name. The wire
    /// encoder attaches id/type and an empty initial `arguments` string.
    ToolStart { index: usize, name: String },
    /// Continuation delta carrying a fragment of `function.arguments`.
    ToolArgs { index: usize, fragment: String },
}

const TC_OPEN: &str = "<tool_call>";
const TC_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamMode {
    /// Before deciding whether the generation starts with a think block.
    Start,
    /// Leading ` thinking` seen: hold until `</think>`.
    Think,
    /// After `</think>`: hold until a `<tool_call>` (drop the reasoning prefix)
    /// or the end of the generation (keep the raw text as content).
    ThinkAfter,
    /// Streaming prose: scanning for `<tool_call>` / `</think>`.
    Prose,
    /// Inside `<tool_call>...</tool_call>` (raw text after the open tag, still
    /// including the closing tag when present).
    Block,
    /// Raw fallback: every remaining byte is content, unchanged.
    RawFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Unknown,
    /// Single JSON object call (`{...}`, optionally with a `function` wrapper).
    JsonSingle,
    /// JSON array of calls: parsed at block close.
    JsonArray,
    /// Qwen3.5 / Qwen4 `<function=...>` XML: parsed at block close.
    Xml,
}

/// Streaming tool-call parser. Feed the appended visible text (the delta of
/// `Event::Token.text` after `stream_visible`/`stream_delta`), then call
/// [`ToolStreamParser::finish`] at `Done`.
struct ToolStreamParser {
    mode: StreamMode,
    /// Unprocessed raw text for the current state. In `Block` mode this starts
    /// right after `<tool_call>`.
    buf: String,
    /// Next global tool-call index (across blocks).
    next_index: usize,
    /// Content emitted so far (only for `\n` piece-separator bookkeeping).
    content_emitted: String,
    /// Non-empty prose pieces emitted so far.
    pieces_emitted: usize,
    /// The current prose piece has not emitted anything yet.
    at_piece_start: bool,
    /// Drop leading whitespace of the next piece (after a block or think close;
    /// the non-stream parser trims prose pieces).
    drop_leading_ws: bool,
    /// Byte offset just past the `</think>` tag for `ThinkAfter`.
    think_prefix_end: usize,
    // Per-block state.
    block_kind: BlockKind,
    block_error: bool,
    block_name_emitted: bool,
    block_args_emitted: bool,
    block_index: Option<usize>,
    block_name: String,
    block_args: String,
    /// Whitespace trimmed from the prose piece before the block; restored if
    /// the block falls back to raw content.
    block_dropped_ws: String,
}

impl ToolStreamParser {
    fn new() -> Self {
        Self {
            mode: StreamMode::Start,
            buf: String::new(),
            next_index: 0,
            content_emitted: String::new(),
            pieces_emitted: 0,
            at_piece_start: true,
            drop_leading_ws: false,
            think_prefix_end: 0,
            block_kind: BlockKind::Unknown,
            block_error: false,
            block_name_emitted: false,
            block_args_emitted: false,
            block_index: None,
            block_name: String::new(),
            block_args: String::new(),
            block_dropped_ws: String::new(),
        }
    }

    /// Number of tool calls whose start chunk has been emitted.
    fn call_count(&self) -> usize {
        self.next_index
    }

    /// Feed the next appended visible-text delta and return the events to emit
    /// now.
    fn push_append(&mut self, appended: &str) -> Vec<ToolStreamEvent> {
        let mut ev = Vec::new();
        if self.mode == StreamMode::RawFallback {
            self.raw_emit(appended, &mut ev);
            return ev;
        }
        self.buf.push_str(appended);
        self.pump(&mut ev);
        ev
    }

    /// Flush at end of generation: unclosed blocks / held whitespace / pending
    /// think prefixes are resolved here.
    fn finish(&mut self, ev: &mut Vec<ToolStreamEvent>) {
        self.pump(ev);
        match self.mode {
            StreamMode::RawFallback => self.raw_flush(ev),
            StreamMode::Start | StreamMode::Think | StreamMode::ThinkAfter => {
                // No confirmed tool call (leading ` thinking` without a
                // following call, or an unresolved `...`): the raw generation
                // is content, exactly like the non-stream fallback.
                let t = std::mem::take(&mut self.buf);
                self.raw_emit(&t, ev);
                self.mode = StreamMode::RawFallback;
            }
            StreamMode::Prose => {
                let t = std::mem::take(&mut self.buf);
                if self.next_index == 0 {
                    // Plain generation: raw text, whitespace included.
                    self.raw_emit(&t, ev);
                } else {
                    // Trailing prose piece after a call: non-stream trims it.
                    let t = t.trim_end();
                    if !t.is_empty() {
                        self.emit_piece(t, ev);
                    }
                }
                self.mode = StreamMode::RawFallback;
            }
            StreamMode::Block => {
                // Unclosed `<tool_call>`: malformed. Deliver the raw span
                // (restoring whitespace trimmed before it) as content.
                let body = std::mem::take(&mut self.buf);
                let span = format!("{TC_OPEN}{body}");
                let mut text = std::mem::take(&mut self.block_dropped_ws);
                text.push_str(&span);
                self.raw_emit(&text, ev);
                self.mode = StreamMode::RawFallback;
            }
        }
    }

    fn raw_emit(&mut self, text: &str, ev: &mut Vec<ToolStreamEvent>) {
        if text.is_empty() {
            return;
        }
        self.content_emitted.push_str(text);
        ev.push(ToolStreamEvent::Content(text.to_string()));
    }

    fn raw_flush(&mut self, ev: &mut Vec<ToolStreamEvent>) {
        let t = std::mem::take(&mut self.buf);
        self.raw_emit(&t, ev);
    }

    fn pump(&mut self, ev: &mut Vec<ToolStreamEvent>) {
        loop {
            let progressed = match self.mode {
                StreamMode::RawFallback => {
                    self.raw_flush(ev);
                    false
                }
                StreamMode::Start => self.step_start(),
                StreamMode::Think => self.step_think(),
                StreamMode::ThinkAfter => self.step_think_after(),
                StreamMode::Prose => self.step_prose(ev),
                StreamMode::Block => self.step_block(ev),
            };
            if !progressed {
                return;
            }
        }
    }

    // ----- leading think handling -----

    /// Decide whether the generation starts with a think block. A leading
    /// ` thinking` (what Qwen3 emits with `enable_thinking`) or a leading
    /// `</think>` enters the hold path; otherwise prose streams normally.
    fn step_start(&mut self) -> bool {
        let trimmed_start = self.buf.len() - self.buf.trim_start().len();
        let rest = &self.buf[trimmed_start..];
        if rest.is_empty() {
            return false;
        }
        let is_think_open = rest.starts_with(THINK_OPEN);
        let is_think_close = rest.starts_with(THINK_CLOSE);
        let partial_open = !is_think_open && THINK_OPEN.starts_with(rest);
        let partial_close = !is_think_close && THINK_CLOSE.starts_with(rest);
        if is_think_open {
            self.mode = StreamMode::Think;
            true
        } else if is_think_close {
            self.think_prefix_end = trimmed_start + THINK_CLOSE.len();
            self.mode = StreamMode::ThinkAfter;
            true
        } else if partial_open || partial_close {
            false
        } else {
            self.mode = StreamMode::Prose;
            true
        }
    }

    fn step_think(&mut self) -> bool {
        if let Some(pos) = self.buf.find(THINK_CLOSE) {
            self.think_prefix_end = pos + THINK_CLOSE.len();
            self.mode = StreamMode::ThinkAfter;
            true
        } else {
            false
        }
    }

    /// After a think close: hold everything until a `<tool_call>` appears, then
    /// drop the reasoning prefix (matching the non-stream `rfind("</think>")`
    /// rule) and stream the prose/calls after it. No call by end of generation
    /// => the raw text (reasoning included) was content.
    fn step_think_after(&mut self) -> bool {
        let call_pos = match self.buf[self.think_prefix_end..].find(TC_OPEN) {
            Some(rel) => self.think_prefix_end + rel,
            None => return false,
        };
        // `rfind`: if another think close precedes the call, drop through it.
        let mut prefix_end = self.think_prefix_end;
        if let Some(rel) = self.buf[prefix_end..call_pos].rfind(THINK_CLOSE) {
            prefix_end += rel + THINK_CLOSE.len();
        }
        self.buf = self.buf[prefix_end..].to_string();
        self.mode = StreamMode::Prose;
        self.drop_leading_ws = true;
        self.at_piece_start = true;
        true
    }

    // ----- prose -----

    /// Emit the next prose chunk / handle the next marker. Returns `true` when
    /// state advanced (pump loops) and `false` when waiting for more input.
    fn step_prose(&mut self, ev: &mut Vec<ToolStreamEvent>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let open = self.buf.find(TC_OPEN);
        let close = self.buf.find(THINK_CLOSE);
        let marker = match (open, close) {
            (Some(o), Some(c)) => Some(if o <= c { (o, true) } else { (c, false) }),
            (Some(o), None) => Some((o, true)),
            (None, Some(c)) => Some((c, false)),
            (None, None) => None,
        };
        match marker {
            Some((pos, is_open)) => {
                let pre = self.buf[..pos].to_string();
                let (trimmed, ws) = split_trailing_ws(&pre);
                let trimmed = trimmed.to_string();
                let ws = ws.to_string();
                if !is_open
                    && self.content_emitted.is_empty()
                    && self.pieces_emitted == 0
                    && self.next_index == 0
                {
                    // A `</think>` before anything was emitted: the non-stream
                    // parser drops everything before the last think close when
                    // a tool call follows, so hold the prefix until we know.
                    self.think_prefix_end = pos + THINK_CLOSE.len();
                    self.mode = StreamMode::ThinkAfter;
                    return true;
                }
                self.emit_piece(&trimmed, ev);
                if is_open {
                    self.buf = self.buf[pos + TC_OPEN.len()..].to_string();
                    self.block_reset();
                    self.block_dropped_ws = ws;
                    self.mode = StreamMode::Block;
                } else {
                    // Mid-stream think close after content was already emitted:
                    // the prefix cannot be retracted; drop the tag only.
                    self.buf = self.buf[pos + THINK_CLOSE.len()..].to_string();
                }
                true
            }
            None => {
                let hold = hold_start(&self.buf);
                let piece = self.buf[..hold].to_string();
                self.buf = self.buf[hold..].to_string();
                self.emit_piece(&piece, ev);
                false
            }
        }
    }

    /// Emit text belonging to the current prose piece. The first non-empty
    /// chunk of a piece after another piece is prefixed with `\n` (non-stream
    /// joins trimmed pieces with `\n`); leading whitespace is dropped for
    /// pieces after a block/think close.
    fn emit_piece(&mut self, text: &str, ev: &mut Vec<ToolStreamEvent>) {
        if text.is_empty() {
            return;
        }
        let mut t = text;
        if self.at_piece_start && self.drop_leading_ws {
            t = t.trim_start();
        }
        if t.is_empty() {
            return;
        }
        let mut out = String::new();
        if self.at_piece_start {
            if self.pieces_emitted > 0 && !self.content_emitted.is_empty() {
                out.push('\n');
            }
            self.at_piece_start = false;
            self.pieces_emitted += 1;
        }
        out.push_str(t);
        self.content_emitted.push_str(&out);
        ev.push(ToolStreamEvent::Content(out));
    }

    // ----- tool-call block -----

    fn block_reset(&mut self) {
        self.block_kind = BlockKind::Unknown;
        self.block_error = false;
        self.block_name_emitted = false;
        self.block_args_emitted = false;
        self.block_index = None;
        self.block_name.clear();
        self.block_args.clear();
        self.block_dropped_ws.clear();
    }

    /// Advance the block state machine. Returns `true` when the block closed or
    /// changed state (pump loops) and `false` when waiting for more input.
    fn step_block(&mut self, ev: &mut Vec<ToolStreamEvent>) -> bool {
        if self.block_error {
            // Definitely malformed: wait for the closing tag (or end) so the
            // whole raw span can be delivered as content.
            if let Some(pos) = self.buf.find(TC_CLOSE) {
                let span = format!("{TC_OPEN}{}{TC_CLOSE}", &self.buf[..pos]);
                let rest = self.buf[pos + TC_CLOSE.len()..].to_string();
                self.fail_block(&span, ev);
                self.buf = rest;
                return true;
            }
            return false;
        }
        if let Some(pos) = self.buf.find(TC_CLOSE) {
            let body = self.buf[..pos].to_string();
            let rest = self.buf[pos + TC_CLOSE.len()..].to_string();
            let span = format!("{TC_OPEN}{body}{TC_CLOSE}");
            self.finalize_block(&body, &span, ev);
            self.buf = rest;
            return true;
        }
        // No closing tag yet. Hold a suffix that could be a partial `</tool_call>`
        // so it is not mistaken for body text.
        let hold = partial_suffix_len(&self.buf, TC_CLOSE);
        let body_len = self.buf.len() - hold;
        if self.block_kind == BlockKind::Unknown {
            let avail = &self.buf[..body_len];
            let t = avail.trim_start();
            if t.is_empty() {
                return false;
            }
            if t.starts_with('{') {
                self.block_kind = BlockKind::JsonSingle;
            } else if t.starts_with('[') {
                self.block_kind = BlockKind::JsonArray;
                return false;
            } else if t.starts_with("<function=") {
                self.block_kind = BlockKind::Xml;
                return false;
            } else if "<function=".starts_with(t) {
                return false; // partial `<function=`
            } else {
                self.block_error = true;
                return true;
            }
        }
        if self.block_kind != BlockKind::JsonSingle {
            return false;
        }
        // Incremental JSON single-object scan: emit the call start as soon as
        // `"name"` is parsed; emit arguments once the argument value closes.
        let avail = self.buf[..body_len].to_string();
        let scan = scan_json_prefix(&avail);
        if scan.error {
            self.block_error = true;
            return true;
        }
        if !self.block_name_emitted {
            if let Some(name) = scan.name.as_deref() {
                if !name.is_empty() {
                    let idx = self.next_index;
                    self.next_index += 1;
                    self.block_index = Some(idx);
                    self.block_name = name.to_string();
                    self.block_name_emitted = true;
                    ev.push(ToolStreamEvent::ToolStart {
                        index: idx,
                        name: name.to_string(),
                    });
                }
            }
        }
        if scan.top_closed {
            let body_json = avail[..scan.top_end].trim().to_string();
            let parsed = serde_json::from_str::<Value>(&body_json)
                .ok()
                .and_then(|v| parse_json_tool_call(&v));
            match parsed {
                Some(call) => {
                    if !self.block_name_emitted {
                        let idx = self.next_index;
                        self.next_index += 1;
                        self.block_index = Some(idx);
                        self.block_name = call.name.clone();
                        self.block_name_emitted = true;
                        ev.push(ToolStreamEvent::ToolStart {
                            index: idx,
                            name: call.name.clone(),
                        });
                    }
                    if self.block_name != call.name {
                        // Extremely rare wrapper/duplicate-key disagreement:
                        // let the block-close validation fail to raw fallback.
                        self.block_error = true;
                        return true;
                    }
                    if !self.block_args_emitted {
                        let args = call.arguments_string();
                        self.emit_args(&args, ev);
                        self.block_args = args;
                        self.block_args_emitted = true;
                    }
                }
                None => {
                    self.block_error = true;
                    return true;
                }
            }
        }
        false
    }

    /// The block closed at `</tool_call>`: validate against the authoritative
    /// parser and emit anything not yet streamed, or fall back to raw content.
    fn finalize_block(&mut self, body: &str, span: &str, ev: &mut Vec<ToolStreamEvent>) {
        if self.block_error {
            self.fail_block(span, ev);
            return;
        }
        let calls = match parse_tool_call_body(body.trim()) {
            Some(c) if !c.is_empty() => c,
            _ => {
                self.fail_block(span, ev);
                return;
            }
        };
        if self.block_name_emitted {
            // Only the single-object path emits before the block closes; the
            // authoritative parse must agree with what was already streamed.
            let ok = calls.len() == 1
                && calls[0].name == self.block_name
                && (!self.block_args_emitted || calls[0].arguments_string() == self.block_args);
            if !ok {
                self.fail_block(span, ev);
                return;
            }
            if !self.block_args_emitted {
                let args = calls[0].arguments_string();
                self.emit_args(&args, ev);
                self.block_args = args;
                self.block_args_emitted = true;
            }
        } else {
            for call in &calls {
                let idx = self.next_index;
                self.next_index += 1;
                ev.push(ToolStreamEvent::ToolStart {
                    index: idx,
                    name: call.name.clone(),
                });
                let args = call.arguments_string();
                emit_args_at(idx, &args, ev);
            }
        }
        // Success: the block's markup is not content; resume prose.
        self.mode = StreamMode::Prose;
        self.at_piece_start = true;
        self.drop_leading_ws = true;
        self.block_dropped_ws.clear();
    }

    /// Malformed block: append the raw span (restoring the whitespace trimmed
    /// before it) to content and switch the rest of the response to raw
    /// fallback. Any call chunk already streamed for this block is kept.
    fn fail_block(&mut self, span: &str, ev: &mut Vec<ToolStreamEvent>) {
        let mut text = std::mem::take(&mut self.block_dropped_ws);
        text.push_str(span);
        self.raw_emit(&text, ev);
        self.mode = StreamMode::RawFallback;
    }

    fn emit_args(&mut self, args: &str, ev: &mut Vec<ToolStreamEvent>) {
        if let Some(idx) = self.block_index {
            emit_args_at(idx, args, ev);
        }
    }
}

/// Emit `args` as one or more `ToolArgs` fragments. Fragments split at
/// top-level commas (never inside strings/nested values), so their
/// concatenation is exactly `args`.
fn emit_args_at(index: usize, args: &str, ev: &mut Vec<ToolStreamEvent>) {
    for f in split_args_fragments(args) {
        if !f.is_empty() {
            ev.push(ToolStreamEvent::ToolArgs {
                index,
                fragment: f,
            });
        }
    }
}

/// Split a canonical JSON argument string into fragments at top-level commas.
/// Concatenating the fragments reproduces `args` exactly.
fn split_args_fragments(args: &str) -> Vec<String> {
    let b = args.as_bytes();
    if b.len() < 2 || !matches!(b[0], b'{' | b'[') {
        return vec![args.to_string()];
    }
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut start = 0usize;
    for (i, &c) in b.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            b',' if depth == 1 => {
                out.push(args[start..=i].to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(args[start..].to_string());
    out
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn skip_ws_b(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && is_json_ws(b[i]) {
        i += 1;
    }
    i
}

/// Byte index where the trailing whitespace run of `s` starts.
fn trailing_ws_start(s: &str) -> usize {
    let mut end = s.len();
    for (idx, ch) in s.char_indices().rev() {
        if ch.is_whitespace() {
            end = idx;
        } else {
            break;
        }
    }
    end
}

fn split_trailing_ws(s: &str) -> (&str, &str) {
    let end = trailing_ws_start(s);
    (&s[..end], &s[end..])
}

/// Length of the longest suffix of `buf` that is a proper prefix of `marker`.
fn partial_suffix_len(buf: &str, marker: &str) -> usize {
    let b = buf.as_bytes();
    let mb = marker.as_bytes();
    let maxk = mb.len().min(b.len() + 1);
    for k in (1..maxk).rev() {
        if &b[b.len() - k..] == &mb[..k] {
            return k;
        }
    }
    0
}

/// Start of the safe prefix of prose `buf` to emit now: holds back trailing
/// whitespace (it may be trimmed before a block) and any suffix that could be
/// the beginning of `<tool_call>` / `</think>` (plus whitespace just before
/// such a partial marker).
fn hold_start(buf: &str) -> usize {
    let mut partial = buf.len();
    for m in [TC_OPEN, THINK_CLOSE] {
        let k = partial_suffix_len(buf, m);
        if k > 0 && buf.len() - k < partial {
            partial = buf.len() - k;
        }
    }
    let base = if partial < buf.len() {
        &buf[..partial]
    } else {
        buf
    };
    trailing_ws_start(base)
}

enum ScanStep<T> {
    Done(T),
    Incomplete,
    Error,
}

/// Scan a JSON string starting at `i` (which must be `"`): returns the index
/// one past its closing quote. Only string framing is checked here; escapes
/// are validated by `serde_json` when the value is decoded.
fn scan_string_end(b: &[u8], i: usize) -> ScanStep<usize> {
    if i >= b.len() || b[i] != b'"' {
        return ScanStep::Error;
    }
    let mut j = i + 1;
    while j < b.len() {
        match b[j] {
            b'\\' => {
                if j + 1 >= b.len() {
                    return ScanStep::Incomplete;
                }
                j += 2;
            }
            b'"' => return ScanStep::Done(j + 1),
            _ => j += 1,
        }
    }
    ScanStep::Incomplete
}

fn scan_literal(b: &[u8], i: usize, lit: &[u8]) -> ScanStep<usize> {
    let avail = b.len() - i;
    if avail >= lit.len() {
        if &b[i..i + lit.len()] == lit {
            ScanStep::Done(i + lit.len())
        } else {
            ScanStep::Error
        }
    } else if lit.starts_with(&b[i..]) {
        ScanStep::Incomplete
    } else {
        ScanStep::Error
    }
}

fn scan_number_end(b: &[u8], i: usize) -> ScanStep<usize> {
    let n = b.len();
    let mut j = i;
    if j < n && b[j] == b'-' {
        j += 1;
        if j >= n {
            return ScanStep::Incomplete;
        }
    }
    if j >= n {
        return ScanStep::Incomplete;
    }
    if b[j] == b'0' {
        j += 1;
    } else if b[j].is_ascii_digit() {
        while j < n && b[j].is_ascii_digit() {
            j += 1;
        }
    } else {
        return ScanStep::Error;
    }
    if j >= n {
        return ScanStep::Incomplete;
    }
    if b[j] == b'.' {
        j += 1;
        if j >= n {
            return ScanStep::Incomplete;
        }
        if !b[j].is_ascii_digit() {
            return ScanStep::Error;
        }
        while j < n && b[j].is_ascii_digit() {
            j += 1;
        }
        if j >= n {
            return ScanStep::Incomplete;
        }
    }
    if b[j] == b'e' || b[j] == b'E' {
        j += 1;
        if j >= n {
            return ScanStep::Incomplete;
        }
        if b[j] == b'+' || b[j] == b'-' {
            j += 1;
            if j >= n {
                return ScanStep::Incomplete;
            }
        }
        if !b[j].is_ascii_digit() {
            return ScanStep::Error;
        }
        while j < n && b[j].is_ascii_digit() {
            j += 1;
        }
        if j >= n {
            return ScanStep::Incomplete;
        }
    }
    ScanStep::Done(j)
}

/// Scan one JSON value starting at `i` and return the index one past its end
/// (for scalars, the end of the token, before any delimiter).
fn scan_value_end(b: &[u8], i: usize) -> ScanStep<usize> {
    if i >= b.len() {
        return ScanStep::Incomplete;
    }
    match b[i] {
        b'"' => scan_string_end(b, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => match scan_string_end(b, j) {
                        ScanStep::Done(e) => {
                            j = e;
                            continue;
                        }
                        ScanStep::Incomplete => return ScanStep::Incomplete,
                        ScanStep::Error => return ScanStep::Error,
                    },
                    b'{' | b'[' => {
                        depth += 1;
                        j += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.saturating_sub(1);
                        j += 1;
                        if depth == 0 {
                            return ScanStep::Done(j);
                        }
                    }
                    _ => j += 1,
                }
            }
            ScanStep::Incomplete
        }
        b't' => scan_literal(b, i, b"true"),
        b'f' => scan_literal(b, i, b"false"),
        b'n' => scan_literal(b, i, b"null"),
        b'-' | b'0'..=b'9' => scan_number_end(b, i),
        _ => ScanStep::Error,
    }
}

/// Incremental scan of one JSON call object (or the nested `function` object
/// of an OpenAI-style wrapper): only the `name` string and object framing are
/// extracted; arguments are validated authoritatively at block close.
#[derive(Default)]
struct CallObjScan {
    name: Option<String>,
    closed: Option<usize>,
    error: bool,
}

fn scan_call_object(s: &str, b: &[u8], start: usize) -> CallObjScan {
    let mut r = CallObjScan::default();
    let mut i = skip_ws_b(b, start);
    if i >= b.len() {
        return r;
    }
    if b[i] != b'{' {
        r.error = true;
        return r;
    }
    i += 1;
    loop {
        i = skip_ws_b(b, i);
        if i >= b.len() {
            return r;
        }
        if b[i] == b'}' {
            r.closed = Some(i + 1);
            return r;
        }
        if b[i] != b'"' {
            r.error = true;
            return r;
        }
        let key_end = match scan_string_end(b, i) {
            ScanStep::Done(e) => e,
            ScanStep::Incomplete => return r,
            ScanStep::Error => {
                r.error = true;
                return r;
            }
        };
        let key = match serde_json::from_str::<String>(&s[i..key_end]) {
            Ok(k) => k,
            Err(_) => {
                r.error = true;
                return r;
            }
        };
        i = skip_ws_b(b, key_end);
        if i >= b.len() {
            return r;
        }
        if b[i] != b':' {
            r.error = true;
            return r;
        }
        i = skip_ws_b(b, i + 1);
        if i >= b.len() {
            return r;
        }
        if key == "name" && r.name.is_none() {
            if b[i] == b'"' {
                let e = match scan_string_end(b, i) {
                    ScanStep::Done(e) => e,
                    ScanStep::Incomplete => return r,
                    ScanStep::Error => {
                        r.error = true;
                        return r;
                    }
                };
                let v = match serde_json::from_str::<String>(&s[i..e]) {
                    Ok(v) => v,
                    Err(_) => {
                        r.error = true;
                        return r;
                    }
                };
                let vt = v.trim();
                if !vt.is_empty() {
                    r.name = Some(vt.to_string());
                }
                i = e;
            } else {
                let e = match scan_value_end(b, i) {
                    ScanStep::Done(e) => e,
                    ScanStep::Incomplete => return r,
                    ScanStep::Error => {
                        r.error = true;
                        return r;
                    }
                };
                i = e;
            }
        } else {
            let e = match scan_value_end(b, i) {
                ScanStep::Done(e) => e,
                ScanStep::Incomplete => return r,
                ScanStep::Error => {
                    r.error = true;
                    return r;
                }
            };
            i = e;
        }
        i = skip_ws_b(b, i);
        if i >= b.len() {
            return r;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            r.closed = Some(i + 1);
            return r;
        }
        r.error = true;
        return r;
    }
}

#[derive(Default)]
struct JsonPrefixScan {
    error: bool,
    name: Option<String>,
    top_closed: bool,
    top_end: usize,
}

/// Incremental scan of a single-object tool call body. Locates the effective
/// `name` (top-level, or inside a nested `function` object like the
/// non-stream parser) and reports when the top-level `}` closes. Tolerates
/// truncation at the end (returns what is known so far); `error` is only set
/// for definitely-invalid syntax.
fn scan_json_prefix(s: &str) -> JsonPrefixScan {
    let mut out = JsonPrefixScan::default();
    let b = s.as_bytes();
    let mut i = skip_ws_b(b, 0);
    if i >= b.len() || b[i] != b'{' {
        return out;
    }
    i += 1;
    let mut top_name: Option<String> = None;
    let mut fn_name: Option<String> = None;
    let mut fn_obj = false;
    loop {
        i = skip_ws_b(b, i);
        if i >= b.len() {
            break;
        }
        if b[i] == b'}' {
            i += 1;
            out.top_closed = true;
            out.top_end = i;
            break;
        }
        if b[i] != b'"' {
            out.error = true;
            break;
        }
        let key_end = match scan_string_end(b, i) {
            ScanStep::Done(e) => e,
            ScanStep::Incomplete => break,
            ScanStep::Error => {
                out.error = true;
                break;
            }
        };
        let key = match serde_json::from_str::<String>(&s[i..key_end]) {
            Ok(k) => k,
            Err(_) => {
                out.error = true;
                break;
            }
        };
        i = skip_ws_b(b, key_end);
        if i >= b.len() {
            break;
        }
        if b[i] != b':' {
            out.error = true;
            break;
        }
        i = skip_ws_b(b, i + 1);
        if i >= b.len() {
            break;
        }
        if key == "function" && b[i] == b'{' {
            // OpenAI-style wrapper: the non-stream parser uses the nested
            // object's name/arguments when `function` is an object.
            let nested = scan_call_object(s, b, i);
            if nested.error {
                out.error = true;
                break;
            }
            fn_obj = true;
            if let Some(n) = nested.name {
                if fn_name.is_none() {
                    fn_name = Some(n);
                }
            }
            match nested.closed {
                Some(e) => i = e,
                None => break,
            }
        } else if key == "name" && !fn_obj {
            if b[i] == b'"' {
                let e = match scan_string_end(b, i) {
                    ScanStep::Done(e) => e,
                    ScanStep::Incomplete => break,
                    ScanStep::Error => {
                        out.error = true;
                        break;
                    }
                };
                let v = match serde_json::from_str::<String>(&s[i..e]) {
                    Ok(v) => v,
                    Err(_) => {
                        out.error = true;
                        break;
                    }
                };
                let vt = v.trim();
                if !vt.is_empty() && top_name.is_none() {
                    top_name = Some(vt.to_string());
                }
                i = e;
            } else {
                let e = match scan_value_end(b, i) {
                    ScanStep::Done(e) => e,
                    ScanStep::Incomplete => break,
                    ScanStep::Error => {
                        out.error = true;
                        break;
                    }
                };
                i = e;
            }
        } else {
            let e = match scan_value_end(b, i) {
                ScanStep::Done(e) => e,
                ScanStep::Incomplete => break,
                ScanStep::Error => {
                    out.error = true;
                    break;
                }
            };
            i = e;
        }
        i = skip_ws_b(b, i);
        if i >= b.len() {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        if b[i] == b'}' {
            i += 1;
            out.top_closed = true;
            out.top_end = i;
            break;
        }
        out.error = true;
        break;
    }
    out.name = if fn_obj { fn_name } else { top_name };
    out
}

/// Encode one parser event as an OpenAI `chat.completion.chunk` (the envelope
/// is `base`: id/object/created/model). `choice_index` is the top-level
/// `choices[i].index` (0 for single-choice; `i` for the i-th of `n` streaming
/// choices); `stamp_us` distinguishes tool-call ids across choices
/// (`stamp + choice_index`, matching non-stream `tool_calls_json`). Returns
/// `None` for no-op events.
fn tool_stream_chunk(
    base: &Value,
    event: &ToolStreamEvent,
    stamp_us: u128,
    choice_index: usize,
) -> Option<Value> {
    let mut chunk = base.clone();
    match event {
        ToolStreamEvent::Content(text) => {
            if text.is_empty() {
                return None;
            }
            chunk["choices"] = json!([{
                "index": choice_index,
                "delta": {"content": text},
                "finish_reason": null
            }]);
        }
        ToolStreamEvent::ToolStart { index, name } => {
            chunk["choices"] = json!([{
                "index": choice_index,
                "delta": {"tool_calls": [{
                    "index": index,
                    "id": tool_call_id(stamp_us, *index),
                    "type": "function",
                    "function": {"name": name, "arguments": ""}
                }]},
                "finish_reason": null
            }]);
        }
        ToolStreamEvent::ToolArgs { index, fragment } => {
            if fragment.is_empty() {
                return None;
            }
            chunk["choices"] = json!([{
                "index": choice_index,
                "delta": {"tool_calls": [{
                    "index": index,
                    "function": {"arguments": fragment}
                }]},
                "finish_reason": null
            }]);
        }
    }
    Some(chunk)
}

/// Write parser events as SSE chunks. The role chunk (`role: assistant`,
/// `content: null`) is written lazily before the first content/tool chunk so
/// an early worker error (before any output) produces only the SSE error event
/// plus `[DONE]`, matching the existing error convention.
fn write_tool_stream_events(
    stream: &mut TcpStream,
    base: &Value,
    events: &[ToolStreamEvent],
    stamp_us: u128,
    choice_index: usize,
    role_sent: &mut bool,
) -> Result<(), String> {
    for event in events {
        let Some(chunk) = tool_stream_chunk(base, event, stamp_us, choice_index) else {
            continue;
        };
        if !*role_sent {
            let mut first = base.clone();
            first["choices"] = json!([{
                "index": choice_index,
                "delta": {"role": "assistant", "content": null},
                "finish_reason": null
            }]);
            write_sse(stream, &first)?;
            *role_sent = true;
        }
        write_sse(stream, &chunk)?;
    }
    Ok(())
}

/// Outcome of consuming one streaming choice from the worker.
enum ChoiceOutcome {
    Done(GenResult),
    /// Generation failed; the caller emits the SSE error event / stops.
    GenError(String),
}

/// Result of an incremental tool-stream choice: the generation plus the tool
/// names the streaming parser emitted (used to gate tool-turn history
/// recording on stream/non-stream parse agreement).
struct ToolStreamDone {
    result: GenResult,
    call_names: Vec<String>,
}

enum ToolChoiceOutcome {
    Done(ToolStreamDone),
    GenError(String),
}

/// Collect the tool names of `ToolStart` events, in call order.
fn event_call_names(events: &[ToolStreamEvent]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            ToolStreamEvent::ToolStart { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect()
}

fn push_call_names(events: &[ToolStreamEvent], out: &mut Vec<String>) {
    for e in events {
        if let ToolStreamEvent::ToolStart { name, .. } = e {
            out.push(name.clone());
        }
    }
}

/// Replay buffered per-token visible texts through the streaming tool parser.
/// Used by enforced `tool_choice` streaming, where the whole attempt is
/// buffered and validated before any chunk is written. Mirrors the incremental
/// loop exactly, including the final `r.text` reconciliation and `finish`.
fn tool_stream_events_for_generation(
    visibles: &[String],
    final_text: &str,
) -> Vec<ToolStreamEvent> {
    let mut parser = ToolStreamParser::new();
    let mut events: Vec<ToolStreamEvent> = Vec::new();
    let mut prev_clean = String::new();
    for vis in visibles {
        let clean = crate::session::stream_visible(vis);
        let delta = crate::session::stream_delta(&prev_clean, clean);
        prev_clean = clean.to_string();
        if delta.is_empty() {
            continue;
        }
        events.extend(parser.push_append(&delta));
    }
    let final_clean = crate::session::stream_visible(final_text);
    let delta = crate::session::stream_delta(&prev_clean, final_clean);
    if !delta.is_empty() {
        events.extend(parser.push_append(&delta));
    }
    let mut tail = Vec::new();
    parser.finish(&mut tail);
    events.extend(tail);
    events
}

/// Write the role chunk lazily (as `content: null`) if no content/tool chunk
/// has been written for this choice yet.
fn write_lazy_role_chunk(
    stream: &mut TcpStream,
    base: &Value,
    choice_index: usize,
    role_sent: &mut bool,
) -> Result<(), String> {
    if !*role_sent {
        let mut first = base.clone();
        first["choices"] = json!([{
            "index": choice_index,
            "delta": {"role": "assistant", "content": null},
            "finish_reason": null
        }]);
        write_sse(stream, &first)?;
        *role_sent = true;
    }
    Ok(())
}

/// Stream one tool-active `auto` choice incrementally: token deltas are parsed
/// as they arrive (prose immediately, tool-call start/argument chunks as soon
/// as known), then a finish chunk (`finish_reason: "tool_calls"` if any call
/// was emitted, else the engine's `finish_reason`). `include_usage` adds the
/// `usage` object to the finish chunk (single-choice / `n=1`); for `n>1` the
/// caller emits a final aggregate usage chunk after all choices.
fn emit_chat_tool_choice_stream(
    stream: &mut TcpStream,
    base: &Value,
    stamp: u128,
    choice_index: usize,
    rx: Receiver<Event>,
    include_usage: bool,
    quiet: bool,
) -> Result<ToolChoiceOutcome, String> {
    let mut parser = ToolStreamParser::new();
    let mut role_sent = false;
    let mut prev_clean = String::new();
    let mut call_names: Vec<String> = Vec::new();
    let mut err: Option<String> = None;
    let mut done: Option<GenResult> = None;

    for ev in rx {
        match ev {
            Event::PromptLogprobs(_) => {}
            Event::Token { text, .. } => {
                let clean = crate::session::stream_visible(&text);
                let delta = crate::session::stream_delta(&prev_clean, clean);
                prev_clean = clean.to_string();
                if delta.is_empty() {
                    continue;
                }
                let out = parser.push_append(&delta);
                push_call_names(&out, &mut call_names);
                write_tool_stream_events(stream, base, &out, stamp, choice_index, &mut role_sent)?;
            }
            Event::Done(r) => {
                done = Some(r);
                break;
            }
            Event::Error(e) => {
                err = Some(e);
                break;
            }
        }
    }

    if let Some(e) = err {
        return Ok(ToolChoiceOutcome::GenError(e));
    }
    let Some(r) = done else {
        return Ok(ToolChoiceOutcome::GenError(
            "generation ended without a result".into(),
        ));
    };
    // Reconcile the final visible text (stop-string trim / held-back FFFD)
    // the same way the no-tools streaming path does.
    let final_clean = crate::session::stream_visible(&r.text);
    let delta = crate::session::stream_delta(&prev_clean, final_clean);
    if !delta.is_empty() {
        let out = parser.push_append(&delta);
        push_call_names(&out, &mut call_names);
        write_tool_stream_events(stream, base, &out, stamp, choice_index, &mut role_sent)?;
    }
    let mut tail = Vec::new();
    parser.finish(&mut tail);
    push_call_names(&tail, &mut call_names);
    write_tool_stream_events(stream, base, &tail, stamp, choice_index, &mut role_sent)?;
    write_lazy_role_chunk(stream, base, choice_index, &mut role_sent)?;
    let any_call = parser.call_count() > 0;
    let id = base.get("id").and_then(|x| x.as_str()).unwrap_or("");
    if !quiet {
        let tool_note = if any_call {
            format!(" [tool_calls={}]", parser.call_count())
        } else {
            String::new()
        };
        srv_log!(
            "[serve] chat {} (stream, tools): {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}{}",
            id,
            r.prompt_tokens,
            r.cached_tokens,
            r.prefill_tokens,
            r.tokens.len(),
            r.prefill_ms,
            r.decode_ms,
            r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
            if r.finish_reason == "length" { " [length]" } else { "" },
            tool_note
        );
    }
    let mut fin = base.clone();
    let finish_reason: &str = if any_call {
        "tool_calls"
    } else {
        r.finish_reason.as_str()
    };
    fin["choices"] = json!([{
        "index": choice_index,
        "delta": {},
        "finish_reason": finish_reason
    }]);
    if include_usage {
        fin["usage"] = usage_of(&r);
    }
    write_sse(stream, &fin)?;
    Ok(ToolChoiceOutcome::Done(ToolStreamDone {
        result: r,
        call_names,
    }))
}

/// Emit a validated, buffered enforced-`tool_choice` choice: parser events
/// already computed from the successful attempt, role chunk lazily, then a
/// `finish_reason: "tool_calls"` chunk (with `usage` for `n=1`). The caller
/// has validated that at least one call was emitted, so the finish reason is
/// always `"tool_calls"`; `r.finish_reason` is only used for the debug line.
fn emit_chat_tool_events_buffered(
    stream: &mut TcpStream,
    base: &Value,
    stamp: u128,
    choice_index: usize,
    r: &GenResult,
    events: &[ToolStreamEvent],
    include_usage: bool,
    quiet: bool,
) -> Result<(), String> {
    let mut role_sent = false;
    write_tool_stream_events(stream, base, events, stamp, choice_index, &mut role_sent)?;
    write_lazy_role_chunk(stream, base, choice_index, &mut role_sent)?;
    let names = event_call_names(events);
    let id = base.get("id").and_then(|x| x.as_str()).unwrap_or("");
    if !quiet {
        let tool_note = if names.is_empty() {
            String::new()
        } else {
            format!(" [tool_calls={}]", names.len())
        };
        srv_log!(
            "[serve] chat {} (stream, tools, enforced): {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}{}",
            id,
            r.prompt_tokens,
            r.cached_tokens,
            r.prefill_tokens,
            r.tokens.len(),
            r.prefill_ms,
            r.decode_ms,
            r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
            if r.finish_reason == "length" { " [length]" } else { "" },
            tool_note
        );
    }
    let mut fin = base.clone();
    let finish_reason: &str = if names.is_empty() {
        r.finish_reason.as_str()
    } else {
        "tool_calls"
    };
    fin["choices"] = json!([{
        "index": choice_index,
        "delta": {},
        "finish_reason": finish_reason
    }]);
    if include_usage {
        fin["usage"] = usage_of(r);
    }
    write_sse(stream, &fin)
}

/// Stream a `stream:true` chat completion with active tools incrementally
/// (`n=1`, `tool_choice` auto/absent). Kept as the single-choice wrapper used
/// by the handler and tests: one choice at index 0, usage on the finish chunk,
/// then `[DONE]`; generation errors become an SSE error event before `[DONE]`.
fn handle_chat_tool_stream(
    stream: &mut TcpStream,
    rx: Receiver<Event>,
    id: &str,
    created: u64,
    model: &str,
    quiet: bool,
) -> Result<Option<ToolStreamDone>, String> {
    let base = chat_chunk_base(id, created, model);
    let stamp = unix_us();
    let outcome =
        emit_chat_tool_choice_stream(stream, &base, stamp, 0, rx, true, quiet)?;
    let res = match outcome {
        ToolChoiceOutcome::Done(done) => Some(done),
        ToolChoiceOutcome::GenError(e) => {
            let _ = write_sse(stream, &sse_error_event(&e));
            None
        }
    };
    stream
        .write_all(b"data: [DONE]\n\n")
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))?;
    Ok(res)
}

fn handle_chat(stream: &mut TcpStream, sh: &Shared, body: &[u8]) -> Result<(), String> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &format!("invalid JSON body: {e}")),
    };
    let rf = match parse_response_format(&v, body) {
        Ok(rf) => rf,
        Err(e) => return send_error(stream, 400, &e),
    };
    let json_object = rf.is_json_object();
    let json_schema = rf.schema().cloned();
    let constrained = rf.is_constrained();
    let rf_what = rf.what();
    let logit_bias = match parse_logit_bias(&v) {
        Ok(b) => b,
        Err(e) => return send_error(stream, 400, &e),
    };
    let tools = match parse_tools(&v) {
        Ok(t) => t,
        Err(e) => return send_error(stream, 400, &e),
    };
    let tool_choice = match parse_tool_choice(&v, &tools) {
        Ok(c) => c,
        Err(e) => return send_error(stream, 400, &e),
    };
    let tools_on = tools_enabled(&tools, &tool_choice);
    let stream_mode = get_bool(&v, "stream").unwrap_or(false);
    // Tool-call markup is incompatible with constrained JSON-object decoding:
    // reject before rendering/submitting. `stream:true` + active tools is
    // supported by incremental streaming (see `handle_chat_tool_stream`).
    if constrained && tools_on {
        return send_error(
            stream,
            400,
            &format!(
                "response_format {rf_what} is not supported with tools (omit tools or use response_format text)"
            ),
        );
    }
    let msgs_v = match v.get("messages").and_then(|m| m.as_array()) {
        Some(a) if !a.is_empty() => a,
        _ => return send_error(stream, 400, "'messages' must be a non-empty array"),
    };
    let mut msgs = Vec::with_capacity(msgs_v.len());
    let mut images: Vec<VisionEmbeddings> = Vec::new();
    for (i, m) in msgs_v.iter().enumerate() {
        let role = get_str(m, "role").unwrap_or_default();
        let mut content = String::new();
        let mut n_images = 0usize;
        match m.get("content") {
            Some(Value::String(s)) => content = s.clone(),
            Some(Value::Array(parts)) => {
                for p in parts {
                    let ty = p.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    if ty == "image_url" || ty == "input_image" || ty == "image" {
                        let url = p
                            .get("image_url")
                            .and_then(|x| {
                                x.as_str()
                                    .or_else(|| x.get("url").and_then(|u| u.as_str()))
                            })
                            .or_else(|| p.get("url").and_then(|x| x.as_str()))
                            .or_else(|| p.get("image").and_then(|x| x.as_str()))
                            .ok_or_else(|| format!("messages[{i}] image part missing url"))?;
                        if role != "user" {
                            return send_error(
                                stream,
                                400,
                                &format!("messages[{i}]: image parts are only supported in user messages"),
                            );
                        }
                        match image_from_url(sh, url) {
                            Ok(e) => {
                                images.push((*e).clone());
                                n_images += 1;
                            }
                            Err(e) => {
                                return send_error(
                                    stream,
                                    400,
                                    &format!("messages[{i}] image: {e}"),
                                )
                            }
                        }
                    } else if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                        content.push_str(t);
                    }
                }
            }
            // OpenAI allows null/absent content on assistant tool-call messages
            // and on tool results; other roles keep the old missing-content 400.
            None | Some(Value::Null) if role == "assistant" || role == "tool" => {}
            None | Some(Value::Null) => {
                return send_error(stream, 400, &format!("messages[{i}].content missing"))
            }
            Some(_) => {
                return send_error(
                    stream,
                    400,
                    &format!("messages[{i}].content must be a string or array of content parts"),
                )
            }
        };
        if role.is_empty() {
            return send_error(stream, 400, &format!("messages[{i}].role missing"));
        }
        let tool_calls = match m.get("tool_calls") {
            None | Some(Value::Null) => Vec::new(),
            Some(_) => {
                if role != "assistant" {
                    return send_error(
                        stream,
                        400,
                        &format!("messages[{i}].tool_calls is only valid on assistant messages"),
                    );
                }
                match parse_message_tool_calls(m, i) {
                    Ok(c) => c,
                    Err(e) => return send_error(stream, 400, &e),
                }
            }
        };
        let tool_call_id = match m.get("tool_call_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return send_error(
                    stream,
                    400,
                    &format!("messages[{i}].tool_call_id must be a string"),
                )
            }
        };
        let name = match m.get("name") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return send_error(stream, 400, &format!("messages[{i}].name must be a string"))
            }
        };
        msgs.push(ChatMessage {
            role,
            content,
            images: n_images,
            tool_calls,
            tool_call_id,
            name,
        });
    }
    let think = think_of(&v, sh.default_think);
    // `tool_choice:"none"` renders as if no tools were supplied; otherwise the
    // validated tools go into the GGUF template context. For a named function
    // `tool_choice` the forced tool is the only function the model may call, so
    // the prompt exposes only that tool (a constrained prompt; enforced again
    // by response validation + retries). `auto` / `required` keep all tools.
    let forced_tools: Vec<Value> = match &tool_choice {
        ToolChoice::Function(name) if tools_on => tools
            .iter()
            .filter(|t| tool_name(t) == Some(name.as_str()))
            .cloned()
            .collect(),
        _ => tools.clone(),
    };
    let effective_tools: &[Value] = if tools_on { &forced_tools } else { &[] };
    // Assistant token-id history (round 131): replace matching plain assistant
    // history contents with sentinels before rendering, then splice the exact
    // recorded generated content ids back after template rendering. Skipped for
    // image requests (placeholder expansion rewrites the token stream).
    let history_dbg = std::env::var_os("INF_TOKEN_HISTORY_DEBUG").is_some();
    let (mut render_msgs, mut overrides) = if images.is_empty() {
        sh.history.sanitize_messages(&msgs)
    } else {
        (msgs.clone(), Vec::new())
    };
    // Tool-call-turn history (round 133, Qwen4 effort off): splice recorded raw
    // generated ids for matching assistant `tool_calls` history messages.
    if images.is_empty() {
        sanitize_tool_history(&sh.tool_history, &mut render_msgs, &mut overrides);
    }
    // Thinking-turn history (round 134, Qwen3/Qwen3-MoE, no tools): splice the
    // recorded raw full-turn ids (reasoning included) back at the assistant
    // content position. Gated on the current request having thinking enabled;
    // a request that switches thinking off keeps the template's stripped
    // history. See `sanitize_think_history`.
    if images.is_empty() && think && !tools_on {
        sanitize_think_history(&sh.think_history, &mut render_msgs, &mut overrides);
    }
    // Non-tool fallback for unmatched think-tagged assistant history (round
    // 134): the Qwen3 template's `split` is only available in tool mode.
    // Matched think turns were replaced by sentinels above; normalize the
    // rest to the canonical stripped answer so rendering cannot fail on
    // `split` and the prompt matches the template's intent.
    let template_tool_mode = !effective_tools.is_empty()
        || render_msgs
            .iter()
            .any(|m| !m.tool_calls.is_empty() || m.tool_call_id.is_some() || m.role == "tool");
    if !template_tool_mode {
        if let Some(last_user) = render_msgs.iter().rposition(|m| m.role == "user") {
            normalize_unmatched_think_history(&mut render_msgs, last_user);
        }
    }
    if history_dbg {
        srv_log!(
            "[history] sanitize: enabled={} overrides={}",
            sh.history.is_enabled(),
            overrides.len()
        );
        if sh.tool_history.is_enabled() {
            srv_log!(
                "[history] tool sanitize: enabled={} total_overrides={}",
                sh.tool_history.is_enabled(),
                overrides.len()
            );
        }
        if think && !tools_on && sh.think_history.is_enabled() {
            srv_log!(
                "[history] think sanitize: enabled={} total_overrides={}",
                sh.think_history.is_enabled(),
                overrides.len()
            );
        }
    }
    let prompt = match sh.tok.render_chat_with_tools(&render_msgs, think, effective_tools) {
        Ok(text) => sh.tok.encode_with_overrides(&text, &overrides),
        Err(e) => return send_error(stream, 500, &format!("chat template: {e}")),
    };
    let (prompt, image_ranges) = if images.is_empty() {
        (prompt, Vec::new())
    } else {
        match &sh.vision {
            Some(v) => match v.expand_placeholders(prompt, &images) {
                Ok(v) => v,
                Err(e) => return send_error(stream, 400, &e),
            },
            None => return send_error(stream, 400, "image input requires `serve --mmproj <mmproj.gguf>`"),
        }
    };
    let params = build_params(&v, sh, json_object, json_schema, logit_bias);
    if constrained && params.logprobs {
        return send_error(
            stream,
            400,
            &format!("logprobs is not supported with response_format {rf_what}"),
        );
    }
    if constrained && (!params.stop_strings.is_empty() || !params.stop_token_ids.is_empty()) {
        return send_error(
            stream,
            400,
            &format!(
                "stop strings/token ids are not supported with response_format {rf_what}"
            ),
        );
    }
    // Streaming `logprobs` is supported on the plain chat path (baseline
    // generation: same per-token values as non-stream `chat_logprobs`). With
    // active tools the incremental tool-markup parser owns the SSE deltas and
    // has no per-token logprobs; reject that combination cleanly. Constrained
    // JSON + logprobs is rejected above (both stream and non-stream).
    if params.logprobs && stream_mode && tools_on {
        return send_error(
            stream,
            400,
            "logprobs is not supported with tools and stream=true (omit tools or use a non-streaming request)",
        );
    }
    let want_logprobs = params.logprobs;
    let n = match parse_n(&v) {
        Ok(n) => n,
        Err(e) => return send_error(stream, 400, &e),
    };
    let enforce = tool_choice_enforced(&tool_choice);
    // Prompt variants for enforced `tool_choice`: attempt 0 is the normal
    // prompt; attempts 1.. append a directive to the last user message.
    let mut prompts: Vec<(Vec<u32>, Vec<(usize, Vec<f32>)>)> = vec![(prompt, image_ranges)];
    if enforce {
        for attempt in 1..TOOL_ENFORCE_ATTEMPTS {
            let directive = tool_choice_directive(&tool_choice, attempt);
            let msgs2 = messages_with_directive(&render_msgs, &directive);
            let text = match sh.tok.render_chat_with_tools(&msgs2, think, effective_tools) {
                Ok(t) => t,
                Err(e) => return send_error(stream, 500, &format!("chat template: {e}")),
            };
            let ids = sh.tok.encode_with_overrides(&text, &overrides);
            let (p, ranges) = if images.is_empty() {
                (ids, Vec::new())
            } else {
                match &sh.vision {
                    Some(v) => match v.expand_placeholders(ids, &images) {
                        Ok(v) => v,
                        Err(e) => return send_error(stream, 400, &e),
                    },
                    None => return send_error(stream, 400, "image input requires `serve --mmproj <mmproj.gguf>`"),
                }
            };
            prompts.push((p, ranges));
        }
    }
    // Record exact generated content ids for later turns: plain assistant
    // content is recorded for every single-choice, non-thinking, image-free,
    // stop-string-free run — including prose-only replies inside tool-active
    // requests (a response that parsed into `tool_calls` goes to the separate
    // tool-call history instead). `n>1` choices are excluded. `derive_content_ids`
    // additionally refuses mismatched/truncated tokens.
    let history_ok = !think
        && n == 1
        && images.is_empty()
        && params.stop_strings.is_empty();
    // Tool-call-turn history uses its own map (Qwen4 effort-off only; the map
    // is disabled elsewhere) and only single-choice, non-thinking, tool-active
    // runs with no images/stop strings.
    let tool_history_ok = tools_on
        && !think
        && n == 1
        && images.is_empty()
        && params.stop_strings.is_empty();
    // Thinking-turn history (round 134): raw full-turn ids (including hidden
    // reasoning) are recorded only for thinking requests with no tools, a
    // single choice, and no images/stop strings; the map is enabled only for
    // qwen3/qwen3moe. Replay is gated on the same `think && !tools_on` in the
    // sanitize step above.
    let think_history_ok = think
        && !tools_on
        && n == 1
        && images.is_empty()
        && params.stop_strings.is_empty();
    let mut nonstream_results: Vec<GenResult> = Vec::new();
    let mut nonstream_parsed: Vec<Option<ParsedToolCalls>> = Vec::new();
    if !stream_mode {
        for i in 0..n {
            let mut pi = params.clone();
            if i > 0 && pi.sampling.temperature > 0.0 {
                pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
            }
            let (r, parsed) = if enforce {
                let (attempt, parsed) =
                    match run_enforced_tool_choice(sh, &prompts, &pi, &tools, &tool_choice, false) {
                        Ok(v) => v,
                        Err(e) => return send_error(stream, 500, &e),
                    };
                (attempt.result, parsed)
            } else {
                let rx = match submit(sh, prompts[0].0.clone(), pi, prompts[0].1.clone()) {
                    Ok(rx) => rx,
                    Err(e) => return send_error(stream, 500, &e),
                };
                let r = match collect_generation(rx) {
                    Ok(r) => r,
                    Err(e) => return send_error(stream, 500, &e),
                };
                let parsed = if tools_on {
                    parse_tool_response(&r.text)
                } else {
                    None
                };
                (r, parsed)
            };
            if history_ok && (!tools_on || parsed.is_none()) {
                record_plain_history(sh, &r, history_dbg);
            }
            maybe_record_tool_history(sh, &r, tool_history_ok, None);
            maybe_record_think_history(sh, &r, think_history_ok, history_dbg);
            nonstream_results.push(r);
            nonstream_parsed.push(parsed);
        }
    }
    let id = format!("chatcmpl-{}", unix_us());
    let created = unix_now();
    let model = get_str(&v, "model").unwrap_or_else(|| sh.model_id.clone());
    if !stream_mode {
        let stamp = unix_us();
        let usage = usage_of_many(&nonstream_results);
        let n_note = if n > 1 {
            format!(" [n={n}]")
        } else {
            String::new()
        };
        let mut choices = Vec::with_capacity(nonstream_results.len());
        for (i, mut r) in nonstream_results.into_iter().enumerate() {
            let parsed = nonstream_parsed[i].take();
            let tool_note = match &parsed {
                Some(p) => format!(" [tool_calls={}]", p.calls.len()),
                None => String::new(),
            };
            if !sh.quiet {
                srv_log!(
                    "[serve] chat {}: {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}{}{}",
                    id,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.prefill_tokens,
                    r.tokens.len(),
                    r.prefill_ms,
                    r.decode_ms,
                    r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
                    if r.finish_reason == "length" { " [length]" } else { "" },
                    tool_note,
                    n_note
                );
            }
            let (message, finish_reason) = match &parsed {
                Some(p) => (
                    json!({
                        "role": "assistant",
                        "content": p.content.clone().map(Value::String).unwrap_or(Value::Null),
                        "tool_calls": tool_calls_json(&p.calls, stamp + i as u128),
                    }),
                    "tool_calls".to_string(),
                ),
                None => (
                    json!({"role": "assistant", "content": std::mem::take(&mut r.text)}),
                    r.finish_reason.clone(),
                ),
            };
            choices.push(json!({
                "index": i,
                "message": message,
                "logprobs": if want_logprobs { chat_logprobs(&r, &sh.tok) } else { Value::Null },
                "finish_reason": finish_reason
            }));
        }
        return send_json(
            stream,
            200,
            &json!({
                "id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": choices,
                "usage": usage
            }),
        );
    }
    // ---------- streaming ----------
    // `n == 1` without enforced `tool_choice` keeps the exact legacy paths:
    // submit before the SSE head (worker errors are a 500 JSON error), then
    // either the incremental tool stream or the plain content/logprobs stream.
    // `n > 1` and enforced `tool_choice` use the multi-choice loop below.
    if n == 1 && !enforce {
        let rx = match submit(sh, prompts[0].0.clone(), params, prompts[0].1.clone()) {
            Ok(rx) => rx,
            Err(e) => return send_error(stream, 500, &e),
        };
        write_sse_head(stream)?;
        if tools_on {
            let done = handle_chat_tool_stream(stream, rx, &id, created, &model, sh.quiet)?;
            if let Some(d) = done {
                maybe_record_tool_history(sh, &d.result, tool_history_ok, Some(&d.call_names));
                // Prose-only reply in a tool-active request: a plain assistant
                // message for the next turn's history.
                if history_ok
                    && d.call_names.is_empty()
                    && parse_tool_response(&d.result.text).is_none()
                {
                    record_plain_history(sh, &d.result, history_dbg);
                }
            }
            return Ok(());
        }
        let base = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model});
        let mut first = base.clone();
        let mut first_choice = json!({"index": 0, "delta": {"role": "assistant"}, "finish_reason": null});
        if want_logprobs {
            // Role chunk carries no token logprobs; explicit null mirrors the
            // choices shape of the content chunks below.
            first_choice["logprobs"] = Value::Null;
        }
        first["choices"] = json!([first_choice]);
        write_sse(stream, &first)?;
        let mut st = StreamText::default();
        let mut err: Option<String> = None;
        let mut done: Option<GenResult> = None;
        for ev in rx {
            match ev {
                Event::PromptLogprobs(_) => {}
                Event::Token { text, logprob } => {
                    // Empty deltas (held-back U+FFFD, stop-string trim) keep their
                    // logprob entry buffered for the next emitted content chunk.
                    let Some(delta) = st.push(&text, logprob) else {
                        continue;
                    };
                    let entries = st.take_entries();
                    let choice = chat_stream_choice(
                        &delta,
                        &entries,
                        &|id: u32| sh.tok.decode(&[id]),
                        want_logprobs,
                    );
                    let mut chunk = base.clone();
                    chunk["choices"] = json!([choice]);
                    write_sse(stream, &chunk)?;
                }
                Event::Done(r) => {
                    done = Some(r);
                    break;
                }
                Event::Error(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = err {
            let _ = write_sse(stream, &sse_error_event(&e));
        }
        if let Some(r) = done {
            if history_ok {
                record_plain_history(sh, &r, history_dbg);
            }
            maybe_record_think_history(sh, &r, think_history_ok, history_dbg);
            if !sh.quiet {
                srv_log!(
                    "[serve] chat {} (stream): {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s)",
                    id,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.prefill_tokens,
                    r.tokens.len(),
                    r.prefill_ms,
                    r.decode_ms,
                    r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9)
                );
            }
            // Final tokens whose visible text was trimmed (stop string) or held
            // back (trailing U+FFFD) still generated a logprob entry; emit them in
            // an empty-content chunk so streamed `logprobs.content` has exactly one
            // entry per generated token, matching non-stream `chat_logprobs`.
            if want_logprobs && st.has_pending() {
                let entries = st.take_entries();
                let choice = chat_stream_choice(
                    "",
                    &entries,
                    &|id: u32| sh.tok.decode(&[id]),
                    true,
                );
                let mut chunk = base.clone();
                chunk["choices"] = json!([choice]);
                write_sse(stream, &chunk)?;
            }
            let mut fin = base.clone();
            let mut fin_choice = json!({"index": 0, "delta": {}, "finish_reason": r.finish_reason});
            if want_logprobs {
                // Finish chunk never carries token logprobs.
                fin_choice["logprobs"] = Value::Null;
            }
            fin["choices"] = json!([fin_choice]);
            fin["usage"] = usage_of(&r);
            write_sse(stream, &fin)?;
        }
        return stream
            .write_all(b"data: [DONE]\n\n")
            .and_then(|_| stream.flush())
            .map_err(|e| format!("write: {e}"));
    }

    // ---------- multi-choice / enforced streaming ----------
    // Choices are generated sequentially from the same prompt (`n` in 1..=8;
    // choice `i` gets seed `seed+i` when sampling), each choice's chunks carry
    // its own `choices[i].index` (role chunk -> content/tool deltas -> finish
    // `{"index": i, "delta": {}, "finish_reason": ...}`), and after all choices
    // complete a final `choices: []` chunk carries the aggregate `usage`
    // (prompt counted once, completion tokens summed, cached from choice 0) —
    // the same accounting as non-streaming `n>1`. Streaming `logprobs`/tool
    // deltas are supported per choice (tools+stream+logprobs stays 400 above).
    // Enforced `tool_choice` retries before emitting anything for its choice;
    // a failure emits the SSE error event and no usage/finish for the failed
    // choice (choices already completed stay written), then `[DONE]`.
    write_sse_head(stream)?;
    let base = chat_chunk_base(&id, created, &model);
    let stamp = unix_us();
    let mut results: Vec<GenResult> = Vec::new();
    let mut failed: Option<String> = None;
    'choices: for i in 0..n {
        let mut pi = params.clone();
        if i > 0 && pi.sampling.temperature > 0.0 {
            pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
        }
        if tools_on && enforce {
            // Buffer each attempt, validate, then emit the parsed chunks.
            let (attempt, _parsed) =
                match run_enforced_tool_choice(sh, &prompts, &pi, &tools, &tool_choice, true) {
                    Ok(v) => v,
                    Err(e) => {
                        failed = Some(e);
                        break 'choices;
                    }
                };
            let r = &attempt.result;
            let events = tool_stream_events_for_generation(&attempt.visibles, &r.text);
            let names: Vec<String> = event_call_names(&events)
                .iter()
                .map(|s| s.to_string())
                .collect();
            emit_chat_tool_events_buffered(
                stream,
                &base,
                stamp + i as u128,
                i,
                r,
                &events,
                n == 1,
                sh.quiet,
            )?;
            maybe_record_tool_history(sh, r, tool_history_ok, Some(&names));
            results.push(attempt.result);
            continue 'choices;
        }
        if tools_on {
            // `auto` tool stream, one choice at a time (incremental).
            let rx = match submit(sh, prompts[0].0.clone(), pi, prompts[0].1.clone()) {
                Ok(rx) => rx,
                Err(e) => {
                    failed = Some(e);
                    break 'choices;
                }
            };
            match emit_chat_tool_choice_stream(
                stream,
                &base,
                stamp + i as u128,
                i,
                rx,
                n == 1,
                sh.quiet,
            )? {
                ToolChoiceOutcome::Done(d) => {
                    maybe_record_tool_history(sh, &d.result, tool_history_ok, Some(&d.call_names));
                    results.push(d.result);
                }
                ToolChoiceOutcome::GenError(e) => {
                    failed = Some(e);
                    break 'choices;
                }
            }
            continue 'choices;
        }
        // Plain content stream (no active tools).
        let rx = match submit(sh, prompts[0].0.clone(), pi, prompts[0].1.clone()) {
            Ok(rx) => rx,
            Err(e) => {
                failed = Some(e);
                break 'choices;
            }
        };
        let mut role = base.clone();
        role["choices"] = json!([chat_stream_role_choice(i, want_logprobs)]);
        write_sse(stream, &role)?;
        let mut st = StreamText::default();
        let mut gen_err: Option<String> = None;
        let mut done: Option<GenResult> = None;
        for ev in rx {
            match ev {
                Event::PromptLogprobs(_) => {}
                Event::Token { text, logprob } => {
                    let Some(delta) = st.push(&text, logprob) else {
                        continue;
                    };
                    let entries = st.take_entries();
                    let choice = chat_stream_choice_at(
                        i,
                        &delta,
                        &entries,
                        &|id: u32| sh.tok.decode(&[id]),
                        want_logprobs,
                    );
                    let mut chunk = base.clone();
                    chunk["choices"] = json!([choice]);
                    write_sse(stream, &chunk)?;
                }
                Event::Done(r) => {
                    done = Some(r);
                    break;
                }
                Event::Error(e) => {
                    gen_err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = gen_err {
            failed = Some(e);
            break 'choices;
        }
        let Some(r) = done else {
            failed = Some("generation ended without a result".into());
            break 'choices;
        };
        if !sh.quiet {
            srv_log!(
                "[serve] chat {} (stream): {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}",
                id,
                r.prompt_tokens,
                r.cached_tokens,
                r.prefill_tokens,
                r.tokens.len(),
                r.prefill_ms,
                r.decode_ms,
                r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
                if n > 1 { format!(" [n={n}]") } else { String::new() }
            );
        }
        if want_logprobs && st.has_pending() {
            let entries = st.take_entries();
            let choice = chat_stream_choice_at(
                i,
                "",
                &entries,
                &|id: u32| sh.tok.decode(&[id]),
                true,
            );
            let mut chunk = base.clone();
            chunk["choices"] = json!([choice]);
            write_sse(stream, &chunk)?;
        }
        let mut fin = base.clone();
        let mut fin_choice = json!({"index": i, "delta": {}, "finish_reason": r.finish_reason});
        if want_logprobs {
            fin_choice["logprobs"] = Value::Null;
        }
        fin["choices"] = json!([fin_choice]);
        if n == 1 {
            fin["usage"] = usage_of(&r);
        }
        write_sse(stream, &fin)?;
        results.push(r);
    }
    if let Some(e) = failed {
        let _ = write_sse(stream, &sse_error_event(&e));
    } else if n > 1 {
        let mut usage_chunk = base.clone();
        usage_chunk["choices"] = json!([]);
        usage_chunk["usage"] = usage_of_many(&results);
        write_sse(stream, &usage_chunk)?;
    }
    stream
        .write_all(b"data: [DONE]\n\n")
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    #[test]
    fn image_url_bytes_data_and_paths() {
        let payload = [0x89u8, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3];
        let b64 = base64::engine::general_purpose::STANDARD.encode(payload);
        assert_eq!(
            image_url_bytes(&format!("data:image/png;base64,{b64}")).unwrap(),
            payload
        );
        assert!(image_url_bytes("data:image/png,rawbytes").unwrap_err().contains("base64"));
        assert!(image_url_bytes("data:image/png;base64").unwrap_err().contains("comma"));
        assert!(image_url_bytes("data:image/png;base64,!!!").unwrap_err().contains("base64"));
        assert!(image_url_bytes("https://example.com/a.png")
            .unwrap_err()
            .contains("HTTP fetch not supported"));

        let p = std::env::temp_dir().join(format!(
            "inferdna2_r76_img_{}.bin",
            std::process::id()
        ));
        std::fs::write(&p, payload).unwrap();
        let plain = p.to_string_lossy().to_string();
        assert_eq!(image_url_bytes(&plain).unwrap(), payload);
        let slash = plain.replace('\\', "/");
        #[cfg(windows)]
        let file_url = format!("file:///{slash}");
        #[cfg(not(windows))]
        let file_url = format!("file://{slash}");
        assert_eq!(image_url_bytes(&file_url).unwrap(), payload);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn image_url_missing_file_errors() {
        let p = std::env::temp_dir().join("inferdna2_r76_does_not_exist.png");
        let e = image_url_bytes(p.to_string_lossy().as_ref()).unwrap_err();
        assert!(e.contains("read image"), "{e}");
    }

    #[test]
    fn diagnostics_views_report_slots_and_metrics() {
        let st = ServerState {
            requests_total: 3,
            errors_total: 1,
            prompt_tokens_total: 90,
            cached_prompt_tokens_total: 28,
            generated_tokens_total: 24,
            queue_depth: 2,
            last_prompt_tokens: 28,
            last_cached_tokens: 28,
            last_prefill_ms: 0.0,
            last_decode_ms: 190.5,
            last_error: None,
            cached_prefix_tokens: 35,
            snapshot_budget_bytes: 2048 * 1024 * 1024,
            snapshot_max: 48,
            snapshot_entries: 1,
            snapshot_bytes: 66,
            slots: vec![crate::session::SnapshotSlot {
                pos: 28,
                tokens: 28,
                bytes: 66,
                kind: "prefill",
                last_used: 4,
            }],
        };
        let v = slots_json(&st, "qwen4");
        assert_eq!(v["object"], "list");
        assert_eq!(v["model"], "qwen4");
        assert_eq!(v["data"][0]["kind"], "prefill");
        assert_eq!(v["data"][0]["pos"], 28);
        assert_eq!(v["data"][0]["tokens"], 28);
        assert_eq!(v["data"][0]["bytes"], 66);
        assert_eq!(v["snapshot_entries"], 1);
        assert_eq!(v["snapshot_bytes"], 66);
        assert_eq!(v["snapshot_budget_mib"], 2048);
        assert_eq!(v["snapshot_max"], 48);
        assert_eq!(v["cached_prefix_tokens"], 35);
        assert_eq!(v["queue_depth"], 2);
        let m = metrics_text(&st, 1000, 1012);
        for needle in [
            "inferdna2_up 1\n",
            "inferdna2_uptime_seconds 12\n",
            "inferdna2_requests_total 3\n",
            "inferdna2_errors_total 1\n",
            "inferdna2_prompt_tokens_total 90\n",
            "inferdna2_cached_prompt_tokens_total 28\n",
            "inferdna2_generated_tokens_total 24\n",
            "inferdna2_queue_depth 2\n",
            "inferdna2_cached_prefix_tokens 35\n",
            "inferdna2_snapshot_entries 1\n",
            "inferdna2_snapshot_bytes 66\n",
            "inferdna2_snapshot_budget_bytes 2147483648\n",
            "inferdna2_snapshot_max 48\n",
            "inferdna2_last_cached_prompt_tokens 28\n",
            "inferdna2_last_decode_ms 190.500\n",
        ] {
            assert!(m.contains(needle), "missing {needle:?} in:\n{m}");
        }
        // Every non-comment line is `inferdna2_* <numeric>`.
        for line in m.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let mut it = line.split_whitespace();
            let name = it.next().unwrap();
            let val = it.next().unwrap();
            assert!(name.starts_with("inferdna2_"), "bad metric line: {line}");
            val.parse::<f64>().unwrap_or_else(|_| panic!("non-numeric value: {line}"));
        }
    }

    fn weather_tool() -> Value {
        json!({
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
        })
    }

    #[test]
    fn parse_tools_validates_function_tools() {
        assert!(parse_tools(&json!({})).unwrap().is_empty());
        assert!(parse_tools(&json!({"tools": null})).unwrap().is_empty());
        assert!(parse_tools(&json!({"tools": []})).unwrap().is_empty());
        let tools = parse_tools(&json!({"tools": [weather_tool()]})).unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        // Non-array / wrong type / missing function or name / bad parameters.
        assert!(parse_tools(&json!({"tools": "x"}))
            .unwrap_err()
            .contains("array"));
        assert!(parse_tools(&json!({"tools": [{"type": "code_interpreter"}]}))
            .unwrap_err()
            .contains("type must be 'function'"));
        assert!(parse_tools(&json!({"tools": [{"type": "function"}]}))
            .unwrap_err()
            .contains("function must be an object"));
        assert!(
            parse_tools(&json!({"tools": [{"type": "function", "function": {}}]}))
                .unwrap_err()
                .contains("function.name")
        );
        assert!(parse_tools(&json!({
            "tools": [{"type": "function", "function": {"name": "f", "parameters": "x"}}]
        }))
        .unwrap_err()
        .contains("parameters"));
    }

    #[test]
    fn parse_tool_choice_accepts_openai_forms() {
        let tools = vec![weather_tool()];
        assert_eq!(
            parse_tool_choice(&json!({}), &tools).unwrap(),
            ToolChoice::Auto
        );
        assert_eq!(
            parse_tool_choice(&json!({"tool_choice": null}), &tools).unwrap(),
            ToolChoice::Auto
        );
        assert_eq!(
            parse_tool_choice(&json!({"tool_choice": "auto"}), &tools).unwrap(),
            ToolChoice::Auto
        );
        assert_eq!(
            parse_tool_choice(&json!({"tool_choice": "none"}), &tools).unwrap(),
            ToolChoice::None
        );
        assert_eq!(
            parse_tool_choice(&json!({"tool_choice": "required"}), &tools).unwrap(),
            ToolChoice::Required
        );
        assert_eq!(
            parse_tool_choice(
                &json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
                &tools
            )
            .unwrap(),
            ToolChoice::Function("get_weather".into())
        );
        // Invalid values.
        assert!(parse_tool_choice(&json!({"tool_choice": "always"}), &tools)
            .unwrap_err()
            .contains("unsupported tool_choice"));
        assert!(parse_tool_choice(&json!({"tool_choice": "required"}), &[])
            .unwrap_err()
            .contains("non-empty 'tools'"));
        assert!(parse_tool_choice(
            &json!({"tool_choice": {"type": "function", "function": {"name": "nope"}}}),
            &tools
        )
        .unwrap_err()
        .contains("not one of the provided tools"));
        assert!(parse_tool_choice(
            &json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}),
            &[]
        )
        .unwrap_err()
        .contains("non-empty 'tools'"));
        assert!(parse_tool_choice(&json!({"tool_choice": 3}), &tools)
            .unwrap_err()
            .contains("string or object"));
        // Activation semantics: "none" disables tools.
        assert!(!tools_enabled(&[], &ToolChoice::Auto));
        assert!(!tools_enabled(&tools, &ToolChoice::None));
        assert!(tools_enabled(&tools, &ToolChoice::Auto));
        assert!(tools_enabled(&tools, &ToolChoice::Required));
        assert!(tools_enabled(
            &tools,
            &ToolChoice::Function("get_weather".into())
        ));
    }

    #[test]
    fn parse_tool_calls_json_forms() {
        // Single JSON call with surrounding whitespace.
        let calls = parse_tool_calls(
            "  <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n",
        )
        .unwrap();
        assert_eq!(
            calls,
            vec![ParsedToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "Paris"}),
            }]
        );
        // Multiple blocks, arguments as a JSON-encoded string.
        let text = "<tool_call>{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Paris\\\"}\"}</tool_call>\n<tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call>";
        let calls = parse_tool_calls(text).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments, json!({"city": "Paris"}));
        assert_eq!(
            calls[1],
            ParsedToolCall {
                name: "get_time".into(),
                arguments: json!({}),
            }
        );
        // Missing arguments defaults to {}; OpenAI-style function wrapper accepted.
        let calls = parse_tool_calls("<tool_call>{\"name\": \"ping\"}</tool_call>").unwrap();
        assert_eq!(calls[0].arguments, json!({}));
        let calls = parse_tool_calls(
            "<tool_call>{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":{\"x\":1}}}</tool_call>",
        )
        .unwrap();
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments, json!({"x": 1}));
        // Non-whitespace text outside the blocks is prose: the call still
        // parses and the prose is preserved (markup removed from content).
        let p = parse_tool_response(
            "Sure! <tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>",
        )
        .unwrap();
        assert_eq!(
            p.calls,
            vec![ParsedToolCall {
                name: "get_weather".into(),
                arguments: json!({}),
            }]
        );
        assert_eq!(p.content.as_deref(), Some("Sure!"));
        // Whitespace-only text outside the blocks is not prose.
        let p = parse_tool_response(
            "  \n<tool_call>{\"name\": \"ping\"}</tool_call>\n\t ",
        )
        .unwrap();
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.content, None);
        // Malformed JSON / missing name / bare JSON / no markup.
        assert!(parse_tool_calls(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}</tool_call>"
        )
        .is_none());
        assert!(parse_tool_calls("<tool_call>{\"arguments\": {}}</tool_call>").is_none());
        assert!(parse_tool_calls("{\"name\": \"get_weather\", \"arguments\": {}}").is_none());
        assert!(parse_tool_calls("no tool call here").is_none());
        // Reasoning prefix ending at the think close tag before the call is ignored.
        let text = "Let me check the weather.\u{3c}/think\u{3e}\n<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>";
        assert_eq!(parse_tool_calls(text).unwrap()[0].name, "get_weather");
    }

    #[test]
    fn parse_tool_calls_xml_forms() {
        // Qwen3.5 / Qwen4 XML form (the exact layout the templates render).
        let text = "\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n";
        let calls = parse_tool_calls(text).unwrap();
        assert_eq!(
            calls,
            vec![ParsedToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "Paris"}),
            }]
        );
        // Multiple blocks, multiple parameters, nested JSON object value.
        let text = "<tool_call>\n<function=search>\n<parameter=query>\nrust lang\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=filters>\n{\"lang\":\"en\"}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let calls = parse_tool_calls(text).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments,
            json!({"query": "rust lang", "limit": "5", "filters": {"lang": "en"}})
        );
        assert_eq!(
            calls[1],
            ParsedToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "Paris"}),
            }
        );
        // Two functions in one block.
        let text = "<tool_call><function=a></function><function=b><parameter=x>1</parameter></function></tool_call>";
        let calls = parse_tool_calls(text).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0],
            ParsedToolCall {
                name: "a".into(),
                arguments: json!({}),
            }
        );
        assert_eq!(
            calls[1],
            ParsedToolCall {
                name: "b".into(),
                arguments: json!({"x": "1"}),
            }
        );
        // Trailing non-whitespace text is preserved as prose (new round-129
        // behavior); an empty function name still fails the whole parse.
        let p = parse_tool_response("<tool_call><function=a></function></tool_call> and more")
            .unwrap();
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].name, "a");
        assert_eq!(p.content.as_deref(), Some("and more"));
        assert!(parse_tool_calls("<tool_call><function=>x</function></tool_call>").is_none());
    }

    #[test]
    fn parse_tool_response_preserves_prose_around_tool_calls() {
        // Live Qwen4 shape: a prose preamble before the XML tool call.
        let text = "I'll check the weather in Paris for you right away.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let p = parse_tool_response(text).unwrap();
        assert_eq!(
            p.calls,
            vec![ParsedToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "Paris"}),
            }]
        );
        assert_eq!(
            p.content.as_deref(),
            Some("I'll check the weather in Paris for you right away.")
        );
        // Trailing whitespace after the block is not prose.
        let p = parse_tool_response(&format!("{text}\n\n")).unwrap();
        assert_eq!(p.content.as_deref(), Some("I'll check the weather in Paris for you right away."));

        // Prose before, between and after multiple blocks is kept in order.
        let text = "First I'll look it up.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\nThen I'll answer.\n<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>\nDone.";
        let p = parse_tool_response(text).unwrap();
        assert_eq!(p.calls.len(), 2);
        assert_eq!(p.calls[0].name, "get_weather");
        assert_eq!(p.calls[1].name, "get_time");
        assert_eq!(
            p.content.as_deref(),
            Some("First I'll look it up.\nThen I'll answer.\nDone.")
        );
        let content = p.content.clone().unwrap_or_default();
        for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
            assert!(!content.contains(needle), "markup leaked into content: {content}");
        }

        // Prose before a JSON-form call, and prose after a think close tag.
        let p = parse_tool_response(
            "Sure! <tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>",
        )
        .unwrap();
        assert_eq!(p.calls[0].name, "get_weather");
        assert_eq!(p.content.as_deref(), Some("Sure!"));
        let text = "Let me check.\u{3c}/think\u{3e}Checking now.<tool_call>{\"name\": \"ping\"}</tool_call>";
        let p = parse_tool_response(text).unwrap();
        assert_eq!(p.calls[0].name, "ping");
        assert_eq!(p.content.as_deref(), Some("Checking now."));

        // Pure markup (only whitespace around the blocks) => no prose.
        let p = parse_tool_response(
            " \n<tool_call>\n<function=a></function>\n</tool_call>\n<tool_call>\n<function=b></function>\n</tool_call>\n ",
        )
        .unwrap();
        assert_eq!(p.calls.len(), 2);
        assert_eq!(p.content, None);

        // A malformed block still fails the whole parse even with prose, so
        // the caller falls back to plain content (existing behavior).
        assert!(parse_tool_response("Sure. <tool_call>{\"arguments\": {}}</tool_call>").is_none());
        assert!(parse_tool_response("Use <tool_call> for calls.").is_none());
        assert!(parse_tool_response("just prose").is_none());
        assert!(parse_tool_response("").is_none());
    }

    #[test]
    fn tool_calls_json_encodes_openai_shape() {
        let calls = vec![
            ParsedToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "Paris"}),
            },
            ParsedToolCall {
                name: "get_time".into(),
                arguments: json!({}),
            },
        ];
        let v = tool_calls_json(&calls, 0x1234);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0]["type"], "function");
        assert_eq!(v[0]["function"]["name"], "get_weather");
        assert_eq!(v[0]["function"]["arguments"], "{\"city\":\"Paris\"}");
        let id0 = v[0]["id"].as_str().unwrap();
        let id1 = v[1]["id"].as_str().unwrap();
        assert!(id0.starts_with("call_"), "{id0}");
        assert!(id1.starts_with("call_"), "{id1}");
        assert_ne!(id0, id1);
        assert_eq!(v[1]["function"]["arguments"], "{}");
    }

    #[test]
    fn parse_message_tool_calls_roundtrips_arguments() {
        let m = json!({"tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
            {"function": {"name": "ping", "arguments": "{}"}}
        ]});
        let calls = parse_message_tool_calls(&m, 1).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].kind, "function");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, json!({"city": "Paris"}));
        assert_eq!(calls[1].id, "");
        assert_eq!(calls[1].function.arguments, json!({}));
        // Non-JSON argument string is preserved verbatim (Qwen3 string branch).
        let m = json!({"tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "raw args"}}]});
        let calls = parse_message_tool_calls(&m, 0).unwrap();
        assert_eq!(calls[0].function.arguments, json!("raw args"));
        // Validation errors.
        let err = parse_message_tool_calls(&json!({"tool_calls": "x"}), 2).unwrap_err();
        assert!(err.contains("messages[2].tool_calls must be an array"), "{err}");
        let err = parse_message_tool_calls(
            &json!({"tool_calls": [{"id": "c", "type": "code", "function": {"name": "f"}}]}),
            0,
        )
        .unwrap_err();
        assert!(err.contains("only 'function'"), "{err}");
        let err = parse_message_tool_calls(
            &json!({"tool_calls": [{"id": "c", "function": {}}]}),
            0,
        )
        .unwrap_err();
        assert!(err.contains("function.name"), "{err}");
    }

    // ----- streaming with active tools (incremental SSE emission) -----

    fn test_gen_result(text: &str, finish_reason: &str) -> GenResult {
        GenResult {
            tokens: vec![11, 22, 33],
            text: text.to_string(),
            prompt_tokens: 10,
            cached_tokens: 4,
            prefill_tokens: 6,
            prefill_ms: 12.0,
            decode_ms: 34.0,
            finish_reason: finish_reason.to_string(),
            spec_drafted: 0,
            spec_accepted: 0,
            logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
        }
    }

    /// Drive the parser with appended token pieces (real `Event::Token.text` is
    /// cumulative, so the handler derives appended deltas with
    /// `stream_visible` / `stream_delta`). Returns the per-piece events and the
    /// events emitted by `finish`.
    fn drive_parser(
        pieces: &[&str],
    ) -> (Vec<Vec<ToolStreamEvent>>, Vec<ToolStreamEvent>, ToolStreamParser) {
        let mut parser = ToolStreamParser::new();
        let mut per = Vec::new();
        let mut cum = String::new();
        let mut prev = String::new();
        for p in pieces {
            cum.push_str(p);
            let clean = crate::session::stream_visible(&cum);
            let delta = crate::session::stream_delta(&prev, clean);
            prev = clean.to_string();
            per.push(if delta.is_empty() {
                Vec::new()
            } else {
                parser.push_append(&delta)
            });
        }
        let mut tail = Vec::new();
        parser.finish(&mut tail);
        (per, tail, parser)
    }

    fn flatten_events(per: &[Vec<ToolStreamEvent>], tail: &[ToolStreamEvent]) -> Vec<ToolStreamEvent> {
        let mut out = Vec::new();
        for v in per {
            out.extend(v.iter().cloned());
        }
        out.extend(tail.iter().cloned());
        out
    }

    /// Assemble `(content, [(index, name, arguments)])` from parser events.
    fn assemble_parser(events: &[ToolStreamEvent]) -> (String, Vec<(usize, String, String)>) {
        let mut content = String::new();
        let mut calls: Vec<(usize, String, String)> = Vec::new();
        for e in events {
            match e {
                ToolStreamEvent::Content(s) => content.push_str(s),
                ToolStreamEvent::ToolStart { index, name } => {
                    while calls.len() <= *index {
                        calls.push((calls.len(), String::new(), String::new()));
                    }
                    calls[*index].1 = name.clone();
                }
                ToolStreamEvent::ToolArgs { index, fragment } => {
                    while calls.len() <= *index {
                        calls.push((calls.len(), String::new(), String::new()));
                    }
                    calls[*index].2.push_str(fragment);
                }
            }
        }
        (content, calls)
    }

    /// Cumulative `Event::Token` events for `pieces` (the shape the worker
    /// sends: each token carries all visible text so far).
    fn token_events(pieces: &[&str]) -> Vec<Event> {
        let mut out = Vec::new();
        let mut cum = String::new();
        for p in pieces {
            cum.push_str(p);
            out.push(Event::Token {
                text: cum.clone(),
                logprob: None,
            });
        }
        out
    }

    /// Parse an SSE body: every non-empty line must be a `data: ` line and the
    /// body must end with `data: [DONE]\n\n`.
    fn parse_sse(body: &str) -> Vec<Value> {
        assert!(body.ends_with("data: [DONE]\n\n"), "missing [DONE]: {body}");
        let mut out = Vec::new();
        for line in body.lines() {
            if line.is_empty() {
                continue;
            }
            let p = line
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("unexpected SSE line: {line:?}"));
            if p == "[DONE]" {
                continue;
            }
            out.push(serde_json::from_str::<Value>(p).unwrap());
        }
        out
    }

    #[derive(Debug, Default)]
    struct SseCall {
        id: String,
        kind: String,
        name: String,
        args: String,
    }

    /// Assemble streamed chunks: content, tool calls (fragments concatenated),
    /// finish_reason, usage.
    fn assemble_sse(chunks: &[Value]) -> (String, Vec<SseCall>, Option<String>, Option<Value>) {
        let mut content = String::new();
        let mut calls: Vec<SseCall> = Vec::new();
        let mut finish: Option<String> = None;
        let mut usage: Option<Value> = None;
        for c in chunks {
            let ch = &c["choices"][0];
            let d = &ch["delta"];
            if let Some(s) = d.get("content").and_then(|x| x.as_str()) {
                content.push_str(s);
            }
            if let Some(arr) = d.get("tool_calls").and_then(|x| x.as_array()) {
                for tc in arr {
                    let idx = tc["index"].as_u64().expect("tool_call index") as usize;
                    while calls.len() <= idx {
                        calls.push(SseCall::default());
                    }
                    if let Some(s) = tc.get("id").and_then(|x| x.as_str()) {
                        calls[idx].id = s.to_string();
                    }
                    if let Some(s) = tc.get("type").and_then(|x| x.as_str()) {
                        calls[idx].kind = s.to_string();
                    }
                    if let Some(f) = tc.get("function") {
                        if let Some(s) = f.get("name").and_then(|x| x.as_str()) {
                            calls[idx].name = s.to_string();
                        }
                        if let Some(s) = f.get("arguments").and_then(|x| x.as_str()) {
                            calls[idx].args.push_str(s);
                        }
                    }
                }
            }
            if let Some(fr) = ch.get("finish_reason").and_then(|x| x.as_str()) {
                finish = Some(fr.to_string());
            }
            if let Some(u) = c.get("usage") {
                usage = Some(u.clone());
            }
        }
        (content, calls, finish, usage)
    }

    /// Feed `events` through `handle_chat_tool_stream` over a loopback socket
    /// and return `(handler result, raw SSE body)`.
    fn run_tool_stream(events: Vec<Event>) -> (Result<(), String>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let (tx, rx) = mpsc::channel::<Event>();
        for ev in events {
            tx.send(ev).unwrap();
        }
        drop(tx);
        let res = handle_chat_tool_stream(&mut server, rx, "chatcmpl-test", 123, "m", true)
            .map(|_| ());
        drop(server);
        let mut body = String::new();
        let mut buf = [0u8; 4096];
        loop {
            match client.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => body.push_str(std::str::from_utf8(&buf[..n]).unwrap()),
                Err(e) => panic!("read SSE body: {e}"),
            }
        }
        (res, body)
    }

    /// `call_<stamp:016x><index:04x>` id shape check.
    fn assert_call_id(id: &str) {
        assert!(id.starts_with("call_"), "bad call id: {id}");
        assert_eq!(id.len(), 5 + 16 + 4, "bad call id length: {id}");
        assert!(
            id[5..].chars().all(|c| c.is_ascii_hexdigit()),
            "bad call id hex: {id}"
        );
    }

    #[test]
    fn tool_stream_json_emits_name_then_args_before_close() {
        // Qwen3 JSON markup split mid-tag, mid-name, mid-argument and before
        // the closing tag, to prove emission is incremental.
        let pieces = [
            "  <tool_",
            "call>\n{\"na",
            "me\": \"get_weather\", \"arguments\": {\"city\": \"Par",
            "is\"}}",
            "</tool_call>\n",
        ];
        let (per, tail, parser) = drive_parser(&pieces);
        // Partial `<tool_` is held: no markup / content leaks.
        assert!(per[0].is_empty(), "{:?}", per[0]);
        // Open tag + partial JSON name: still nothing to emit.
        assert!(per[1].is_empty(), "{:?}", per[1]);
        // `"name"` parsed: the tool start (index/name) arrives immediately,
        // before any arguments exist.
        assert_eq!(
            per[2],
            vec![ToolStreamEvent::ToolStart {
                index: 0,
                name: "get_weather".into()
            }]
        );
        // Argument value closes: canonical argument fragment(s) arrive before
        // `</tool_call>` is generated.
        assert!(!per[3].is_empty(), "no argument fragments at value close");
        assert!(
            per[3]
                .iter()
                .all(|e| matches!(e, ToolStreamEvent::ToolArgs { index: 0, .. })),
            "{:?}",
            per[3]
        );
        // Closing tag: validation only; nothing new is emitted.
        assert!(per[4].is_empty(), "{:?}", per[4]);
        assert!(tail.is_empty(), "{:?}", tail);

        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        assert_eq!(content, "");
        let full = "  <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n";
        let nonstream = parse_tool_response(full.trim()).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "get_weather");
        assert_eq!(calls[0].2, nonstream.calls[0].arguments_string());
        assert_eq!(calls[0].2, "{\"city\":\"Paris\"}");
        assert_eq!(parser.call_count(), 1);
        // No content/tool event ever carries raw markup.
        for e in &events {
            if let ToolStreamEvent::Content(s) = e {
                for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
                    assert!(!s.contains(needle), "markup leaked: {s}");
                }
            }
        }
    }

    #[test]
    fn tool_stream_prose_streams_before_and_after_call() {
        let prose = "Let me check the weather for you.";
        let full = format!(
            "{prose} <tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Paris\"}}}}\n</tool_call>\nThen I'll answer."
        );
        let pieces = [
            "Let me ",
            "check the weather for you. ",
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n",
            "Then I'll answer.",
        ];
        let (per, tail, _) = drive_parser(&pieces);
        // The prose streams before the block is even seen.
        assert_eq!(per[0], vec![ToolStreamEvent::Content("Let me".into())]);
        assert_eq!(
            per[1],
            vec![ToolStreamEvent::Content(" check the weather for you.".into())]
        );
        // The call's start + args are emitted as the block closes in piece 2.
        assert!(
            per[2]
                .iter()
                .any(|e| matches!(e, ToolStreamEvent::ToolStart { index: 0, name } if name == "get_weather")),
            "{:?}",
            per[2]
        );
        assert!(
            per[2]
                .iter()
                .any(|e| matches!(e, ToolStreamEvent::ToolArgs { index: 0, .. })),
            "{:?}",
            per[2]
        );
        // Prose after the call streams with the non-stream `\n` piece join.
        assert_eq!(
            per[3],
            vec![ToolStreamEvent::Content("\nThen I'll answer.".into())]
        );
        assert!(tail.is_empty(), "{:?}", tail);

        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        let nonstream = parse_tool_response(&full).unwrap();
        assert_eq!(Some(content.clone()), nonstream.content);
        assert_eq!(content, "Let me check the weather for you.\nThen I'll answer.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, nonstream.calls[0].name);
        assert_eq!(calls[0].2, nonstream.calls[0].arguments_string());
        for needle in ["<tool_call>", "</tool_call>"] {
            assert!(!content.contains(needle), "markup leaked: {content}");
        }
    }

    #[test]
    fn tool_stream_multiple_json_calls_canonical_args_and_global_indices() {
        // Two JSON blocks with prose around/between them; arguments keys are
        // emitted out of order by the model and must still match the
        // non-stream canonical (sorted-key, compact) `arguments_string()`.
        let full = "First I'll look it up.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"celsius\", \"city\": \"Paris\"}}\n</tool_call>\nThen the time.\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\", \"format\": \"24h\"}}\n</tool_call>\nDone.";
        let pieces = [
            "First I'll look it up.\n<tool_",
            "call>\n{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"celsius\", \"city\": \"Par",
            "is\"}}\n</tool_call>\nThen the time.\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"UTC\", \"format\": \"24h\"}}\n</tool_call>\nDone.",
        ];
        let (per, tail, _) = drive_parser(&pieces);
        // Piece 0: prose before the (partial) open tag streams immediately.
        assert_eq!(
            per[0],
            vec![ToolStreamEvent::Content("First I'll look it up.".into())]
        );
        // Piece 1: name parsed -> start chunk for call 0, args not yet closed.
        assert_eq!(
            per[1],
            vec![ToolStreamEvent::ToolStart {
                index: 0,
                name: "get_weather".into()
            }]
        );
        // Piece 2: args fragments for call 0, interleaved prose, then call 1
        // (start + args), trailing prose.
        let p2 = &per[2];
        let pos = |pred: &dyn Fn(&ToolStreamEvent) -> bool| -> Vec<usize> {
            p2.iter().enumerate().filter(|(_, e)| pred(e)).map(|(i, _)| i).collect()
        };
        let start0 = pos(&|e| matches!(e, ToolStreamEvent::ToolStart { index: 0, .. }));
        let args0 = pos(&|e| matches!(e, ToolStreamEvent::ToolArgs { index: 0, .. }));
        let start1 = pos(&|e| matches!(e, ToolStreamEvent::ToolStart { index: 1, .. }));
        let args1 = pos(&|e| matches!(e, ToolStreamEvent::ToolArgs { index: 1, .. }));
        assert_eq!(start0.len(), 0, "call 0 start was in piece 1");
        assert!(!args0.is_empty(), "no arg fragments for call 0: {p2:?}");
        assert_eq!(start1.len(), 1, "call 1 start missing: {p2:?}");
        assert!(!args1.is_empty(), "no arg fragments for call 1: {p2:?}");
        let mid_content = pos(&|e| matches!(e, ToolStreamEvent::Content(s) if s == "\nThen the time."));
        assert_eq!(mid_content.len(), 1, "prose between calls missing: {p2:?}");
        assert!(mid_content[0] > *args0.last().unwrap() && mid_content[0] < start1[0]);
        let end_content = pos(&|e| matches!(e, ToolStreamEvent::Content(s) if s == "\nDone."));
        assert_eq!(end_content.len(), 1, "trailing prose missing: {p2:?}");
        assert!(end_content[0] > *args1.last().unwrap());
        assert!(tail.is_empty(), "{:?}", tail);

        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        let nonstream = parse_tool_response(&full).unwrap();
        assert_eq!(Some(content.clone()), nonstream.content);
        assert_eq!(content, "First I'll look it up.\nThen the time.\nDone.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls.len(), nonstream.calls.len());
        for (i, c) in calls.iter().enumerate() {
            assert_eq!(c.0, i, "global index");
            assert_eq!(c.1, nonstream.calls[i].name);
            // Exact canonical argument string, including sorted keys.
            assert_eq!(c.2, nonstream.calls[i].arguments_string());
            let v: Value = serde_json::from_str(&c.2).expect("valid args JSON");
            assert_eq!(v, nonstream.calls[i].arguments);
        }
        assert_eq!(calls[0].2, "{\"city\":\"Paris\",\"unit\":\"celsius\"}");
        assert_eq!(calls[1].2, "{\"format\":\"24h\",\"tz\":\"UTC\"}");
    }

    #[test]
    fn tool_stream_xml_blocks_emit_when_each_block_closes() {
        // Two XML blocks, the second with two `<function=...>` entries; block 1
        // closes in piece 0, block 2 in piece 1.
        let full = "I'll check. <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\nThen.\n<tool_call>\n<function=a></function><function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\nDone.";
        let pieces = [
            "I'll check. <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_",
            "call>\nThen.\n<tool_call>\n<function=a></function><function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\nDone.",
        ];
        let (per, tail, parser) = drive_parser(&pieces);
        // Piece 0: prose streams, block 1 is still open (partial close tag
        // held) so no tool-call delta yet.
        assert_eq!(
            per[0],
            vec![ToolStreamEvent::Content("I'll check.".into())],
            "unexpected events before block close: {:?}",
            per[0]
        );
        // Piece 1: block 1 closes -> call 0; prose; block 2 closes -> calls 1,2;
        // trailing prose.
        let p1 = &per[1];
        let starts: Vec<(usize, &str)> = p1
            .iter()
            .filter_map(|e| match e {
                ToolStreamEvent::ToolStart { index, name } => Some((*index, name.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(
            starts,
            vec![(0, "get_weather"), (1, "a"), (2, "b")],
            "tool start order: {p1:?}"
        );
        assert!(p1.iter().any(|e| matches!(e, ToolStreamEvent::Content(s) if s == "\nThen.")), "{p1:?}");
        assert!(p1.iter().any(|e| matches!(e, ToolStreamEvent::Content(s) if s == "\nDone.")), "{p1:?}");
        assert!(tail.is_empty(), "{:?}", tail);

        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        let nonstream = parse_tool_response(&full).unwrap();
        assert_eq!(Some(content.clone()), nonstream.content);
        assert_eq!(content, "I'll check.\nThen.\nDone.");
        assert_eq!(calls.len(), 3);
        for (i, c) in calls.iter().enumerate() {
            assert_eq!(c.0, i, "global index");
            assert_eq!(c.1, nonstream.calls[i].name);
            assert_eq!(c.2, nonstream.calls[i].arguments_string());
        }
        assert_eq!(calls[0].2, "{\"city\":\"Paris\"}");
        assert_eq!(calls[1].2, "{}");
        assert_eq!(calls[2].2, "{\"x\":\"1\"}");
        assert_eq!(parser.call_count(), 3);
        for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
            assert!(!content.contains(needle), "markup leaked: {content}");
        }
    }

    #[test]
    fn tool_stream_json_array_and_function_wrapper_blocks() {
        // OpenAI-style `function` wrapper: the nested name is emitted early.
        let wrapper = "<tool_call>{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":{\"x\":1}}}</tool_call>";
        let pieces = ["<tool_call>{\"type\":\"function\",\"function\":", "{\"name\":\"ping\",", "\"arguments\":{\"x\":1}}}", "</tool_call>"];
        let (per, tail, _) = drive_parser(&pieces);
        assert!(per[0].is_empty(), "{:?}", per[0]);
        assert_eq!(
            per[1],
            vec![ToolStreamEvent::ToolStart {
                index: 0,
                name: "ping".into()
            }],
            "nested function name emitted early: {:?}",
            per[1]
        );
        assert!(per[2].iter().all(|e| matches!(e, ToolStreamEvent::ToolArgs { index: 0, .. })), "{:?}", per[2]);
        assert!(per[3].is_empty(), "{:?}", per[3]);
        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        assert_eq!(content, "");
        let nonstream = parse_tool_response(wrapper).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "ping");
        assert_eq!(calls[0].2, nonstream.calls[0].arguments_string());
        assert_eq!(calls[0].2, "{\"x\":1}");

        // JSON array of calls: parsed at block close, all calls emitted in order.
        let arr = "<tool_call>[{\"name\":\"a\",\"arguments\":{\"x\":1}},{\"name\":\"b\"}]</tool_call>";
        let (per, tail, _) = drive_parser(&["<tool_call>[{\"name\":\"a\",", "\"arguments\":{\"x\":1}},{\"name\":\"b\"}]", "</tool_call>"]);
        assert!(per[0].is_empty(), "{:?}", per[0]);
        assert!(per[1].is_empty(), "array block emits at close: {:?}", per[1]);
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        assert_eq!(content, "");
        let nonstream = parse_tool_response(arr).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], (0, "a".into(), nonstream.calls[0].arguments_string()));
        assert_eq!(calls[1], (1, "b".into(), nonstream.calls[1].arguments_string()));
        assert_eq!(calls[0].2, "{\"x\":1}");
        assert_eq!(calls[1].2, "{}");
    }

    #[test]
    fn tool_stream_malformed_falls_back_to_exact_raw_content() {
        // Malformed block before any name was emitted: every byte of the raw
        // generation reaches content (markup included), no tool call chunks.
        let raw = "prefix <tool_call>not a call</tool_call> suffix";
        let (per, tail, parser) = drive_parser(&["prefix ", "<tool_call>not ", "a call</tool_call> suffix"]);
        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        assert_eq!(content, raw);
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(parser.call_count(), 0);
        // Prose before the malformed block still streamed early.
        assert_eq!(per[0], vec![ToolStreamEvent::Content("prefix".into())]);
        assert!(tail.is_empty(), "{:?}", tail);

        // Missing `name`: fails before any tool delta -> raw fallback.
        let raw = "<tool_call>{\"arguments\": {}}</tool_call>";
        let (per, tail, _) = drive_parser(&[raw]);
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        assert_eq!(content, raw);
        assert!(calls.is_empty(), "{calls:?}");

        // No closing tag (literal `<tool_call>` in prose): raw fallback at end.
        let raw = "Use <tool_call> for calls.";
        let (per, tail, _) = drive_parser(&[raw]);
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        assert_eq!(content, raw);
        assert!(calls.is_empty(), "{calls:?}");

        // Plain generation with no markup: byte-exact raw content, including
        // leading/trailing whitespace and the held trailing-newline suffix.
        let raw = "plain text  \n";
        let (per, tail, parser) = drive_parser(&["plain ", "text  \n"]);
        assert_eq!(per[0], vec![ToolStreamEvent::Content("plain".into())]);
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        assert_eq!(content, raw);
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(parser.call_count(), 0);

        // Raw content never gets a duplicate/missing prefix when the block
        // failed after a dropped whitespace run before `<tool_call>`.
        let raw = "  hello <tool_call>{bad}</tool_call> tail";
        let (per, tail, _) = drive_parser(&["  hello ", "<tool_call>{bad}</tool_call>", " tail"]);
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        assert_eq!(content, raw);
        assert!(calls.is_empty(), "{calls:?}");
    }

    #[test]
    fn tool_stream_malformed_after_name_keeps_start_and_delivers_raw_span() {
        // Streaming limit: once `"name"` was valid and its start chunk went out,
        // a later malformed argument value cannot be un-emitted. The call start
        // (empty arguments) is kept and the raw malformed span is still
        // delivered as content, then the rest is raw fallback.
        let span = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": }}</tool_call>";
        let full = format!("{span} after");
        let (per, tail, parser) = drive_parser(&[
            "<tool_call>{\"name\": \"get_weather\", ",
            "\"arguments\": {\"city\": }}",
            "</tool_call> after",
        ]);
        assert_eq!(
            per[0],
            vec![ToolStreamEvent::ToolStart {
                index: 0,
                name: "get_weather".into()
            }],
            "start emitted as soon as name parsed"
        );
        // No argument fragment is emitted for the malformed value.
        assert!(
            !per[1]
                .iter()
                .chain(per[2].iter())
                .chain(tail.iter())
                .any(|e| matches!(e, ToolStreamEvent::ToolArgs { .. })),
            "malformed args must not be streamed as fragments"
        );
        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        assert_eq!(content, full, "raw span + rest delivered as content");
        assert_eq!(calls, vec![(0, "get_weather".into(), String::new())]);
        assert_eq!(parser.call_count(), 1);
    }

    #[test]
    fn tool_stream_think_prefix_is_dropped_before_calls() {
        // Leading ` thinking ... </think>` (Qwen3 with enable_thinking): the
        // reasoning prefix is held and dropped when a tool call follows, so it
        // never leaks into content.
        let pieces = [
            "<thi",
            "nk>\nLet me check the weather.\n</thi",
            "nk>\nI'll check. ",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        ];
        let full: String = pieces.concat();
        let (per, tail, _) = drive_parser(&pieces);
        for (i, p) in per.iter().take(3).enumerate() {
            assert!(
                p.is_empty(),
                "think prefix / pending call leaked at piece {i}: {p:?}"
            );
        }
        let events = flatten_events(&per, &tail);
        let (content, calls) = assemble_parser(&events);
        let nonstream = parse_tool_response(&full).unwrap();
        assert_eq!(Some(content.clone()), nonstream.content);
        assert_eq!(content, "I'll check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "get_weather");
        assert_eq!(calls[0].2, nonstream.calls[0].arguments_string());
        for needle in [" thinking", "</think>", "<tool_call>"] {
            assert!(!content.contains(needle), "leaked {needle:?}: {content}");
        }

        // Leading `</think>` (template already opened thinking) + call.
        let pieces = [
            "</thi",
            "nk>\nI'll check. <tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>",
        ];
        let full: String = pieces.concat();
        let (per, tail, _) = drive_parser(&pieces);
        assert!(per[0].is_empty(), "{:?}", per[0]);
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        let nonstream = parse_tool_response(&full).unwrap();
        assert_eq!(Some(content.clone()), nonstream.content);
        assert_eq!(content, "I'll check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].2, nonstream.calls[0].arguments_string());

        // Leading ` thinking` with NO tool call: the non-stream fallback keeps
        // the raw text (reasoning + tag included) as content; so does the
        // stream, flushed at finish.
        let pieces = ["<thi", "nk>\nreasoning here\n</thi", "nk>\nHello"];
        let raw: String = pieces.concat();
        let (per, tail, _) = drive_parser(&pieces);
        for p in &per {
            assert!(p.is_empty(), "think-without-call should hold: {p:?}");
        }
        let (content, calls) = assemble_parser(&flatten_events(&per, &tail));
        assert_eq!(content, raw);
        assert!(calls.is_empty(), "{calls:?}");
    }
    #[test]
    fn tool_stream_error_event_matches_sse_convention() {
        assert_eq!(
            sse_error_event("worker exploded"),
            json!({"error": {"message": "worker exploded", "type": "server_error"}})
        );
    }

    #[test]
    fn tool_stream_handler_emits_incremental_sse_for_json_call() {
        let full = "I'll check. <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let pieces = [
            "I'll check. ",
            "<tool_call>\n{\"name\": \"get_weather\", ",
            "\"arguments\": {\"city\": \"Paris\"}}\n",
            "</tool_call>",
        ];
        let mut events = token_events(&pieces);
        events.push(Event::Done(test_gen_result(full, "stop")));
        let (res, body) = run_tool_stream(events);
        assert!(res.is_ok(), "{res:?}");
        // No raw tool markup anywhere on the SSE wire.
        for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
            assert!(!body.contains(needle), "leaked {needle:?}: {body}");
        }
        let chunks = parse_sse(&body);
        // role + prose + tool start + args + finish
        assert_eq!(chunks.len(), 5, "{body}");
        // Role chunk is first (with explicit null content, as before).
        assert_eq!(chunks[0]["id"], "chatcmpl-test");
        assert_eq!(chunks[0]["object"], "chat.completion.chunk");
        assert_eq!(chunks[0]["created"], 123);
        assert_eq!(chunks[0]["model"], "m");
        assert_eq!(
            chunks[0]["choices"][0],
            json!({"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null})
        );
        // Prose delta comes before any tool delta and before the finish.
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "I'll check."}));
        assert_eq!(chunks[1]["choices"][0]["finish_reason"], Value::Null);
        // Start chunk: index/id/type/name, initial arguments "".
        let start = &chunks[2]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(start["index"], 0);
        assert_eq!(start["type"], "function");
        let id = start["id"].as_str().unwrap();
        assert_call_id(id);
        assert_eq!(start["function"]["name"], "get_weather");
        assert_eq!(start["function"]["arguments"], "");
        assert!(chunks[2]["choices"][0]["delta"].get("content").is_none());
        // Args continuation chunk: index + arguments fragment only.
        let cont = &chunks[3]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(cont["index"], 0);
        assert_eq!(cont["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert!(cont.get("id").is_none(), "{cont}");
        assert!(cont.get("type").is_none(), "{cont}");
        assert!(cont["function"].get("name").is_none(), "{cont}");
        // Finish chunk: tool_calls + usage, last before [DONE].
        let fin = chunks.last().unwrap();
        assert_eq!(fin["choices"][0]["delta"], json!({}));
        assert_eq!(fin["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(fin["usage"]["prompt_tokens"], 10);
        assert_eq!(fin["usage"]["completion_tokens"], 3);
        assert_eq!(fin["usage"]["total_tokens"], 13);
        assert_eq!(fin["usage"]["prompt_tokens_details"]["cached_tokens"], 4);

        // Assembled stream == non-stream parse.
        let (content, calls, finish, _usage) = assemble_sse(&chunks);
        let nonstream = parse_tool_response(full).unwrap();
        assert_eq!(Some(content), nonstream.content);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].kind, "function");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].args, nonstream.calls[0].arguments_string());
        assert_eq!(calls[0].args, "{\"city\":\"Paris\"}");
        assert_eq!(finish.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn tool_stream_handler_emits_xml_calls_as_each_block_closes() {
        let full = "Before. <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>\nAfter.";
        let pieces = [
            "Before. ",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_",
            "call>\n<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_",
            "call>\nAfter.",
        ];
        let mut events = token_events(&pieces);
        events.push(Event::Done(test_gen_result(full, "stop")));
        let (res, body) = run_tool_stream(events);
        assert!(res.is_ok(), "{res:?}");
        for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
            assert!(!body.contains(needle), "leaked {needle:?}: {body}");
        }
        let chunks = parse_sse(&body);
        // role + "Before." + call0 start + call0 args + call1 start + call1 args
        // + "\nAfter." + finish
        assert_eq!(chunks.len(), 8, "{body}");
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}));
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "Before."}));
        assert_eq!(chunks[6]["choices"][0]["delta"], json!({"content": "\nAfter."}));
        let (content, calls, finish, usage) = assemble_sse(&chunks);
        let nonstream = parse_tool_response(full).unwrap();
        assert_eq!(Some(content.clone()), nonstream.content);
        assert_eq!(content, "Before.\nAfter.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].args, "{\"city\":\"Paris\"}");
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].args, "{\"tz\":\"UTC\"}");
        assert_ne!(calls[0].id, calls[1].id);
        assert_call_id(&calls[0].id);
        assert_call_id(&calls[1].id);
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        let usage = usage.unwrap();
        assert_eq!(usage["prompt_tokens"], 10);
        // Tool chunks carry global indices 0 then 1; args only on the
        // continuation chunk for each.
        let tool_idx: Vec<u64> = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["tool_calls"][0]["index"].as_u64())
            .collect();
        assert_eq!(tool_idx, vec![0, 0, 1, 1]);
        assert_eq!(nonstream.calls.len(), 2);
        assert_eq!(calls[0].args, nonstream.calls[0].arguments_string());
        assert_eq!(calls[1].args, nonstream.calls[1].arguments_string());
    }

    #[test]
    fn tool_stream_handler_plain_prose_and_empty_generation() {
        // Plain generation with tools active: token deltas stream as content
        // (not buffered), exactly matching non-stream content, finish stop.
        let full = "Hello world.";
        let mut events = token_events(&["Hello ", "world."]);
        events.push(Event::Done(test_gen_result(full, "stop")));
        let (res, body) = run_tool_stream(events);
        assert!(res.is_ok(), "{res:?}");
        let chunks = parse_sse(&body);
        assert_eq!(chunks.len(), 4, "{body}"); // role + 2 content deltas + finish
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}));
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "Hello"}));
        assert_eq!(chunks[2]["choices"][0]["delta"], json!({"content": " world."}));
        let (content, calls, finish, usage) = assemble_sse(&chunks);
        assert_eq!(content, full);
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(finish.as_deref(), Some("stop"));
        assert_eq!(usage.unwrap()["completion_tokens"], 3);
        for c in &chunks {
            assert!(c["choices"][0]["delta"].get("tool_calls").is_none(), "{c}");
        }

        // Empty generation: role + finish (no content delta); concatenated
        // content "" equals non-stream content.
        let (res, body) = run_tool_stream(vec![Event::Done(test_gen_result("", "length"))]);
        assert!(res.is_ok(), "{res:?}");
        let chunks = parse_sse(&body);
        assert_eq!(chunks.len(), 2, "{body}");
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}));
        let (content, calls, finish, _) = assemble_sse(&chunks);
        assert_eq!(content, "");
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(finish.as_deref(), Some("length"));
    }

    #[test]
    fn tool_stream_handler_malformed_fallback_and_errors() {
        // Malformed markup: raw text (markup included) is delivered as content,
        // no tool_call chunks, finish_reason is the engine's (length here).
        let full = "prefix <tool_call>broken</tool_call> tail";
        let mut events = token_events(&["prefix ", "<tool_call>broken</tool_call> tail"]);
        events.push(Event::Done(test_gen_result(full, "length")));
        let (res, body) = run_tool_stream(events);
        assert!(res.is_ok(), "{res:?}");
        let chunks = parse_sse(&body);
        let (content, calls, finish, usage) = assemble_sse(&chunks);
        assert_eq!(content, full, "raw fallback content");
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(finish.as_deref(), Some("length"));
        assert_eq!(usage.unwrap()["prompt_tokens"], 10);
        for c in &chunks {
            assert!(c["choices"][0]["delta"].get("tool_calls").is_none(), "{c}");
        }
        assert_eq!(chunks.len(), 5, "{body}"); // role + prefix + raw span + tail + finish
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}));
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "prefix"}));
        assert_eq!(
            chunks[2]["choices"][0]["delta"],
            json!({"content": " <tool_call>broken</tool_call>"})
        );
        assert_eq!(chunks[3]["choices"][0]["delta"], json!({"content": " tail"}));
        assert_eq!(chunks[4]["choices"][0]["finish_reason"], "length");

        // Worker error before any output: SSE error event + [DONE], no role
        // chunk, no finish chunk (existing convention).
        let (res, body) = run_tool_stream(vec![Event::Error("worker exploded".into())]);
        assert!(res.is_ok(), "{res:?}");
        assert_eq!(
            body,
            "data: {\"error\":{\"message\":\"worker exploded\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n"
        );

        // Worker error after some streamed output: role + content + error +
        // [DONE], no finish chunk and no leaked pending generation text.
        let (res, body) = run_tool_stream(vec![
            Event::Token {
                text: "hel".into(),
                logprob: None,
            },
            Event::Error("worker exploded".into()),
        ]);
        assert!(res.is_ok(), "{res:?}");
        let chunks = parse_sse(&body);
        assert_eq!(chunks.len(), 3, "{body}"); // role + content + error
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}));
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "hel"}));
        assert_eq!(
            chunks[2],
            json!({"error": {"message": "worker exploded", "type": "server_error"}})
        );
        // No finish chunk was emitted (only the role/content chunks carry a
        // null finish_reason field).
        for c in &chunks[..2] {
            assert!(c["choices"][0]["finish_reason"].is_null(), "{c}");
        }
        assert!(chunks[2].get("choices").is_none(), "{body}");
    }

    #[test]
    fn parse_response_format_modes_and_errors() {
        let rf_body = |rf: &str| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"response_format":{rf}}}"#
            )
        };
        let parse = |rf: &str| -> Result<ResponseFormat, String> {
            let body = rf_body(rf);
            let v: Value = serde_json::from_str(&body).unwrap();
            parse_response_format(&v, body.as_bytes())
        };
        // Absent / null / text => unconstrained (unchanged behavior).
        let no_rf: Value = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        let text = parse_response_format(&no_rf, br#"{"messages":[]}"#).unwrap();
        assert!(matches!(text, ResponseFormat::Text));
        assert!(!text.is_constrained());
        for rf in ["null", r#"{"type":"text"}"#] {
            let r = parse(rf).unwrap_or_else(|e| panic!("{rf}: {e}"));
            assert!(matches!(r, ResponseFormat::Text), "{rf}");
            assert!(!r.is_constrained());
        }
        // json_object unchanged, including ignoring unrelated fields.
        for rf in [
            r#"{"type":"json_object"}"#,
            r#"{"type":"json_object","json_schema":{"bad":true}}"#,
        ] {
            let r = parse(rf).unwrap_or_else(|e| panic!("{rf}: {e}"));
            assert!(r.is_json_object(), "{rf}");
            assert!(r.is_constrained());
            assert_eq!(r.what(), "json_object");
            assert!(r.schema().is_none());
        }
        // json_schema wrapper compiles from the raw body.
        let rf = r#"{"type":"json_schema","json_schema":{"name":"rec","schema":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"integer"}},"required":["z","a"]},"strict":true}}"#;
        let r = parse(rf).unwrap_or_else(|e| panic!("{rf}: {e}"));
        assert!(r.is_constrained());
        assert!(!r.is_json_object());
        assert_eq!(r.what(), "json_schema");
        assert!(r.schema().is_some());
        // strict false / absent accepted with the same (enforced) behavior.
        for variant in [
            r#"{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}"#,
            r#"{"type":"json_schema","json_schema":{"schema":{"type":"string"},"strict":false}}"#,
        ] {
            assert!(parse(variant).unwrap().schema().is_some(), "{variant}");
        }
        // Errors (400 paths): type, wrapper, schema subset.
        for (rf, needle) in [
            (r#"{"json_schema":{"schema":{"type":"string"}}}"#, "type is required"),
            (r#""x""#, "type is required"),
            (r#"{"type":"yaml"}"#, "unsupported response_format.type"),
            (r#"{"type":"json_schema"}"#, "json_schema is required"),
            (r#"{"type":"json_schema","json_schema":[]}"#, "must be an object"),
            (
                r#"{"type":"json_schema","json_schema":{"name":"n"}}"#,
                "schema is required",
            ),
            (
                // `oneOf`/`anyOf`/`allOf` are supported by json_grammar since
                // round 133; `$ref` remains an unsupported schema keyword.
                r##"{"type":"json_schema","json_schema":{"schema":{"$ref":"#/x"}}}"##,
                "unsupported schema keyword '$ref'",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"schema":{"type":"object","additionalProperties":{"type":"string"}}}}"#,
                "additionalProperties must be a boolean",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"schema":{"type":"array","items":[{"type":"integer"}]}}}"#,
                "tuple/array items",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"schema":{"type":"string"},"unknown":1}}"#,
                "unsupported response_format.json_schema field",
            ),
        ] {
            let e = parse(rf).expect_err(&format!("should reject {rf}"));
            assert!(
                e.contains(needle),
                "case {rf}: expected {needle:?} in error, got {e:?}"
            );
        }
        // The unknown-type error mentions json_schema now that it is supported.
        let e = parse(r#"{"type":"yaml"}"#).unwrap_err();
        assert!(e.contains("json_schema"), "{e}");
    }

    // ----- streaming logprobs (round 132) -----

    fn lp_entry(token: u32, logprob: f32, top: &[(u32, f32)]) -> TokenLogprob {
        TokenLogprob {
            token,
            logprob,
            top: top.to_vec(),
        }
    }

    /// Cumulative visible texts for token pieces (the shape `Event::Token.text`
    /// carries: each token's text is the whole visible prefix so far).
    fn cumulative_text(pieces: &[&str]) -> Vec<String> {
        let mut out = Vec::new();
        let mut cum = String::new();
        for p in pieces {
            cum.push_str(p);
            out.push(cum.clone());
        }
        out
    }

    #[test]
    fn stream_text_buffers_one_logprob_entry_per_token() {
        // Token ids 10..=15 with synthetic logprobs. Visible text is cumulative
        // and mirrors byte-level BPE edge cases:
        //   t0: no visible text yet (e.g. held-back U+FFFD / stop trim)
        //   t1: "He"   (t0 + t1 entries merge into this chunk)
        //   t2: "llo"
        //   t3: U+FFFD-only visible text -> held back, no delta
        //   t4: completes "é" ("Helloé")
        //   t5: stop-string trim keeps visible text unchanged -> no delta
        let entries = vec![
            lp_entry(10, -0.50, &[(10, -0.50)]),
            lp_entry(11, -0.25, &[(11, -0.25), (12, -1.5)]),
            lp_entry(12, -0.125, &[]),
            lp_entry(13, -1.0, &[(13, -1.0)]),
            lp_entry(14, -0.75, &[(14, -0.75), (15, -2.0)]),
            lp_entry(15, -2.5, &[(15, -2.5)]),
        ];
        let visible = [
            "".to_string(),
            "He".to_string(),
            "Hello".to_string(),
            "Hello\u{FFFD}".to_string(),
            "Helloé".to_string(),
            "Helloé".to_string(), // stop string matched on t5: no new visible text
        ];
        let mut st = StreamText::default();
        let mut chunks: Vec<(String, Vec<TokenLogprob>)> = Vec::new();
        for (text, lp) in visible.iter().zip(entries.clone()) {
            if let Some(delta) = st.push(text, Some(lp)) {
                chunks.push((delta, st.take_entries()));
            }
        }
        assert!(st.has_pending(), "t5 has no text delta yet must stay pending");
        chunks.push((String::new(), st.take_entries()));
        assert!(!st.has_pending());

        // Visible text deltas concatenate to the held-back-trimmed text.
        let text: String = chunks.iter().map(|(d, _)| d.as_str()).collect();
        assert_eq!(text, "Helloé");
        // Every generated token appears exactly once, in generation order, even
        // though deltas merged (t0+t1, t3+t4) or were empty (t5).
        let got: Vec<u32> = chunks
            .iter()
            .flat_map(|(_, lps)| lps.iter().map(|lp| lp.token))
            .collect();
        assert_eq!(got, vec![10, 11, 12, 13, 14, 15]);
        assert_eq!(
            chunks.iter().map(|(_, lps)| lps.len()).collect::<Vec<_>>(),
            vec![2, 1, 2, 1],
            "t0+t1 merge, t2 alone, t3+t4 merge, t5 empty-delta final chunk"
        );
        // Per-entry values are passed through untouched.
        let flat: Vec<TokenLogprob> = chunks.iter().flat_map(|(_, lps)| lps.clone()).collect();
        assert_eq!(flat[1].top, vec![(11, -0.25), (12, -1.5)]);
        assert_eq!(flat[5].logprob, -2.5);
        assert!(flat[2].top.is_empty());
    }

    #[test]
    fn chat_stream_logprobs_shape_and_nonstream_parity() {
        let decode = |id: u32| format!("<{id}>");
        let entries = vec![
            lp_entry(10, -0.5, &[(10, -0.5), (11, -1.25)]),
            lp_entry(12, -0.25, &[]), // top_logprobs: 0 -> empty array
            lp_entry(13, -1.0, &[(13, -1.0), (14, -1.5), (15, -2.0)]),
            lp_entry(14, -0.125, &[(14, -0.125)]),
        ];
        // Non-stream shape comes from the same shared builder as the handler's
        // `chat_logprobs` (which just supplies the tokenizer decode closure).
        let nonstream = chat_logprobs_with(&entries, &decode);
        assert_eq!(nonstream["content"].as_array().unwrap().len(), 4);

        // Stream: "He"/"llo"/"é" deltas plus a final token whose visible text
        // is stop-trimmed (empty delta chunk carries its entry), mirroring
        // `StreamText` + `chat_stream_choice`.
        let mut st = StreamText::default();
        let visible = [
            "He".to_string(),
            "Hello".to_string(),
            "Helloé".to_string(),
            "Helloé".to_string(), // t3 adds no visible text (stop-string trim)
        ];
        let mut choices: Vec<Value> = Vec::new();
        for (text, lp) in visible.iter().zip(entries.clone()) {
            if let Some(delta) = st.push(text, Some(lp)) {
                choices.push(chat_stream_choice(&delta, &st.take_entries(), &decode, true));
            }
        }
        assert!(st.has_pending(), "t3 entry must be pending after loop");
        choices.push(chat_stream_choice("", &st.take_entries(), &decode, true));
        assert!(!st.has_pending());
        assert_eq!(choices.len(), 4);
        assert_eq!(choices[0]["delta"]["content"], "He");
        assert_eq!(choices[1]["delta"]["content"], "llo");
        assert_eq!(choices[2]["delta"]["content"], "é");
        assert_eq!(choices[3]["delta"]["content"], ""); // final entry, empty delta

        // Assemble content and `logprobs.content` exactly like a client would.
        let mut content = String::new();
        let mut assembled: Vec<Value> = Vec::new();
        for c in &choices {
            assert_eq!(c["index"], 0);
            assert_eq!(c["finish_reason"], Value::Null);
            content.push_str(c["delta"]["content"].as_str().unwrap());
            let lp = &c["logprobs"];
            assert!(lp.get("content").is_some(), "content chunk must carry logprobs: {c}");
            assembled.extend(lp["content"].as_array().unwrap().iter().cloned());
        }
        assert_eq!(content, "Helloé");
        assert_eq!(Value::Array(assembled), nonstream["content"]);
        // One entry per generated token, with the chosen token's own logprob
        // and the exact non-stream entry shape.
        let arr = nonstream["content"].as_array().unwrap();
        assert_eq!(arr.len(), 4);
        assert_eq!(
            arr[0],
            json!({
                "token": "<10>",
                "logprob": -0.5,
                "bytes": null,
                "top_logprobs": [
                    {"token": "<10>", "logprob": -0.5, "bytes": null},
                    {"token": "<11>", "logprob": -1.25, "bytes": null}
                ]
            })
        );
        assert_eq!(
            arr[1],
            json!({"token": "<12>", "logprob": -0.25, "bytes": null, "top_logprobs": []})
        );
        assert_eq!(arr[2]["token"], "<13>");
        assert_eq!(arr[2]["top_logprobs"].as_array().unwrap().len(), 3);
        assert_eq!(arr[2]["top_logprobs"][2]["token"], "<15>");
        assert_eq!(arr[2]["top_logprobs"][2]["logprob"], -2.0);
        assert_eq!(
            arr[3],
            json!({
                "token": "<14>",
                "logprob": -0.125,
                "bytes": null,
                "top_logprobs": [{"token": "<14>", "logprob": -0.125, "bytes": null}]
            })
        );
        // top_logprobs order is preserved highest-first.
        let toks: Vec<&str> = arr[2]["top_logprobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["token"].as_str().unwrap())
            .collect();
        assert_eq!(toks, vec!["<13>", "<14>", "<15>"]);

        // Non-logprobs chunks are unchanged: no `logprobs` key on chat content
        // chunks (the streaming handler emits logprobs: null only on role and
        // finish chunks when requested).
        let plain = chat_stream_choice("hi", &[], &decode, false);
        assert_eq!(plain, json!({"index": 0, "delta": {"content": "hi"}, "finish_reason": null}));
        assert!(plain.get("logprobs").is_none());
    }

    #[test]
    fn completion_stream_logprobs_shape_and_nonstream_parity() {
        let decode = |id: u32| format!("<{id}>");
        let entries = vec![
            lp_entry(10, -0.5, &[(10, -0.5), (11, -1.25)]),
            lp_entry(11, -0.75, &[(11, -0.75), (12, -1.25)]),
            lp_entry(12, -0.25, &[]),
            lp_entry(13, -1.0, &[(13, -1.0), (14, -1.5)]),
        ];
        // non-stream object: parallel tokens / token_logprobs / top_logprobs.
        let nonstream = completion_logprobs_with(&entries, &decode);
        assert_eq!(nonstream["tokens"], json!(["<10>", "<11>", "<12>", "<13>"]));
        assert_eq!(
            nonstream["token_logprobs"],
            json!([-0.5, -0.75, -0.25, -1.0])
        );
        assert_eq!(
            nonstream["top_logprobs"],
            json!([
                {"<10>": -0.5, "<11>": -1.25},
                {"<11>": -0.75, "<12>": -1.25},
                {},
                {"<13>": -1.0, "<14>": -1.5}
            ])
        );
        assert_eq!(nonstream["top_logprobs"][0].as_object().unwrap().len(), 2);
        assert!(nonstream["top_logprobs"][2].as_object().unwrap().is_empty());

        // Stream: t0 has no visible text (pending), t1 merges t0+t1 entries into
        // one "The ca" chunk, t2/t3 add "pital"/" of".
        let mut st = StreamText::default();
        let visible = ["", "The ca", "The capital", "The capital of"];
        let mut choices: Vec<Value> = Vec::new();
        for (text, lp) in visible.iter().zip(entries.clone()) {
            if let Some(delta) = st.push(text, Some(lp)) {
                choices.push(completion_stream_choice(
                    &delta,
                    &st.take_entries(),
                    &decode,
                    true,
                ));
            }
        }
        assert!(!st.has_pending());
        assert_eq!(choices.len(), 3);
        assert_eq!(choices[0]["text"], "The ca");
        assert_eq!(choices[1]["text"], "pital");
        assert_eq!(choices[2]["text"], " of");
        // Assembled client-side: concatenate each chunk's parallel arrays.
        let mut text = String::new();
        let mut tokens: Vec<Value> = Vec::new();
        let mut token_logprobs: Vec<Value> = Vec::new();
        let mut top_logprobs: Vec<Value> = Vec::new();
        for c in &choices {
            assert_eq!(c["index"], 0);
            assert_eq!(c["finish_reason"], Value::Null);
            text.push_str(c["text"].as_str().unwrap());
            let lp = &c["logprobs"];
            tokens.extend(lp["tokens"].as_array().unwrap().iter().cloned());
            token_logprobs.extend(lp["token_logprobs"].as_array().unwrap().iter().cloned());
            top_logprobs.extend(lp["top_logprobs"].as_array().unwrap().iter().cloned());
        }
        assert_eq!(text, "The capital of");
        assert_eq!(
            json!({"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top_logprobs}),
            nonstream
        );
        // Per-chunk counts: merged chunk carries two tokens, later chunks one.
        assert_eq!(choices[0]["logprobs"]["tokens"].as_array().unwrap().len(), 2);
        assert_eq!(choices[1]["logprobs"]["tokens"].as_array().unwrap().len(), 1);
        assert_eq!(choices[2]["logprobs"]["tokens"].as_array().unwrap().len(), 1);
        assert_eq!(choices[2]["logprobs"]["tokens"][0], "<13>");
        // Non-logprobs chunks keep `"logprobs": null` on completions.
        let plain = completion_stream_choice("hi", &[], &decode, false);
        assert_eq!(
            plain,
            json!({"text": "hi", "index": 0, "logprobs": null, "finish_reason": null})
        );
    }

    // ---- round 134: prompt-position logprobs (completions echo + logprobs) ----

    #[test]
    fn completion_echo_logprobs_shape_first_null_and_alignment() {
        let decode = |id: u32| format!("<{id}>");
        let prompt_ids = [101u32, 102, 103];
        let prompt_lps = vec![
            None, // prompt token 0: no preceding context
            Some(lp_entry(102, -0.5, &[(102, -0.5), (104, -1.5)])),
            Some(lp_entry(103, -0.25, &[])),
        ];
        let gen_lps = vec![
            lp_entry(201, -1.0, &[(201, -1.0), (202, -1.25)]),
            lp_entry(203, -0.125, &[]),
        ];
        let full = completion_echo_logprobs_with(&prompt_ids, &prompt_lps, &gen_lps, &decode);
        // tokens = decoded prompt tokens then generated tokens (1:1 with text).
        assert_eq!(
            full["tokens"],
            json!(["<101>", "<102>", "<103>", "<201>", "<203>"])
        );
        // token_logprobs: null for prompt token 0, numbers for the rest.
        assert_eq!(
            full["token_logprobs"],
            json!([null, -0.5, -0.25, -1.0, -0.125])
        );
        // top_logprobs: null for prompt token 0; object maps for later prompt
        // tokens and generated tokens ({} when top=0).
        assert_eq!(
            full["top_logprobs"],
            json!([
                null,
                {"<102>": -0.5, "<104>": -1.5},
                {},
                {"<201>": -1.0, "<202>": -1.25},
                {}
            ])
        );
        // All three parallel arrays have exactly prompt + generated entries.
        for k in ["tokens", "token_logprobs", "top_logprobs"] {
            assert_eq!(full[k].as_array().unwrap().len(), 5, "{k}");
        }

        // Prompt-only payload (stream echo chunk) = the prompt prefix of the
        // full non-stream object; generated payload = the generated suffix.
        let prompt_only = completion_prompt_logprobs_with(&prompt_ids, &prompt_lps, &decode);
        assert_eq!(
            prompt_only,
            json!({
                "tokens": ["<101>", "<102>", "<103>"],
                "token_logprobs": [null, -0.5, -0.25],
                "top_logprobs": [null, {"<102>": -0.5, "<104>": -1.5}, {}]
            })
        );
        let gen_only = completion_logprobs_with(&gen_lps, &decode);
        let mut tokens: Vec<Value> = prompt_only["tokens"].as_array().unwrap().clone();
        tokens.extend(gen_only["tokens"].as_array().unwrap().iter().cloned());
        let mut token_logprobs: Vec<Value> =
            prompt_only["token_logprobs"].as_array().unwrap().clone();
        token_logprobs.extend(gen_only["token_logprobs"].as_array().unwrap().iter().cloned());
        let mut top_logprobs: Vec<Value> =
            prompt_only["top_logprobs"].as_array().unwrap().clone();
        top_logprobs.extend(gen_only["top_logprobs"].as_array().unwrap().iter().cloned());
        assert_eq!(
            json!({"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top_logprobs}),
            full,
            "stream echo chunk + generated chunks must assemble to non-stream"
        );

        // top_logprobs=0 (e.g. `logprobs: true`) keeps arrays aligned: prompt
        // token 0 still null, later prompt tokens get empty `{}` maps.
        let no_top = completion_echo_logprobs_with(
            &[7u32, 8],
            &[None, Some(lp_entry(8, -0.75, &[]))],
            &[lp_entry(9, -0.5, &[])],
            &decode,
        );
        assert_eq!(no_top["tokens"], json!(["<7>", "<8>", "<9>"]));
        assert_eq!(no_top["token_logprobs"], json!([null, -0.75, -0.5]));
        assert_eq!(no_top["top_logprobs"], json!([null, {}, {}]));
    }

    #[test]
    fn prompt_logprobs_align_checks_count_first_null_and_tokens() {
        let good = [10u32, 11, 12];
        let lps = vec![
            None,
            Some(lp_entry(11, -0.5, &[])),
            Some(lp_entry(12, -0.25, &[])),
        ];
        assert!(prompt_logprobs_align(&good, &lps));
        // A single-token prompt is [None] (only the first token, no context).
        assert!(prompt_logprobs_align(&[10], &[None]));
        // Wrong count.
        assert!(!prompt_logprobs_align(&good, &lps[..2]));
        assert!(!prompt_logprobs_align(&good, &[None]));
        // First token must be null (no preceding logits).
        let first_some = vec![
            Some(lp_entry(10, -0.1, &[])),
            Some(lp_entry(11, -0.5, &[])),
            Some(lp_entry(12, -0.25, &[])),
        ];
        assert!(!prompt_logprobs_align(&good, &first_some));
        // Later tokens must carry the matching token id.
        let wrong_token = vec![
            None,
            Some(lp_entry(99, -0.5, &[])),
            Some(lp_entry(12, -0.25, &[])),
        ];
        assert!(!prompt_logprobs_align(&good, &wrong_token));
        // A later null is not allowed.
        let later_null = vec![None, Some(lp_entry(11, -0.5, &[])), None];
        assert!(!prompt_logprobs_align(&good, &later_null));
        // Empty prompt/entries are "aligned" but callers never build responses
        // for an empty prompt (400 earlier).
        assert!(prompt_logprobs_align(&[], &[]));
    }

    // ---- round 133: n>1 streaming, tool_choice enforcement, echo, tool-turn history ----

    #[test]
    fn parse_n_accepts_one_to_eight_and_rejects_others() {
        for n in 1..=8u64 {
            assert_eq!(parse_n(&json!({"n": n})).unwrap(), n as usize);
        }
        assert_eq!(parse_n(&json!({})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": null})).unwrap(), 1);
        for bad in [
            json!({"n": 0}),
            json!({"n": 9}),
            json!({"n": -1}),
            json!({"n": 1.5}),
            json!({"n": "2"}),
        ] {
            assert!(parse_n(&bad).is_err(), "expected invalid n: {bad}");
        }
    }

    #[test]
    fn multi_choice_stream_helpers_carry_choice_index() {
        let decode = |id: u32| format!("<{id}>");
        let entries = vec![lp_entry(10, -0.5, &[(10, -0.5)])];
        for i in [0usize, 1, 7] {
            let c = chat_stream_choice_at(i, "Hi", &entries, &decode, true);
            assert_eq!(c["index"], i);
            assert_eq!(c["delta"]["content"], "Hi");
            assert_eq!(c["finish_reason"], Value::Null);
            assert_eq!(c["logprobs"]["content"][0]["token"], "<10>");
            let role = chat_stream_role_choice(i, true);
            assert_eq!(role["index"], i);
            assert_eq!(role["delta"]["role"], "assistant");
            assert_eq!(role["logprobs"], Value::Null);
            assert!(chat_stream_role_choice(i, false).get("logprobs").is_none());
            let plain = chat_stream_choice_at(i, "x", &[], &decode, false);
            assert_eq!(plain["index"], i);
            assert!(plain.get("logprobs").is_none());
            let comp = completion_stream_choice_at(i, "x", &[], &decode, false);
            assert_eq!(comp["index"], i);
            assert_eq!(comp["logprobs"], Value::Null);
            let comp_lp = completion_stream_choice_at(i, "x", &entries, &decode, true);
            assert_eq!(comp_lp["index"], i);
            assert_eq!(comp_lp["logprobs"]["tokens"], json!(["<10>"]));
            assert_eq!(comp_lp["logprobs"]["token_logprobs"], json!([-0.5]));
        }
        // Single-choice wrappers stay at index 0.
        assert_eq!(chat_stream_choice("x", &[], &decode, false)["index"], 0);
        assert_eq!(completion_stream_choice("x", &[], &decode, false)["index"], 0);
    }

    #[test]
    fn usage_of_many_aggregates_n_choices_like_nonstream() {
        let mut a = test_gen_result("a", "stop");
        a.prompt_tokens = 21;
        a.cached_tokens = 0;
        a.tokens = vec![1, 2];
        let mut b = test_gen_result("b", "length");
        b.prompt_tokens = 21;
        b.cached_tokens = 20;
        b.tokens = vec![3, 4, 5];
        let usage = usage_of_many(&[a.clone(), b]);
        assert_eq!(usage["prompt_tokens"], 21, "prompt counted once");
        assert_eq!(usage["completion_tokens"], 5, "completion summed across choices");
        assert_eq!(usage["total_tokens"], 26);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0, "cached from first choice");
        // n=1 aggregate equals the single-choice usage builder.
        assert_eq!(usage_of_many(&[a.clone()]), usage_of(&a));
    }

    fn weather_and_time_tools() -> Vec<Value> {
        vec![
            weather_tool(),
            json!({
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Get the current time in a timezone",
                    "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}
                }
            }),
        ]
    }

    #[test]
    fn check_tool_choice_enforces_required_and_named() {
        let tools = weather_and_time_tools();
        let weather = parse_tool_response(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
        );
        let time = parse_tool_response(
            "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"Europe/Paris\"}}\n</tool_call>",
        );
        let bogus = parse_tool_response(
            "<tool_call>\n{\"name\": \"nope\", \"arguments\": {}}\n</tool_call>",
        );
        let mixed = parse_tool_response(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"Europe/Paris\"}}\n</tool_call>",
        );
        let xml_weather = parse_tool_response(
            "I'll check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        );
        assert!(weather.is_some() && time.is_some() && bogus.is_some() && mixed.is_some());
        assert!(xml_weather.is_some());

        // auto / none are never enforced.
        for c in [ToolChoice::Auto, ToolChoice::None] {
            assert!(check_tool_choice(&c, &tools, None).is_ok());
            assert!(check_tool_choice(&c, &tools, weather.as_ref()).is_ok());
        }
        // required: >= 1 call, every emitted call must be a supplied tool.
        let req = ToolChoice::Required;
        assert!(check_tool_choice(&req, &tools, None)
            .unwrap_err()
            .contains("no tool call"));
        assert!(check_tool_choice(&req, &tools, bogus.as_ref())
            .unwrap_err()
            .contains("unknown tool 'nope'"));
        assert!(check_tool_choice(&req, &tools, weather.as_ref()).is_ok());
        assert!(check_tool_choice(&req, &tools, xml_weather.as_ref()).is_ok());
        assert!(check_tool_choice(&req, &tools, mixed.as_ref()).is_ok());
        // named function: >= 1 call, every emitted call must be that function.
        let named = ToolChoice::Function("get_time".into());
        assert!(check_tool_choice(&named, &tools, None)
            .unwrap_err()
            .contains("expected 'get_time'"));
        assert!(check_tool_choice(&named, &tools, weather.as_ref())
            .unwrap_err()
            .contains("instead of the required function 'get_time'"));
        assert!(check_tool_choice(&named, &tools, time.as_ref()).is_ok());
        assert!(check_tool_choice(&named, &tools, mixed.as_ref())
            .unwrap_err()
            .contains("instead of the required function 'get_time'"));
        let named_w = ToolChoice::Function("get_weather".into());
        assert!(check_tool_choice(&named_w, &tools, xml_weather.as_ref()).is_ok());
    }

    #[test]
    fn enforcement_directives_are_bounded_and_name_the_required_tool() {
        assert_eq!(tool_choice_directive(&ToolChoice::Auto, 1), "");
        assert_eq!(tool_choice_directive(&ToolChoice::None, 1), "");
        let req1 = tool_choice_directive(&ToolChoice::Required, 1);
        let req2 = tool_choice_directive(&ToolChoice::Required, 2);
        assert!(req1.contains("required") && req2.contains("mandatory"));
        assert_ne!(req1, req2);
        let named1 = tool_choice_directive(&ToolChoice::Function("get_time".into()), 1);
        let named2 = tool_choice_directive(&ToolChoice::Function("get_time".into()), 2);
        assert!(named1.contains("`get_time`") && named2.contains("`get_time`"));
        assert_ne!(named1, named2);
        assert!(TOOL_ENFORCE_ATTEMPTS >= 2 && TOOL_ENFORCE_ATTEMPTS <= 5);
        let err = tool_enforce_error(
            &ToolChoice::Function("get_time".into()),
            TOOL_ENFORCE_ATTEMPTS,
            "no tool call was emitted (expected 'get_time')",
        );
        assert!(err.contains("get_time"));
        assert!(err.contains("after 3 attempts"));
        assert!(err.contains("last failure"));
        let err = tool_enforce_error(&ToolChoice::Required, TOOL_ENFORCE_ATTEMPTS, "no tool call was emitted");
        assert!(err.contains("required") && err.contains("after 3 attempts"));
    }

    #[test]
    fn enforcement_directive_is_appended_to_last_user_message_only() {
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "sys".into(), ..Default::default() },
            ChatMessage { role: "user".into(), content: "first".into(), ..Default::default() },
            ChatMessage { role: "assistant".into(), content: "ok".into(), ..Default::default() },
            ChatMessage { role: "user".into(), content: "last".into(), ..Default::default() },
            ChatMessage { role: "assistant".into(), content: "tail".into(), ..Default::default() },
        ];
        let out = messages_with_directive(&msgs, "[directive]");
        assert_eq!(out.len(), msgs.len());
        assert_eq!(out[0].content, "sys");
        assert_eq!(out[1].content, "first");
        assert_eq!(out[2].content, "ok");
        assert_eq!(out[3].content, "last\n\n[directive]");
        assert_eq!(out[4].content, "tail");
        // No user message: append a user directive message.
        let only_sys = vec![ChatMessage {
            role: "system".into(),
            content: "sys".into(),
            ..Default::default()
        }];
        let out = messages_with_directive(&only_sys, "[directive]");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].content, "sys");
        assert_eq!(out[1].role, "user");
        assert_eq!(out[1].content, "[directive]");
    }

    #[test]
    fn buffered_tool_events_replay_matches_incremental_parser() {
        let cases: Vec<Vec<&str>> = vec![
            vec![
                "  <tool_",
                "call>\n{\"na",
                "me\": \"get_weather\", \"arguments\": {\"city\": \"Par",
                "is\"}}",
                "</tool_call>\n",
            ],
            vec![
                "I'll check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
                "is\n</parameter>\n</function>\n</tool_call>\n",
            ],
            vec!["plain ", "prose ", "only"],
            vec![
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
                "\n</tool_call>",
            ],
        ];
        for pieces in cases {
            let (per, tail, _) = drive_parser(&pieces);
            let expected = flatten_events(&per, &tail);
            let vis: Vec<String> = token_events(&pieces)
                .into_iter()
                .map(|e| match e {
                    Event::Token { text, .. } => text,
                    _ => unreachable!(),
                })
                .collect();
            let final_text = vis.last().cloned().unwrap_or_default();
            let got = tool_stream_events_for_generation(&vis, &final_text);
            assert_eq!(got, expected, "buffered replay must match incremental parse: {pieces:?}");
            let names: Vec<String> = event_call_names(&got).iter().map(|s| s.to_string()).collect();
            if let Some(p) = parse_tool_response(&final_text) {
                let parsed: Vec<String> = p.calls.iter().map(|c| c.name.clone()).collect();
                assert_eq!(names, parsed, "streamed call names must match non-stream parse: {pieces:?}");
            } else {
                assert!(names.is_empty(), "no streamed calls without a non-stream parse: {pieces:?}");
            }
        }
    }

    #[test]
    fn tool_history_keys_match_response_and_echoed_request() {
        // Qwen3 JSON single call.
        let parsed = parse_tool_response(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
        )
        .unwrap();
        let key = parsed_tool_history_key(&parsed);
        let req = json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]
        });
        let calls = parse_message_tool_calls(&req, 0).unwrap();
        let m = ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: calls,
            ..Default::default()
        };
        assert_eq!(message_tool_history_key(&m), key);
        // Call ids are not part of the key; arguments and order are.
        let req_other_id = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_zzz", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]
        });
        let m2 = ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: parse_message_tool_calls(&req_other_id, 0).unwrap(),
            ..Default::default()
        };
        assert_eq!(message_tool_history_key(&m2), key);
        let edited = json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}}]
        });
        let m3 = ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: parse_message_tool_calls(&edited, 0).unwrap(),
            ..Default::default()
        };
        assert_ne!(message_tool_history_key(&m3), key);
        // Qwen4 XML response with prose + two calls, echoed as tool_calls.
        let xml = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=tz>\nEurope/Paris\n</parameter>\n</function>\n</tool_call>";
        let p = parse_tool_response(xml).unwrap();
        assert_eq!(p.calls.len(), 2);
        assert_eq!(p.content.as_deref(), Some("Let me check."));
        let key2 = parsed_tool_history_key(&p);
        let req2 = json!({
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\":\"Europe/Paris\"}"}}
            ]
        });
        let m4 = ChatMessage {
            role: "assistant".into(),
            content: "Let me check.".into(),
            tool_calls: parse_message_tool_calls(&req2, 0).unwrap(),
            ..Default::default()
        };
        assert_eq!(message_tool_history_key(&m4), key2);
        // Reordered calls never match.
        let req2_swapped = json!({
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [
                {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\":\"Europe/Paris\"}"}},
                {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
            ]
        });
        let m5 = ChatMessage {
            role: "assistant".into(),
            content: "Let me check.".into(),
            tool_calls: parse_message_tool_calls(&req2_swapped, 0).unwrap(),
            ..Default::default()
        };
        assert_ne!(message_tool_history_key(&m5), key2);
    }

    #[test]
    fn tool_history_sanitize_rewrites_matching_tool_turns_with_sentinels() {
        let response = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_tool_response(response).unwrap();
        let key = parsed_tool_history_key(&parsed);
        let raw_ids = vec![700u32, 701, 702, 703, 704];
        let history = TokenHistory::new(8);
        history.record(&key, &raw_ids);
        let assistant_req = json!({
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [{"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]
        });
        let make_msgs = |content: &str, args: &str| {
            let mut m = assistant_req.clone();
            m["content"] = json!(content);
            m["tool_calls"][0]["function"]["arguments"] = json!(args);
            vec![
                ChatMessage { role: "user".into(), content: "What's the weather in Paris?".into(), ..Default::default() },
                ChatMessage {
                    role: "assistant".into(),
                    content: content.into(),
                    tool_calls: parse_message_tool_calls(&m, 0).unwrap(),
                    ..Default::default()
                },
                ChatMessage {
                    role: "tool".into(),
                    content: "{\"temperature\": 15}".into(),
                    tool_call_id: Some("call_abc".into()),
                    name: Some("get_weather".into()),
                    ..Default::default()
                },
                ChatMessage { role: "user".into(), content: "And in Rome?".into(), ..Default::default() },
            ]
        };

        // Matching history turn (before the last user message): rewritten.
        let mut msgs = make_msgs("Let me check.", "{\"city\":\"Paris\"}");
        let mut overrides: Vec<(String, Vec<u32>)> = Vec::new();
        sanitize_tool_history(&history, &mut msgs, &mut overrides);
        assert_eq!(overrides.len(), 1);
        assert_eq!(overrides[0].1, raw_ids);
        assert_eq!(msgs[1].content, overrides[0].0);
        assert!(msgs[1].content.starts_with('\u{E000}'));
        assert!(msgs[1].tool_calls.is_empty(), "cleared so the template renders only the sentinel");
        assert_eq!(msgs[0].content, "What's the weather in Paris?");
        assert_eq!(msgs[2].content, "{\"temperature\": 15}");
        assert_eq!(msgs[3].content, "And in Rome?");

        // Caller-edited arguments or prose never match: untouched.
        let mut edited_args = make_msgs("Let me check.", "{\"city\":\"Rome\"}");
        let mut ov = Vec::new();
        sanitize_tool_history(&history, &mut edited_args, &mut ov);
        assert!(ov.is_empty());
        assert!(!edited_args[1].tool_calls.is_empty());
        assert_eq!(edited_args[1].content, "Let me check.");
        let mut edited_prose = make_msgs("Let me check again.", "{\"city\":\"Paris\"}");
        let mut ov = Vec::new();
        sanitize_tool_history(&history, &mut edited_prose, &mut ov);
        assert!(ov.is_empty());
        assert!(!edited_prose[1].tool_calls.is_empty());

        // Tool-result follow-up: `[user, assistant(tool_calls), tool]` — the
        // assistant call is after the last user but not the final message, so
        // it IS rewritten (the common tool round-trip prefix-reuse case).
        let mut follow_up = vec![
            ChatMessage { role: "user".into(), content: "What's the weather in Paris?".into(), ..Default::default() },
            ChatMessage {
                role: "assistant".into(),
                content: "Let me check.".into(),
                tool_calls: parse_message_tool_calls(&assistant_req, 0).unwrap(),
                ..Default::default()
            },
            ChatMessage {
                role: "tool".into(),
                content: "{\"temperature\": 15}".into(),
                tool_call_id: Some("call_abc".into()),
                name: Some("get_weather".into()),
                ..Default::default()
            },
        ];
        let mut ov = Vec::new();
        sanitize_tool_history(&history, &mut follow_up, &mut ov);
        assert_eq!(ov.len(), 1);
        assert_eq!(ov[0].1, raw_ids);
        assert_eq!(follow_up[1].content, ov[0].0);
        assert!(follow_up[1].tool_calls.is_empty());
        assert_eq!(follow_up[2].content, "{\"temperature\": 15}");

        // The same assistant turn as the final message (continuation) is never rewritten.
        let mut tail_turn = vec![
            ChatMessage { role: "user".into(), content: "u".into(), ..Default::default() },
            ChatMessage {
                role: "assistant".into(),
                content: "Let me check.".into(),
                tool_calls: parse_message_tool_calls(&assistant_req, 0).unwrap(),
                ..Default::default()
            },
        ];
        let mut ov = Vec::new();
        sanitize_tool_history(&history, &mut tail_turn, &mut ov);
        assert!(ov.is_empty());
        assert_eq!(tail_turn[1].content, "Let me check.");

        // Sentinel collision with a user field increments the nonce (still safe).
        let mut colliding = make_msgs("Let me check.", "{\"city\":\"Paris\"}");
        colliding[0].content = format!("please echo {} now", tool_history_sentinel(0, 0));
        let mut ov = Vec::new();
        sanitize_tool_history(&history, &mut colliding, &mut ov);
        assert_eq!(ov.len(), 1);
        assert_ne!(ov[0].0, tool_history_sentinel(0, 0));
        assert_eq!(ov[0].0, tool_history_sentinel(1, 0));
        assert_eq!(ov[0].1, raw_ids);
        assert!(colliding[0].content.contains(&tool_history_sentinel(0, 0)));

        // Disabled history is a no-op.
        let off = TokenHistory::new(0);
        let mut msgs = make_msgs("Let me check.", "{\"city\":\"Paris\"}");
        let mut ov = Vec::new();
        sanitize_tool_history(&off, &mut msgs, &mut ov);
        assert!(ov.is_empty());
        assert!(!msgs[1].tool_calls.is_empty());
    }

    #[test]
    fn tool_history_order_safe_matches_qwen4_tool_result_reordering() {
        let assistant = |calls: &[(&str, &str)]| ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: calls
                .iter()
                .map(|(id, name)| ToolCall {
                    id: (*id).into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: (*name).into(),
                        arguments: json!({}),
                    },
                })
                .collect(),
            ..Default::default()
        };
        let tool_msg = |id: Option<&str>| ChatMessage {
            role: "tool".into(),
            content: "ok".into(),
            tool_call_id: id.map(|s| s.to_string()),
            ..Default::default()
        };
        // One call: any single result keeps its position.
        let msgs = vec![
            assistant(&[("call_a", "get_weather")]),
            tool_msg(Some("call_a")),
        ];
        assert!(tool_history_order_safe(&msgs, 0));
        // Two calls with results already in call order: template sort is a no-op.
        let msgs = vec![
            assistant(&[("call_a", "get_weather"), ("call_b", "get_time")]),
            tool_msg(Some("call_a")),
            tool_msg(Some("call_b")),
        ];
        assert!(tool_history_order_safe(&msgs, 0));
        // Out-of-order results: template would reorder when call ids resolve, so
        // clearing tool_calls is unsafe -> skip.
        let msgs = vec![
            assistant(&[("call_a", "get_weather"), ("call_b", "get_time")]),
            tool_msg(Some("call_b")),
            tool_msg(Some("call_a")),
        ];
        assert!(!tool_history_order_safe(&msgs, 0));
        // Unresolvable / missing ids make the template fall back to input order
        // in both cases (with and without tool_calls) -> safe.
        let msgs = vec![
            assistant(&[("call_a", "get_weather"), ("call_b", "get_time")]),
            tool_msg(Some("call_b")),
            tool_msg(Some("call_zzz")),
            tool_msg(Some("call_a")),
        ];
        assert!(tool_history_order_safe(&msgs, 0));
        let msgs = vec![
            assistant(&[("call_a", "get_weather"), ("call_b", "get_time")]),
            tool_msg(Some("call_b")),
            tool_msg(None),
            tool_msg(Some("call_a")),
        ];
        assert!(tool_history_order_safe(&msgs, 0));
        // No following tool messages at all: nothing to reorder.
        let msgs = vec![
            assistant(&[("call_a", "get_weather")]),
            ChatMessage { role: "user".into(), content: "next".into(), ..Default::default() },
        ];
        assert!(tool_history_order_safe(&msgs, 0));
    }
}

fn unix_us() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros())
        .unwrap_or(0)
}

// ------------------------------------------------------------------ completions

fn handle_completions(stream: &mut TcpStream, sh: &Shared, body: &[u8]) -> Result<(), String> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &format!("invalid JSON body: {e}")),
    };
    let rf = match parse_response_format(&v, body) {
        Ok(rf) => rf,
        Err(e) => return send_error(stream, 400, &e),
    };
    let json_object = rf.is_json_object();
    let json_schema = rf.schema().cloned();
    let constrained = rf.is_constrained();
    let rf_what = rf.what();
    let logit_bias = match parse_logit_bias(&v) {
        Ok(b) => b,
        Err(e) => return send_error(stream, 400, &e),
    };
    // Prompt: string | token-id array | string array (first string).
    // `prompt_echo` is the text `echo:true` prepends to every choice: the
    // prompt string as supplied, or the decoded text for a token-id array.
    let mut prompt_echo = String::new();
    let prompt_ids: Vec<u32> = match v.get("prompt") {
        Some(Value::String(s)) => {
            prompt_echo = s.clone();
            sh.tok.encode(s)
        }
        Some(Value::Array(a)) => match a.first() {
            Some(Value::String(s)) => {
                prompt_echo = s.clone();
                sh.tok.encode(s)
            }
            Some(Value::Number(_)) => {
                let mut ids = Vec::with_capacity(a.len());
                for x in a {
                    match x.as_u64() {
                        Some(n) => ids.push(n as u32),
                        None => return send_error(stream, 400, "'prompt' token ids must be integers"),
                    }
                }
                prompt_echo = sh.tok.decode(&ids);
                ids
            }
            _ => return send_error(stream, 400, "'prompt' array must contain strings or token ids"),
        },
        _ => return send_error(stream, 400, "'prompt' is required"),
    };
    if prompt_ids.is_empty() {
        return send_error(stream, 400, "prompt produced zero tokens");
    }
    let mut params = build_params(&v, sh, json_object, json_schema, logit_bias);
    if constrained && params.logprobs {
        return send_error(
            stream,
            400,
            &format!("logprobs is not supported with response_format {rf_what}"),
        );
    }
    if constrained && (!params.stop_strings.is_empty() || !params.stop_token_ids.is_empty()) {
        return send_error(
            stream,
            400,
            &format!(
                "stop strings/token ids are not supported with response_format {rf_what}"
            ),
        );
    }
    // `echo:true` prepends the prompt text to each choice's `text`, and with
    // `logprobs` it also scores the prompt positions (round 134): the session
    // replays the prompt token-by-token (see `GenParams::prompt_logprobs`) and
    // `logprobs` covers prompt tokens then generated tokens. `echo:true` without
    // logprobs is unchanged (text prefix, `logprobs: null`); `echo:true` +
    // `logprobs:0`/false keeps logprobs off; `echo:false` keeps generated-only
    // logprobs. `top_logprobs` implies logprobs via `build_params` for both.
    let echo = get_bool(&v, "echo").unwrap_or(false);
    let want_prompt_logprobs = echo && params.logprobs;
    params.prompt_logprobs = want_prompt_logprobs;
    let stream_mode = get_bool(&v, "stream").unwrap_or(false);
    // Streaming `logprobs` is supported on completions: each chunk carries the
    // per-token entries for the tokens first visible in that chunk, in the same
    // `{tokens, token_logprobs, top_logprobs}` shape as non-stream
    // `completion_logprobs`. `logprobs: N` selects N top alternatives.
    let want_logprobs = params.logprobs;
    let n = match parse_n(&v) {
        Ok(n) => n,
        Err(e) => return send_error(stream, 400, &e),
    };
    let mut nonstream_results: Vec<GenResult> = Vec::new();
    if !stream_mode {
        for i in 0..n {
            let mut pi = params.clone();
            if i > 0 && pi.sampling.temperature > 0.0 {
                pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
            }
            let rx = match submit(sh, prompt_ids.clone(), pi, Vec::new()) {
                Ok(rx) => rx,
                Err(e) => return send_error(stream, 500, &e),
            };
            let r = match collect_generation(rx) {
                Ok(r) => r,
                Err(e) => return send_error(stream, 500, &e),
            };
            nonstream_results.push(r);
        }
    }
    let id = format!("cmpl-{}", unix_us());
    let created = unix_now();
    let model = get_str(&v, "model").unwrap_or_else(|| sh.model_id.clone());
    if !stream_mode {
        let usage = usage_of_many(&nonstream_results);
        let n_note = if n > 1 {
            format!(" [n={n}]")
        } else {
            String::new()
        };
        let mut choices = Vec::with_capacity(nonstream_results.len());
        for (i, r) in nonstream_results.into_iter().enumerate() {
            if !sh.quiet {
                srv_log!(
                    "[serve] completion {}: {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}",
                    id,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.prefill_tokens,
                    r.tokens.len(),
                    r.prefill_ms,
                    r.decode_ms,
                    r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
                    n_note
                );
            }
            let logprobs = if want_logprobs {
                if want_prompt_logprobs {
                    if !prompt_logprobs_align(&prompt_ids, &r.prompt_logprobs) {
                        return send_error(
                            stream,
                            500,
                            "internal error: prompt logprobs missing or misaligned",
                        );
                    }
                    completion_echo_logprobs_with(
                        &prompt_ids,
                        &r.prompt_logprobs,
                        &r.logprobs,
                        &|id| sh.tok.decode(&[id]),
                    )
                } else {
                    completion_logprobs(&r, &sh.tok)
                }
            } else {
                Value::Null
            };
            let text = if echo {
                format!("{prompt_echo}{}", r.text)
            } else {
                r.text
            };
            choices.push(json!({
                "text": text,
                "index": i,
                "logprobs": logprobs,
                "finish_reason": r.finish_reason
            }));
        }
        return send_json(
            stream,
            200,
            &json!({
                "id": id, "object": "text_completion", "created": created, "model": model,
                "choices": choices,
                "usage": usage
            }),
        );
    }
    // Streaming choices (`n` in 1..=8), generated sequentially from the same
    // prompt: each choice's content chunks carry `index: i` (and the prompt
    // echo chunk first when `echo:true`), each choice gets its own finish
    // chunk, then a final `choices: []` usage chunk (aggregate accounting like
    // non-streaming `n>1`) and `[DONE]`. `n == 1` submits before the SSE head
    // (worker errors are 500 JSON) and keeps `usage` on its finish chunk.
    let mut results: Vec<GenResult> = Vec::new();
    let mut failed: Option<String> = None;
    let mut first_rx: Option<Receiver<Event>> = None;
    if n == 1 {
        match submit(sh, prompt_ids.clone(), params.clone(), Vec::new()) {
            Ok(rx) => first_rx = Some(rx),
            Err(e) => return send_error(stream, 500, &e),
        }
    }
    write_sse_head(stream)?;
    let base = json!({"id": id, "object": "text_completion", "created": created, "model": model});
    for i in 0..n {
        let mut pi = params.clone();
        if i > 0 && pi.sampling.temperature > 0.0 {
            pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
        }
        let rx = if i == 0 && first_rx.is_some() {
            first_rx.take().expect("first receiver")
        } else {
            match submit(sh, prompt_ids.clone(), pi, Vec::new()) {
                Ok(rx) => rx,
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        };
        // Without prompt logprobs the echo chunk (when requested and non-empty)
        // is emitted before reading events, exactly as before. With prompt
        // logprobs (`echo:true` + `logprobs`), the echo chunk carries the prompt
        // token entries and is emitted when `Event::PromptLogprobs` arrives
        // (before any generated-token chunk), even if the echoed prompt text is
        // empty, so the prompt entries are never dropped.
        if echo && !want_prompt_logprobs && !prompt_echo.is_empty() {
            let mut chunk = base.clone();
            chunk["choices"] = json!([{
                "text": prompt_echo,
                "index": i,
                "logprobs": null,
                "finish_reason": null
            }]);
            write_sse(stream, &chunk)?;
        }
        let mut st = StreamText::default();
        let mut gen_err: Option<String> = None;
        let mut done: Option<GenResult> = None;
        let mut echo_sent = !(echo && want_prompt_logprobs);
        for ev in rx {
            match ev {
                Event::PromptLogprobs(plps) => {
                    if !want_prompt_logprobs || echo_sent {
                        continue;
                    }
                    if !prompt_logprobs_align(&prompt_ids, &plps) {
                        gen_err = Some(
                            "internal error: prompt logprobs missing or misaligned".into(),
                        );
                        break;
                    }
                    let mut chunk = base.clone();
                    chunk["choices"] = json!([{
                        "text": prompt_echo,
                        "index": i,
                        "logprobs": completion_prompt_logprobs_with(
                            &prompt_ids,
                            &plps,
                            &|id: u32| sh.tok.decode(&[id]),
                        ),
                        "finish_reason": null
                    }]);
                    write_sse(stream, &chunk)?;
                    echo_sent = true;
                }
                Event::Token { text, logprob } => {
                    if !echo_sent {
                        gen_err = Some(
                            "internal error: prompt logprobs missing before generated tokens"
                                .into(),
                        );
                        break;
                    }
                    // Empty deltas (held-back U+FFFD, stop-string trim) keep their
                    // logprob entry buffered for the next emitted content chunk.
                    let Some(delta) = st.push(&text, logprob) else {
                        continue;
                    };
                    let entries = st.take_entries();
                    let choice = completion_stream_choice_at(
                        i,
                        &delta,
                        &entries,
                        &|id: u32| sh.tok.decode(&[id]),
                        want_logprobs,
                    );
                    let mut chunk = base.clone();
                    chunk["choices"] = json!([choice]);
                    write_sse(stream, &chunk)?;
                }
                Event::Done(r) => {
                    if !echo_sent {
                        gen_err = Some(
                            "internal error: prompt logprobs missing before completion".into(),
                        );
                        break;
                    }
                    done = Some(r);
                    break;
                }
                Event::Error(e) => {
                    gen_err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = gen_err {
            failed = Some(e);
            break;
        }
        let Some(r) = done else {
            failed = Some("generation ended without a result".into());
            break;
        };
        if !sh.quiet && n > 1 {
            srv_log!(
                "[serve] completion {} (stream): {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s) [n={n}]",
                id,
                r.prompt_tokens,
                r.cached_tokens,
                r.prefill_tokens,
                r.tokens.len(),
                r.prefill_ms,
                r.decode_ms,
                r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9)
            );
        }
        // Final tokens whose visible text was trimmed (stop string) or held
        // back (trailing U+FFFD) still generated a logprob entry; emit them in
        // an empty-text chunk so streamed logprobs cover every generated token,
        // matching non-stream `completion_logprobs`.
        if want_logprobs && st.has_pending() {
            let entries = st.take_entries();
            let choice = completion_stream_choice_at(
                i,
                "",
                &entries,
                &|id: u32| sh.tok.decode(&[id]),
                true,
            );
            let mut chunk = base.clone();
            chunk["choices"] = json!([choice]);
            write_sse(stream, &chunk)?;
        }
        let mut fin = base.clone();
        fin["choices"] = json!([{"text": "", "index": i, "logprobs": null, "finish_reason": r.finish_reason}]);
        if n == 1 {
            fin["usage"] = usage_of(&r);
        }
        write_sse(stream, &fin)?;
        results.push(r);
    }
    if let Some(e) = failed {
        let _ = write_sse(stream, &sse_error_event(&e));
    } else if n > 1 {
        let mut usage_chunk = base.clone();
        usage_chunk["choices"] = json!([]);
        usage_chunk["usage"] = usage_of_many(&results);
        write_sse(stream, &usage_chunk)?;
    }
    stream
        .write_all(b"data: [DONE]\n\n")
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
}
