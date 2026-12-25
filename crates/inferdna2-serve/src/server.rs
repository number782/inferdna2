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
    decode_image_bytes, expand_image_placeholders, MuseVision, SamplingParams, VisionEmbeddings,
};
use inferdna2_tokenizer::{ChatMessage, FunctionCall, Tokenizer, ToolCall};
use serde_json::{Value, json};

use crate::session::{GenParams, GenResult, ModelConfigOpts, SendSession, Session, SnapshotSlot};
use crate::json_grammar::{JsonSchema, ResponseFormat};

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
    Token { text: String },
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

#[derive(Clone)]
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
    vision: Option<Arc<MuseVision>>,
    image_max_tokens: usize,
    image_cache: Arc<Mutex<HashMap<(usize, u64), Arc<VisionEmbeddings>>>>,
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
        let mut cb = |_tok: u32, visible: &str| {
            let _ = tx.send(Event::Token {
                text: visible.to_string(),
            });
        };
        let res = sess.generate(&prompt, &params, &mut cb);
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
            if cfg.arch != "muse-glimmer" && cfg.arch != "muse_glimmer" {
                return Err("serve --mmproj is supported only for the muse-glimmer architecture".into());
            }
            let v = MuseVision::open(p)?;
            eprintln!("[serve] vision mmproj {} ({})", p, v.config_summary());
            Some(Arc::new(v))
        }
        None => None,
    };
    eprintln!(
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
    eprintln!(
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
        state,
    });
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!("[serve] listening on http://{addr}  (OpenAI-compatible)");
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let sh = Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name("inferdna2-http".into())
                    .spawn(move || {
                        if let Err(e) = handle_conn(stream, &sh) {
                            eprintln!("[serve] connection error: {e}");
                        }
                    });
            }
            Err(e) => eprintln!("[serve] accept error: {e}"),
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
        json_object,
        json_schema,
        logit_bias,
    }
}

/// Chat-completions `logprobs` object: `{content:[{token,logprob,bytes,top_logprobs}]}`.
fn chat_logprobs(r: &GenResult, tok: &Tokenizer) -> Value {
    let content: Vec<Value> = r
        .logprobs
        .iter()
        .map(|lp| {
            let top: Vec<Value> = lp
                .top
                .iter()
                .map(|(id, p)| {
                    json!({
                        "token": tok.decode(&[*id]),
                        "logprob": p,
                        "bytes": null
                    })
                })
                .collect();
            json!({
                "token": tok.decode(&[lp.token]),
                "logprob": lp.logprob,
                "bytes": null,
                "top_logprobs": top
            })
        })
        .collect();
    json!({"content": content})
}

/// Legacy completions `logprobs` object: parallel `tokens` / `token_logprobs`
/// / `top_logprobs` arrays.
fn completion_logprobs(r: &GenResult, tok: &Tokenizer) -> Value {
    let tokens: Vec<String> = r.logprobs.iter().map(|lp| tok.decode(&[lp.token])).collect();
    let token_logprobs: Vec<f32> = r.logprobs.iter().map(|lp| lp.logprob).collect();
    let top: Vec<Value> = r
        .logprobs
        .iter()
        .map(|lp| {
            let mut m = serde_json::Map::new();
            for (id, p) in &lp.top {
                m.insert(tok.decode(&[*id]), json!(p));
            }
            Value::Object(m)
        })
        .collect();
    json!({"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": top})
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
        eprintln!("[serve] image cache hit ({} chars)", url.len());
        return Ok(hit.clone());
    }
    let bytes = image_url_bytes(url)?;
    let (rgb, w, h) = decode_image_bytes(&bytes)?;
    let t0 = Instant::now();
    let emb = Arc::new(vision.encode_rgb(&rgb, w, h, sh.image_max_tokens)?);
    eprintln!(
        "[serve] image {}x{} -> {} emb (6656 dims) in {:.1} s",
        w,
        h,
        emb.n_out,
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

/// OpenAI wire encoding of parsed tool calls. `stamp_us` distinguishes calls
/// across responses; the index distinguishes multiple calls in one response.
fn tool_calls_json(calls: &[ParsedToolCall], stamp_us: u128) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            json!({
                "id": format!("call_{:016x}{:04x}", stamp_us, i),
                "type": "function",
                "function": {
                    "name": &c.name,
                    "arguments": c.arguments_string(),
                }
            })
        })
        .collect()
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

/// Build the `chat.completion.chunk` sequence for a buffered `stream:true`
/// request with active tools. Tool-call markup is only parseable once
/// generation ends, so the caller buffers the response and then writes these
/// chunks in order followed by the `data: [DONE]` sentinel.
///
/// * `parsed = Some(p)`: role chunk with `content: null`, then (only when
///   `p.content` is non-empty prose) one `delta.content` chunk with that
///   prose, then one `delta.tool_calls` chunk per call, then a finish chunk
///   with `finish_reason: "tool_calls"` and `usage`. The raw `<tool_call>`
///   markup is never emitted as content.
/// * `parsed = None`: role chunk, one content chunk carrying the whole
///   `r.text` (identical to the non-stream `message.content`), then a finish
///   chunk with `r.finish_reason` and `usage`.
fn chat_buffered_stream_chunks(
    id: &str,
    created: u64,
    model: &str,
    r: &GenResult,
    parsed: Option<&ParsedToolCalls>,
    stamp_us: u128,
) -> Vec<Value> {
    let base = chat_chunk_base(id, created, model);
    let mut chunks = Vec::new();
    match parsed {
        Some(p) => {
            let mut first = base.clone();
            first["choices"] = json!([{
                "index": 0,
                "delta": {"role": "assistant", "content": Value::Null},
                "finish_reason": null
            }]);
            chunks.push(first);
            // Prose outside the tool-call blocks goes out as a content delta
            // before the tool-call deltas (never the raw markup).
            if let Some(prose) = &p.content {
                let mut c = base.clone();
                c["choices"] = json!([{
                    "index": 0,
                    "delta": {"content": prose},
                    "finish_reason": null
                }]);
                chunks.push(c);
            }
            for (i, tc) in tool_calls_json(&p.calls, stamp_us).iter().enumerate() {
                let mut chunk = base.clone();
                chunk["choices"] = json!([{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": i,
                        "id": tc["id"].clone(),
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"].clone(),
                            "arguments": tc["function"]["arguments"].clone()
                        }
                    }]},
                    "finish_reason": null
                }]);
                chunks.push(chunk);
            }
            let mut fin = base.clone();
            fin["choices"] = json!([{
                "index": 0,
                "delta": {},
                "finish_reason": "tool_calls"
            }]);
            fin["usage"] = usage_of(r);
            chunks.push(fin);
        }
        None => {
            let mut first = base.clone();
            first["choices"] = json!([{
                "index": 0,
                "delta": {"role": "assistant"},
                "finish_reason": null
            }]);
            chunks.push(first);
            let mut content = base.clone();
            content["choices"] = json!([{
                "index": 0,
                "delta": {"content": r.text.clone()},
                "finish_reason": null
            }]);
            chunks.push(content);
            let mut fin = base.clone();
            fin["choices"] = json!([{
                "index": 0,
                "delta": {},
                "finish_reason": r.finish_reason
            }]);
            fin["usage"] = usage_of(r);
            chunks.push(fin);
        }
    }
    chunks
}

/// Buffer a `stream:true` chat completion with active tools and emit the
/// buffered SSE response: token deltas are discarded until `Done(r)`, then
/// [`parse_tool_calls`] decides between tool-call chunks and a single content
/// delta. Errors use the existing SSE error event followed by `[DONE]`.
fn handle_chat_tool_stream(
    stream: &mut TcpStream,
    rx: Receiver<Event>,
    id: &str,
    created: u64,
    model: &str,
    quiet: bool,
) -> Result<(), String> {
    let mut err: Option<String> = None;
    let mut done: Option<GenResult> = None;
    for ev in rx {
        match ev {
            Event::Token { .. } => {}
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
    } else if let Some(r) = done {
        let parsed = parse_tool_response(&r.text);
        if !quiet {
            let tool_note = match &parsed {
                Some(p) => format!(" [tool_calls={}]", p.calls.len()),
                None => String::new(),
            };
            eprintln!(
                "[serve] chat {} (stream, buffered): {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}{}",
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
        let chunks = chat_buffered_stream_chunks(
            id,
            created,
            model,
            &r,
            parsed.as_ref(),
            unix_us(),
        );
        for chunk in &chunks {
            write_sse(stream, chunk)?;
        }
    }
    stream
        .write_all(b"data: [DONE]\n\n")
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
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
    // supported by buffering the generation (see `handle_chat_tool_stream`).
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
    // validated tools go into the GGUF template context.
    let effective_tools: &[Value] = if tools_on { &tools } else { &[] };
    let prompt = match sh.tok.render_chat_with_tools(&msgs, think, effective_tools) {
        Ok(text) => sh.tok.encode(&text),
        Err(e) => return send_error(stream, 500, &format!("chat template: {e}")),
    };
    let (prompt, image_ranges) = if images.is_empty() {
        (prompt, Vec::new())
    } else {
        match expand_image_placeholders(prompt, &images) {
            Ok(v) => v,
            Err(e) => return send_error(stream, 400, &e),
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
    if params.logprobs && stream_mode {
        return send_error(
            stream,
            400,
            "logprobs is not supported with stream=true (use a non-streaming request)",
        );
    }
    let want_logprobs = params.logprobs;
    let n = match parse_n(&v) {
        Ok(n) => n,
        Err(e) => return send_error(stream, 400, &e),
    };
    if stream_mode && n > 1 {
        return send_error(
            stream,
            400,
            "n>1 is not supported with stream=true (use non-streaming requests)",
        );
    }
    let mut nonstream_results: Vec<GenResult> = Vec::new();
    if !stream_mode {
        for i in 0..n {
            let mut pi = params.clone();
            if i > 0 && pi.sampling.temperature > 0.0 {
                pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
            }
            let rx = match submit(sh, prompt.clone(), pi, image_ranges.clone()) {
                Ok(rx) => rx,
                Err(e) => return send_error(stream, 500, &e),
            };
            let mut result: Option<GenResult> = None;
            let mut err: Option<String> = None;
            for ev in rx {
                match ev {
                    Event::Token { .. } => {}
                    Event::Done(r) => result = Some(r),
                    Event::Error(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = err {
                return send_error(stream, 500, &e);
            }
            let Some(r) = result else {
                return send_error(stream, 500, "generation ended without a result");
            };
            nonstream_results.push(r);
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
            let parsed = if tools_on {
                parse_tool_response(&r.text)
            } else {
                None
            };
            let tool_note = match &parsed {
                Some(p) => format!(" [tool_calls={}]", p.calls.len()),
                None => String::new(),
            };
            if !sh.quiet {
                eprintln!(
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
    let rx = match submit(sh, prompt, params, image_ranges) {
        Ok(rx) => rx,
        Err(e) => return send_error(stream, 500, &e),
    };
    // ---------- streaming ----------
    write_sse_head(stream)?;
    if tools_on {
        return handle_chat_tool_stream(stream, rx, &id, created, &model, sh.quiet);
    }
    let base = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model});
    let mut first = base.clone();
    first["choices"] = json!([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]);
    write_sse(stream, &first)?;
    let mut prev = String::new();
    let mut err: Option<String> = None;
    let mut done: Option<GenResult> = None;
    for ev in rx {
        match ev {
            Event::Token { text } => {
                let clean = crate::session::stream_visible(&text);
                let delta = crate::session::stream_delta(&prev, clean);
                prev = clean.to_string();
                if delta.is_empty() {
                    continue;
                }
                let mut chunk = base.clone();
                chunk["choices"] = json!([{
                    "index": 0,
                    "delta": {"content": delta},
                    "finish_reason": null
                }]);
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
        if !sh.quiet {
            eprintln!(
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
        let mut fin = base.clone();
        fin["choices"] = json!([{"index": 0, "delta": {}, "finish_reason": r.finish_reason}]);
        fin["usage"] = usage_of(&r);
        write_sse(stream, &fin)?;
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

    // ----- streaming with active tools (buffered SSE emission) -----

    fn buffered_gen_result(text: &str, finish_reason: &str) -> GenResult {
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
        }
    }

    #[test]
    fn buffered_stream_tool_calls_chunks_shape() {
        // Qwen3 JSON tool-call markup (what the model emits as raw text).
        let r = buffered_gen_result(
            "  <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n",
            "stop",
        );
        let parsed = parse_tool_response(&r.text).unwrap();
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.content, None);
        let chunks = chat_buffered_stream_chunks(
            "chatcmpl-test",
            1_700_000_000,
            "Qwen3-0.6B",
            &r,
            Some(&parsed),
            0x1234,
        );
        assert_eq!(chunks.len(), 3); // role + one tool call + finish
        // Chunk 1: role chunk with explicit null content; no markup as content.
        let first = &chunks[0];
        assert_eq!(first["id"], "chatcmpl-test");
        assert_eq!(first["object"], "chat.completion.chunk");
        assert_eq!(first["created"], 1_700_000_000u64);
        assert_eq!(first["model"], "Qwen3-0.6B");
        assert_eq!(
            first["choices"][0],
            json!({"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null})
        );
        // Chunk 2: one indexed tool_call delta.
        let tc_chunk = &chunks[1];
        assert_eq!(tc_chunk["choices"][0]["finish_reason"], Value::Null);
        let d = &tc_chunk["choices"][0]["delta"];
        assert!(d.get("content").is_none(), "{d}");
        assert!(d.get("role").is_none(), "{d}");
        let tc = &d["tool_calls"][0];
        assert_eq!(tc["index"], 0);
        assert_eq!(tc["type"], "function");
        let id = tc["id"].as_str().unwrap();
        assert!(id.starts_with("call_"), "{id}");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], "{\"city\":\"Paris\"}");
        // Finish chunk: tool_calls + usage matching the non-stream shape.
        let fin = &chunks[2];
        assert_eq!(
            fin["choices"][0],
            json!({"index": 0, "delta": {}, "finish_reason": "tool_calls"})
        );
        assert_eq!(
            fin["usage"],
            json!({
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
                "prompt_tokens_details": {"cached_tokens": 4}
            })
        );
        // No content delta anywhere carries raw `<tool_call>` markup.
        for c in &chunks {
            if let Some(s) = c["choices"][0]["delta"].get("content").and_then(|x| x.as_str()) {
                assert!(!s.contains("<tool_call>"), "leaked markup: {s}");
            }
        }
    }

    #[test]
    fn buffered_stream_tool_calls_multiple_and_xml() {
        // Qwen3.5 / Qwen4 XML markup with two calls -> two indexed tool_call
        // chunks with distinct ids; finish_reason is always tool_calls.
        let r = buffered_gen_result(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n</tool_call>",
            "length",
        );
        let parsed = parse_tool_response(&r.text).unwrap();
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.content, None);
        let chunks = chat_buffered_stream_chunks("id", 1, "m", &r, Some(&parsed), 7);
        assert_eq!(chunks.len(), 4); // role + 2 calls + finish
        let tc0 = &chunks[1]["choices"][0]["delta"]["tool_calls"][0];
        let tc1 = &chunks[2]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc0["index"], 0);
        assert_eq!(tc0["function"]["name"], "get_weather");
        assert_eq!(tc0["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(tc1["index"], 1);
        assert_eq!(tc1["function"]["name"], "get_time");
        assert_eq!(tc1["function"]["arguments"], "{\"tz\":\"UTC\"}");
        assert_ne!(tc0["id"], tc1["id"]);
        assert_eq!(chunks[3]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(chunks[3]["usage"]["completion_tokens"], 3);
    }

    #[test]
    fn buffered_stream_prose_then_tool_call_keeps_prose_drops_markup() {
        let prose = "I'll check the weather in Paris for you right away.";
        let markup = format!(
            "{prose}<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
        );
        let r = buffered_gen_result(&markup, "stop");
        let parsed = parse_tool_response(&r.text).unwrap();
        assert_eq!(parsed.content.as_deref(), Some(prose));
        assert_eq!(parsed.calls.len(), 1);
        let chunks = chat_buffered_stream_chunks("chatcmpl-prose", 5, "m", &r, Some(&parsed), 11);
        // role + prose content delta + tool_call delta + finish
        assert_eq!(chunks.len(), 4);
        assert_eq!(
            chunks[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": null})
        );
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": prose}));
        let tc = &chunks[2]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(
            chunks[3]["choices"][0],
            json!({"index": 0, "delta": {}, "finish_reason": "tool_calls"})
        );
        assert_eq!(chunks[3]["usage"]["prompt_tokens"], 10);
        // Concatenated content deltas equal the non-stream message.content
        // and never carry raw markup.
        let joined: String = chunks
            .iter()
            .filter_map(|c| {
                c["choices"][0]["delta"]
                    .get("content")
                    .and_then(|x| x.as_str())
            })
            .collect();
        assert_eq!(joined, prose);
        for c in &chunks {
            if let Some(s) = c["choices"][0]["delta"].get("content").and_then(|x| x.as_str()) {
                for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
                    assert!(!s.contains(needle), "markup leaked in delta: {s}");
                }
            }
        }
    }

    #[test]
    fn buffered_stream_plain_content_matches_nonstream() {
        let text = "hello";
        let r = buffered_gen_result(text, "stop");
        assert!(parse_tool_calls(&r.text).is_none());
        let chunks = chat_buffered_stream_chunks("chatcmpl-p", 42, "m", &r, None, 99);
        assert_eq!(chunks.len(), 3); // role + content + finish
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant"}));
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "hello"}));
        assert_eq!(chunks[1]["choices"][0]["finish_reason"], Value::Null);
        assert_eq!(
            chunks[2]["choices"][0],
            json!({"index": 0, "delta": {}, "finish_reason": "stop"})
        );
        assert_eq!(chunks[2]["usage"]["prompt_tokens"], 10);
        assert_eq!(chunks[2]["usage"]["completion_tokens"], 3);
        assert_eq!(chunks[2]["usage"]["total_tokens"], 13);
        assert_eq!(chunks[2]["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
        // Concatenated content deltas equal the non-streaming message.content.
        let joined: String = chunks
            .iter()
            .filter_map(|c| {
                c["choices"][0]["delta"]
                    .get("content")
                    .and_then(|x| x.as_str())
            })
            .collect();
        assert_eq!(joined, text);
        for c in &chunks {
            assert!(c["choices"][0]["delta"].get("tool_calls").is_none(), "{c}");
        }
        // Empty plain generation (e.g. length stop before any text): one empty
        // content delta still keeps concatenation == non-stream content.
        let r = buffered_gen_result("", "length");
        let chunks = chat_buffered_stream_chunks("x", 0, "m", &r, None, 0);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": ""}));
        assert_eq!(
            chunks[2]["choices"][0],
            json!({"index": 0, "delta": {}, "finish_reason": "length"})
        );
    }

    #[test]
    fn buffered_stream_error_event_matches_sse_convention() {
        assert_eq!(
            sse_error_event("worker exploded"),
            json!({"error": {"message": "worker exploded", "type": "server_error"}})
        );
    }

    /// Feed `events` through `handle_chat_tool_stream` over a loopback socket
    /// and return `(handler result, raw SSE body)`.
    fn run_buffered_tool_stream(events: Vec<Event>) -> (Result<(), String>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let (tx, rx) = mpsc::channel::<Event>();
        for ev in events {
            tx.send(ev).unwrap();
        }
        drop(tx);
        let res = handle_chat_tool_stream(&mut server, rx, "chatcmpl-test", 123, "m", true);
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

    #[test]
    fn buffered_stream_handler_emits_tool_calls_plain_and_error() {
        fn parsed_sse(body: &str) -> Vec<Value> {
            assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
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

        // Tool-call generation: raw markup arrives as token deltas and r.text,
        // but only structured tool_calls reach the wire (no markup leak).
        let markup = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n";
        let (res, body) = run_buffered_tool_stream(vec![
            Event::Token { text: "<tool_call>".into() },
            Event::Token { text: "\n{\"name\": \"get_weather\"}".into() },
            Event::Token { text: " markup ignored until Done".into() },
            Event::Done(buffered_gen_result(markup, "stop")),
        ]);
        assert!(res.is_ok(), "{res:?}");
        assert!(!body.contains("<tool_call>"), "leaked markup: {body}");
        let chunks = parsed_sse(&body);
        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": null})
        );
        assert_eq!(
            chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(chunks[2]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(chunks[2]["usage"]["prompt_tokens"], 10);

        // Plain buffered generation: token deltas discarded, whole r.text sent
        // once as content, then finish + usage + [DONE].
        let (res, body) = run_buffered_tool_stream(vec![
            Event::Token { text: "hel".into() },
            Event::Token { text: "lo".into() },
            Event::Done(buffered_gen_result("hello", "stop")),
        ]);
        assert!(res.is_ok(), "{res:?}");
        let chunks = parsed_sse(&body);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant"}));
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": "hello"}));
        assert_eq!(chunks[2]["choices"][0]["finish_reason"], "stop");
        assert_eq!(chunks[2]["usage"]["total_tokens"], 13);

        // Worker error while buffering: SSE error event + [DONE], no finish
        // chunk and no leaked generation text.
        let (res, body) = run_buffered_tool_stream(vec![
            Event::Token { text: "<tool_call>".into() },
            Event::Error("worker exploded".into()),
        ]);
        assert!(res.is_ok(), "{res:?}");
        assert_eq!(
            body,
            "data: {\"error\":{\"message\":\"worker exploded\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n"
        );
    }

    #[test]
    fn parse_n_accepts_and_validates() {
        assert_eq!(parse_n(&json!({})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": null})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": 1})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": 8})).unwrap(), 8);
        for bad in [
            json!({"n": 0}),
            json!({"n": 9}),
            json!({"n": -1}),
            json!({"n": 1.5}),
            json!({"n": "2"}),
            json!({"n": true}),
        ] {
            assert!(parse_n(&bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn parse_logit_bias_accepts_and_validates() {
        assert_eq!(parse_logit_bias(&json!({})).unwrap(), vec![]);
        assert_eq!(
            parse_logit_bias(&json!({"logit_bias": null})).unwrap(),
            vec![]
        );
        assert_eq!(
            parse_logit_bias(&json!({"logit_bias": {}})).unwrap(),
            vec![]
        );
        // Sorted by id; range edges and fractional values accepted.
        let b = parse_logit_bias(&json!({
            "logit_bias": {"10": 1.5, "2": -100, "5": 0, "7": 100}
        }))
        .unwrap();
        assert_eq!(b, vec![(2, -100.0), (5, 0.0), (7, 100.0), (10, 1.5)]);
        for bad in [
            json!({"logit_bias": []}),
            json!({"logit_bias": "x"}),
            json!({"logit_bias": 3}),
            json!({"logit_bias": {"abc": 1}}),
            json!({"logit_bias": {"-1": 1}}),
            json!({"logit_bias": {"1": "2"}}),
            json!({"logit_bias": {"1": null}}),
            json!({"logit_bias": {"1": 100.1}}),
            json!({"logit_bias": {"1": -101}}),
        ] {
            assert!(parse_logit_bias(&bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn buffered_stream_handler_prose_before_xml_tool_call() {
        let prose = "I'll check the weather in Paris for you right away.";
        let markup = format!(
            "{prose}<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
        );
        let (res, body) = run_buffered_tool_stream(vec![
            Event::Token { text: prose.into() },
            Event::Token { text: "<tool_call>".into() },
            Event::Done(buffered_gen_result(&markup, "stop")),
        ]);
        assert!(res.is_ok(), "{res:?}");
        // Raw tool-call XML never reaches the SSE wire.
        for needle in ["<tool_call>", "</tool_call>", "<function=", "<parameter="] {
            assert!(!body.contains(needle), "leaked {needle:?} in SSE body: {body}");
        }
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        let chunks: Vec<Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|p| *p != "[DONE]")
            .map(|p| serde_json::from_str::<Value>(p).unwrap())
            .collect();
        // role + prose content + tool_call + finish
        assert_eq!(chunks.len(), 4, "{body}");
        assert_eq!(
            chunks[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": null})
        );
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({"content": prose}));
        let tc = &chunks[2]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["index"], 0);
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(
            chunks[3]["choices"][0],
            json!({"index": 0, "delta": {}, "finish_reason": "tool_calls"})
        );
        assert_eq!(chunks[3]["usage"]["prompt_tokens"], 10);
        let streamed: String = chunks
            .iter()
            .filter_map(|c| {
                c["choices"][0]["delta"]
                    .get("content")
                    .and_then(|x| x.as_str())
            })
            .collect();
        assert_eq!(streamed, prose);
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
                r#"{"type":"json_schema","json_schema":{"schema":{"oneOf":[]}}}"#,
                "unsupported schema keyword 'oneOf'",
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
    let prompt_ids: Vec<u32> = match v.get("prompt") {
        Some(Value::String(s)) => sh.tok.encode(s),
        Some(Value::Array(a)) => match a.first() {
            Some(Value::String(s)) => sh.tok.encode(s),
            Some(Value::Number(_)) => {
                let mut ids = Vec::with_capacity(a.len());
                for x in a {
                    match x.as_u64() {
                        Some(n) => ids.push(n as u32),
                        None => return send_error(stream, 400, "'prompt' token ids must be integers"),
                    }
                }
                ids
            }
            _ => return send_error(stream, 400, "'prompt' array must contain strings or token ids"),
        },
        _ => return send_error(stream, 400, "'prompt' is required"),
    };
    if prompt_ids.is_empty() {
        return send_error(stream, 400, "prompt produced zero tokens");
    }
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
    let stream_mode = get_bool(&v, "stream").unwrap_or(false);
    if params.logprobs && stream_mode {
        return send_error(
            stream,
            400,
            "logprobs is not supported with stream=true (use a non-streaming request)",
        );
    }
    let want_logprobs = params.logprobs;
    let n = match parse_n(&v) {
        Ok(n) => n,
        Err(e) => return send_error(stream, 400, &e),
    };
    if stream_mode && n > 1 {
        return send_error(
            stream,
            400,
            "n>1 is not supported with stream=true (use non-streaming requests)",
        );
    }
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
            let mut result: Option<GenResult> = None;
            let mut err: Option<String> = None;
            for ev in rx {
                match ev {
                    Event::Token { .. } => {}
                    Event::Done(r) => result = Some(r),
                    Event::Error(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = err {
                return send_error(stream, 500, &e);
            }
            let Some(r) = result else {
                return send_error(stream, 500, "generation ended without a result");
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
                eprintln!(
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
            choices.push(json!({
                "text": r.text,
                "index": i,
                "logprobs": if want_logprobs { completion_logprobs(&r, &sh.tok) } else { Value::Null },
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
    let rx = match submit(sh, prompt_ids, params, Vec::new()) {
        Ok(rx) => rx,
        Err(e) => return send_error(stream, 500, &e),
    };
    write_sse_head(stream)?;
    let base = json!({"id": id, "object": "text_completion", "created": created, "model": model});
    let mut prev = String::new();
    let mut err: Option<String> = None;
    let mut done: Option<GenResult> = None;
    for ev in rx {
        match ev {
            Event::Token { text } => {
                let clean = crate::session::stream_visible(&text);
                let delta = crate::session::stream_delta(&prev, clean);
                prev = clean.to_string();
                if delta.is_empty() {
                    continue;
                }
                let mut chunk = base.clone();
                chunk["choices"] = json!([{"text": delta, "index": 0, "logprobs": null, "finish_reason": null}]);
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
        let mut fin = base.clone();
        fin["choices"] = json!([{"text": "", "index": 0, "logprobs": null, "finish_reason": r.finish_reason}]);
        fin["usage"] = usage_of(&r);
        write_sse(stream, &fin)?;
    }
    stream
        .write_all(b"data: [DONE]\n\n")
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write: {e}"))
}
