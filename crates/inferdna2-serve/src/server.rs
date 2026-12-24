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
use inferdna2_tokenizer::{ChatMessage, Tokenizer};
use serde_json::{Value, json};

use crate::session::{GenParams, GenResult, ModelConfigOpts, SendSession, Session, SnapshotSlot};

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

/// Parse `response_format`: absent/`text` = off; `json_object` = constrained
/// JSON object (round 123); anything else (incl. `json_schema`) is rejected.
fn parse_response_format(v: &Value) -> Result<bool, String> {
    let Some(rf) = v.get("response_format") else {
        return Ok(false);
    };
    if rf.is_null() {
        return Ok(false);
    }
    let ty = rf
        .get("type")
        .and_then(|t| t.as_str())
        .ok_or("response_format.type is required")?;
    match ty {
        "text" => Ok(false),
        "json_object" => Ok(true),
        "json_schema" => Err(
            "response_format type 'json_schema' is not supported (use 'json_object' or 'text')"
                .into(),
        ),
        other => Err(format!(
            "unsupported response_format.type '{other}' (use 'json_object' or 'text')"
        )),
    }
}

fn build_params(v: &Value, sh: &Shared, json_object: bool) -> GenParams {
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

fn handle_chat(stream: &mut TcpStream, sh: &Shared, body: &[u8]) -> Result<(), String> {
    let v: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, &format!("invalid JSON body: {e}")),
    };
    let json_object = match parse_response_format(&v) {
        Ok(b) => b,
        Err(e) => return send_error(stream, 400, &e),
    };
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
            _ => return send_error(stream, 400, &format!("messages[{i}].content missing")),
        };
        if role.is_empty() {
            return send_error(stream, 400, &format!("messages[{i}].role missing"));
        }
        msgs.push(ChatMessage {
            role,
            content,
            images: n_images,
        });
    }
    let think = think_of(&v, sh.default_think);
    let prompt = match sh.tok.render_chat(&msgs, think) {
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
    let params = build_params(&v, sh, json_object);
    if json_object && params.logprobs {
        return send_error(
            stream,
            400,
            "logprobs is not supported with response_format json_object",
        );
    }
    if json_object && (!params.stop_strings.is_empty() || !params.stop_token_ids.is_empty()) {
        return send_error(
            stream,
            400,
            "stop strings/token ids are not supported with response_format json_object",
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
    let rx = match submit(sh, prompt, params, image_ranges) {
        Ok(rx) => rx,
        Err(e) => return send_error(stream, 500, &e),
    };
    let id = format!("chatcmpl-{}", unix_us());
    let created = unix_now();
    let model = get_str(&v, "model").unwrap_or_else(|| sh.model_id.clone());
    if !stream_mode {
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
        if !sh.quiet {
            eprintln!(
                "[serve] chat {}: {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}",
                id,
                r.prompt_tokens,
                r.cached_tokens,
                r.prefill_tokens,
                r.tokens.len(),
                r.prefill_ms,
                r.decode_ms,
                r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
                if r.finish_reason == "length" { " [length]" } else { "" }
            );
        }
        return send_json(
            stream,
            200,
            &json!({
                "id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": r.text},
                    "logprobs": if want_logprobs { chat_logprobs(&r, &sh.tok) } else { Value::Null },
                    "finish_reason": r.finish_reason
                }],
                "usage": usage_of(&r)
            }),
        );
    }
    // ---------- streaming ----------
    write_sse_head(stream)?;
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
        let _ = write_sse(stream, &json!({"error": {"message": e, "type": "server_error"}}));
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
    let json_object = match parse_response_format(&v) {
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
    let params = build_params(&v, sh, json_object);
    if json_object && params.logprobs {
        return send_error(
            stream,
            400,
            "logprobs is not supported with response_format json_object",
        );
    }
    if json_object && (!params.stop_strings.is_empty() || !params.stop_token_ids.is_empty()) {
        return send_error(
            stream,
            400,
            "stop strings/token ids are not supported with response_format json_object",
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
    let rx = match submit(sh, prompt_ids, params, Vec::new()) {
        Ok(rx) => rx,
        Err(e) => return send_error(stream, 500, &e),
    };
    let id = format!("cmpl-{}", unix_us());
    let created = unix_now();
    let model = get_str(&v, "model").unwrap_or_else(|| sh.model_id.clone());
    if !stream_mode {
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
        if !sh.quiet {
            eprintln!(
                "[serve] completion {}: {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s)",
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
        return send_json(
            stream,
            200,
            &json!({
                "id": id, "object": "text_completion", "created": created, "model": model,
                "choices": [{
                    "text": r.text, "index": 0,
                    "logprobs": if want_logprobs { completion_logprobs(&r, &sh.tok) } else { Value::Null },
                    "finish_reason": r.finish_reason
                }],
                "usage": usage_of(&r)
            }),
        );
    }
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
        let _ = write_sse(stream, &json!({"error": {"message": e, "type": "server_error"}}));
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
