# Round 119 handoff — `/slots` + `/metrics` diagnostics

Follow-up to round 118 (`417bd51`), closing P7 #6's `/slots` + `/metrics`
introspection item and the natural observability pair for the multi-track prefix
cache.

## Endpoints

- **`GET /slots`** → JSON (extension; not llama.cpp's active-slot schema):
  ```json
  {"object":"list","model":"qwen4","data":[
     {"id":0,"pos":16,"tokens":16,"bytes":66384000,"kind":"boundary","last_used":5},
     ...
   ],
   "snapshot_entries":7,"snapshot_bytes":465725128,
   "snapshot_budget_bytes":2147483648,"snapshot_budget_mib":2048,"snapshot_max":48,
   "cached_prefix_tokens":35,"requests_total":3,"generated_tokens_total":24,
   "queue_depth":0,"errors_total":0}
  ```
  `kind` = `prefill` / `end` / `boundary`; entries sorted by `(pos, kind,
  last_used)`; snapshot list comes from `Session::snapshot_slots()` and limits
  from `Session::snapshot_pool_limits()`.
- **`GET /metrics`** → Prometheus text (`text/plain; version=0.0.4; charset=utf-8`),
  17 metrics with `# HELP` / `# TYPE`:
  `inferdna2_up`, `_uptime_seconds`, `_requests_total`, `_errors_total`,
  `_prompt_tokens_total`, `_cached_prompt_tokens_total`,
  `_generated_tokens_total`, `_queue_depth`, `_cached_prefix_tokens`,
  `_snapshot_entries`, `_snapshot_bytes`, `_snapshot_budget_bytes`,
  `_snapshot_max`, `_last_prompt_tokens`, `_last_cached_prompt_tokens`,
  `_last_prefill_ms`, `_last_decode_ms`.
- Both handlers read the last published `ServerState` (mutex held only to copy
  values — no generation-queue round trip), so they respond while a request is
  running. 404 hint now lists `/slots`, `/metrics`.

## Implementation

- `crates/inferdna2-serve/src/session.rs`: `pub struct SnapshotSlot { pos,
  tokens, bytes, kind, last_used }`; `Session::snapshot_slots()` and
  `Session::snapshot_pool_limits()`.
- `crates/inferdna2-serve/src/server.rs`: `ServerState` + `Shared.state:
  Arc<Mutex<ServerState>>`; `worker_loop` takes the state, decrements
  `queue_depth` on dequeue, updates counters/last metrics + calls
  `refresh_from_session(&sess)` after every `generate` (Ok or Err) and
  image-embedding errors; `submit()` increments `queue_depth` before send
  (rolls back on send failure); `send_text` helper; `slots_json`,
  `metrics_text` pure helpers; routes added; new unit test
  `diagnostics_views_report_slots_and_metrics` (JSON fields + all metric lines
  parsed as `inferdna2_* <number>`). Serve tests **8 → 9**.
- `metrics_text` takes `(state, created, now)` so uptime is testable.

## Live test (Qwen4 q8, ctx 1024, A/B/A, `INF_SNAP_DEBUG=1`)

Requests: A `"The capital of France is"` (28/0 cold, 1477 ms), B `"The capital of
Italy is"` (28 prompt, **16 cached**, 704 ms, `**Rome** (Roma).\n\n`), A again
(28/28 cached, 298 ms, same Paris).

- `/slots` (200, `application/json`): **7 entries / 465,725,128 B**, budget
  **2048 MiB / 48**, `cached_prefix_tokens=35`, requests 3, generated 24,
  queue 0, errors 0. Slots: boundary pos 16; boundary pos 26 ×2 (A/B branches);
  prefill pos 28 ×2; end pos 35 ×2.
- `/metrics` (200, `text/plain; version=0.0.4; charset=utf-8`, 2325 B):
  `requests_total 3`, `prompt_tokens_total 84`, `cached_prompt_tokens_total 44`,
  `generated_tokens_total 24`, `queue_depth 0`, `cached_prefix_tokens 35`,
  `snapshot_entries 7`, `snapshot_bytes 465725128`,
  `snapshot_budget_bytes 2147483648`, `snapshot_max 48`,
  `last_prompt_tokens 28`, `last_cached_prompt_tokens 28`, `last_prefill_ms
  0.000`, `last_decode_ms 190.752`, `errors_total 0`, `up 1`, `uptime 3`.

## Tests

`cargo test --release --workspace` green: engine 60 + 13 ignored, gguf 10,
model 3, **serve 9**, tokenizer 4. `check_links.py --all`: 36 files, 0 issues.
Release binary rebuilt.

## Limits / notes

- `/slots` is an inferdna2 diagnostic schema (snapshot pool), not a
  llama.cpp-compatible active-slot list; no per-slot prompt text is exposed
  (only lengths/pos/bytes/kind/last_used).
- Counters are process-lifetime and reset on restart; `last_error` is tracked in
  state but not exported yet.
- `/metrics` is a snapshot of counters/last request, not histograms; labels are
  omitted (single model per process).
- Still open (P3/P7): token-id history for assistant-boundary multi-turn reuse,
  grammar/JSON-constrained decoding, optional snapshot persistence, Qwen4 batched
  prefill/QSA work, Magnitude-style prefetch replay, femto phase-2 kernels.

## Files changed

- `crates/inferdna2-serve/src/session.rs`, `crates/inferdna2-serve/src/server.rs`
- docs: `README.md`, `docs/OPERATIONS.md`, `docs/ARCHITECTURE.md`,
  `docs/STATUS.md`, `docs/MODELS/qwen4.md`, `docs/PRIOR_ART.md`,
  `docs/IMPLEMENTATION_PLAN.md`, `docs/HISTORY/ROUNDS.md`,
  `tools/ref/README.md`, `tools/ref/round119_handoff.md`
- scripts: `tools/ref/r119_docs.py`; scratch `tools/ref/scan_work/serve119.py`
  (ignored)
