def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('# GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions (SSE streaming)',
     '# GET /health, /v1/models, /slots, /metrics; POST /v1/chat/completions, /v1/completions (SSE streaming)'),
    ('exposes `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,\n`POST /v1/completions`, SSE streaming, sampling (`temperature`, `top_p`,',
     'exposes `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,\n`POST /v1/completions`, diagnostics `GET /slots` (prefix-snapshot pool and\nrequest counters, JSON) and `GET /metrics` (Prometheus text), SSE streaming,\nsampling (`temperature`, `top_p`,'),
    ('automatically; Qwen4 does so via round-111 full-state snapshots (identical\nprompts get 100% reuse; multi-turn reuse stops at the assistant-header\nboundary when the re-tokenized assistant text differs).',
     'automatically; Qwen4 does so via full-state snapshots since round 111 and a\nmulti-track self-keyed snapshot pool since round 118 (identical prompts get\n100% reuse; switching between conversation tracks restores each; multi-turn\nreuse stops at the assistant-header boundary when the re-tokenized assistant\ntext differs).'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–118 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–119 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('- `GET /v1/models` → loaded model `id`; **also lists sibling GGUFs in the same\n  directory** (including shards/mmproj) even though only the loaded model is\n  served; the request `model` field is echoed but not used for routing.',
     '- `GET /v1/models` → loaded model `id`; **also lists sibling GGUFs in the same\n  directory** (including shards/mmproj) even though only the loaded model is\n  served; the request `model` field is echoed but not used for routing.\n- `GET /slots` (round 119) → JSON snapshot/prefix view: `object:"list"`, `model`,\n  `data` (one entry per retained snapshot: `id`, `pos`, `tokens`, `bytes`,\n  `kind` = `prefill`/`end`/`boundary`, `last_used`), pool limits\n  (`snapshot_entries`, `snapshot_bytes`, `snapshot_budget_bytes`,\n  `snapshot_budget_mib`, `snapshot_max`), `cached_prefix_tokens` (live KV\n  length), and counters (`requests_total`, `generated_tokens_total`,\n  `queue_depth`, `errors_total`).\n- `GET /metrics` (round 119) → Prometheus text (`text/plain; version=0.0.4`):\n  `inferdna2_up`, `_uptime_seconds`, `_requests_total`, `_errors_total`,\n  `_prompt_tokens_total`, `_cached_prompt_tokens_total`,\n  `_generated_tokens_total`, `_queue_depth`, `_cached_prefix_tokens`,\n  `_snapshot_entries`, `_snapshot_bytes`, `_snapshot_budget_bytes`,\n  `_snapshot_max`, and `_last_{prompt_tokens,cached_prompt_tokens,prefill_ms,\n  decode_ms}`. Counters update after each queued job finishes; `/slots` and\n  `/metrics` never touch the worker queue (lock-free of generation; read the\n  last published state and work while a job is running).'),
])

# ------------------------------------------------------------------ ARCHITECTURE.md
rw('docs/ARCHITECTURE.md', [
    ('queue (single-flight; queued requests wait in FIFO order). Endpoints `/health`,\n  `/v1/models` (GGUF stems in the model\'s directory + loaded model), `/v1/chat/completions`\n  (SSE streaming + non-stream), `/v1/completions` (SSE streaming + non-stream); `usage`',
     'queue (single-flight; queued requests wait in FIFO order). Endpoints `/health`,\n  `/v1/models` (GGUF stems in the model\'s directory + loaded model), `/v1/chat/completions`\n  (SSE streaming + non-stream), `/v1/completions` (SSE streaming + non-stream),\n  and diagnostics `/slots` (snapshot pool + counters, JSON) / `/metrics`\n  (Prometheus text; last published worker state, no queue round-trip); `usage`'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE streaming, sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/JSON-mode/logprobs, one model per process |',
     '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/JSON-mode/logprobs, one model per process |'),
    ('3. **Qwen4 serving usability:** multi-track prefix cache **done round 118**;\n   next: `/slots`+`/metrics` introspection, token-id history for better\n   multi-turn `cached_tokens`, trim GDN snapshot cost, optional OpenAI\n   tools/JSON mode.',
     '3. **Qwen4 serving usability:** multi-track prefix cache **done round 118** and\n   `/slots`+`/metrics` diagnostics **done round 119**; next: token-id history\n   for better multi-turn `cached_tokens`, optional snapshot persistence, trim\n   GDN snapshot cost, optional OpenAI tools/JSON mode.'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  Tests: engine 60+13 ignored, gguf 10, model 3, **serve 8**, tokenizer 4.

Full round index:'''
new = '''  Tests: engine 60+13 ignored, gguf 10, model 3, **serve 8**, tokenizer 4.
- **119:** diagnostics endpoints **`GET /slots`** (JSON: retained snapshot list
  with pos/tokens/bytes/kind/last_used, pool limits, cached prefix length,
  requests/generated/queue/errors counters) and **`GET /metrics`** (Prometheus
  text: up, uptime, request/error/prompt/cached/generated/token counters, queue
  depth, snapshot entries/bytes/budget/max, last prompt/cached/prefill/decode
  gauges). Shared `ServerState` is updated by the worker after each job and
  refreshed from Session; handlers read the last published state without
  touching the generation queue. Live Qwen4 serve (ctx 1024, A/B/A): `/slots`
  → 7 entries / 465,725,128 B, budget 2048 MiB / 48, cached_prefix 35,
  requests 3, generated 24, queue 0, errors 0; `/metrics` → 84 prompt tokens,
  44 cached, 24 generated, last cached 28, last decode 190.752 ms. Tests: engine
  60+13 ignored, gguf 10, model 3, **serve 9**, tokenizer 4 (new diagnostics
  view test).

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–118)', '## Recent milestones (rounds 108–119)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round118_handoff.md`; details for
114–118: `tools/ref/round114_handoff.md` … `round118_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round119_handoff.md`; details for
114–119: `tools/ref/round114_handoff.md` … `round119_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`cargo test --release --workspace` (round 118: engine 60 passed + 13 ignored, gguf 10, model 3, serve 8, tokenizer 4).',
     '`cargo test --release --workspace` (round 119: engine 60 passed + 13 ignored, gguf 10, model 3, serve 9, tokenizer 4).'),
    ('The pool grew to 15 entries / ~954 MiB over the 7-request run. Draft-attached sessions only restore snapshots along the live KV sequence (draft KV is rewound with `set_pos`).',
     'The pool grew to 15 entries / ~954 MiB over the 7-request run. Draft-attached sessions only restore snapshots along the live KV sequence (draft KV is rewound with `set_pos`). **Introspection (round 119):** `GET /slots` lists each retained snapshot (`pos`, `tokens`, `bytes`, `kind`, `last_used`) plus pool limits/`cached_prefix_tokens`/request counters (live A/B/A: 7 entries / 465,725,128 B, budget 2048 MiB / 48, cached_prefix 35, requests 3, generated 24); `GET /metrics` exposes the same as Prometheus counters/gauges (live: 84 prompt tokens, 44 cached, 24 generated, last cached 28, last decode 190.752 ms).'),
    ('- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, self-keyed multi-track snapshot pool + LRU, snapshot arms; open log says prefix snapshots when GPU MoE+QSA active), `crates/inferdna2-engine/src/runner.rs` (`Runner::Qwen4`), `crates/inferdna2-cli/src/main.rs` (`q4`, `INF_LOGITS_OUT`).',
     '- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, self-keyed multi-track snapshot pool + LRU, `snapshot_slots`/pool limits, snapshot arms; open log says prefix snapshots when GPU MoE+QSA active), `crates/inferdna2-serve/src/server.rs` (`/slots`, `/metrics`, shared `ServerState`), `crates/inferdna2-engine/src/runner.rs` (`Runner::Qwen4`), `crates/inferdna2-cli/src/main.rs` (`q4`, `INF_LOGITS_OUT`).'),
    ('[117](../../tools/ref/round117_handoff.md), [118](../../tools/ref/round118_handoff.md);',
     '[117](../../tools/ref/round117_handoff.md), [118](../../tools/ref/round118_handoff.md), [119](../../tools/ref/round119_handoff.md);'),
])

# ------------------------------------------------------------------ PRIOR_ART / PLAN
rw('docs/PRIOR_ART.md', [
    ('8. **Serving small wins.** UnbiasedHalo (llama.cpp-compatible `/slots`, `/metrics`),\n   SGLang (grammar/JSON-constrained decoding, RadixAttention), colibri (`coli mcp`),\n   LMCache (KV persistence across RAM/NVMe), vLLM/SGLang paged/radix prefix caches.\n   Our server has `/health`, `/v1/models`, chat/completions and one prefix track;\n   `/metrics` + cache/prefix introspection is ~1 d; grammar/JSON ~1–2 wk.',
     '8. **Serving small wins.** UnbiasedHalo (llama.cpp-compatible `/slots`, `/metrics`),\n   SGLang (grammar/JSON-constrained decoding, RadixAttention), colibri (`coli mcp`),\n   LMCache (KV persistence across RAM/NVMe), vLLM/SGLang paged/radix prefix caches.\n   **Done round 119:** `/slots` (snapshot pool + counters, JSON) and `/metrics`\n   (Prometheus text) on our server. Round 118 added the multi-track prefix pool.\n   Still open: grammar/JSON-constrained decoding (~1–2 wk), optional snapshot\n   RAM/NVMe persistence, token-id history for assistant-boundary reuse.'),
])
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–118) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108118).',
     'recent rounds (108–119) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108119).'),
    ('- **Multi-track prefix cache (done round 118):** `Session` retains full-state\n  snapshots self-keyed by token prefix in one LRU pool\n  (`INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48), so several conversation\n  tracks coexist and switching back restores them (A 28/28 298 ms, B 16/28\n  704 ms, A turn-2 35/53 873 ms, B turn-2 35/52 715 ms). Next: `/slots` +\n  `/metrics` introspection, optional disk persistence, token-id history for\n  assistant-boundary matches; donor-slot sharing remains prior art only.',
     '- **Multi-track prefix cache (done round 118) + diagnostics (done round 119):**\n  `Session` retains full-state snapshots self-keyed by token prefix in one LRU\n  pool (`INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48), so several conversation\n  tracks coexist and switching back restores them (A 28/28 298 ms, B 16/28\n  704 ms, A turn-2 35/53 873 ms, B turn-2 35/52 715 ms). `GET /slots` reports\n  the snapshot list/pool limits/counters and `GET /metrics` exports Prometheus\n  counters/gauges. Next: optional disk persistence, token-id history for\n  assistant-boundary matches, grammar/JSON decoding; donor-slot sharing remains\n  prior art only.'),
    ('   serve: A/B switch-back restored 28/28 298 ms, B 16/28 704 ms, A turn-2 35/53\n   873 ms, B turn-2 35/52 715 ms. Still open: `/slots` + `/metrics` introspection,\n   optional RAM/NVMe persistence, and (only if snapshot copy cost matters) donor\n   slot sharing as in llama.cpp PR #32358 / Magnitude worth formula. Watch Qwen4',
     '   serve: A/B switch-back restored 28/28 298 ms, B 16/28 704 ms, A turn-2 35/53\n   873 ms, B turn-2 35/52 715 ms. `/slots` + `/metrics` diagnostics landed round\n   119. Still open: optional RAM/NVMe persistence, token-id history, grammar/JSON,\n   and (only if snapshot copy cost matters) donor slot sharing as in llama.cpp\n   PR #32358 / Magnitude worth formula. Watch Qwen4'),
    ('6. **Small tuning/serving wins:** wave32 retile/LDS pad/`--ple-io direct` A/Bs\n   (1–3 d each; gfx1032 unproven; Radiance `libr2d` confirms gfx1032 constraints:\n   no bf16, 64 KiB LDS (ours 32 KiB), no async global→LDS); `/metrics` +\n   `/slots` + prefix introspection (~1 d); grammar/JSON decoding (1–2 wk).',
     '6. **Small tuning/serving wins:** `/metrics` + `/slots` + prefix introspection\n   **done round 119**; wave32 retile/LDS pad/`--ple-io direct` A/Bs\n   (1–3 d each; gfx1032 unproven; Radiance `libr2d` confirms gfx1032 constraints:\n   no bf16, 64 KiB LDS (ours 32 KiB), no async global→LDS); grammar/JSON\n   decoding (1–2 wk).'),
])

# ------------------------------------------------------------------ misc READMEs
rw('tools/ref/README.md', [
    ('| 113–118 | `round113_handoff.md` … `round118_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache |',
     '| 113–119 | `round113_handoff.md` … `round119_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 119' not in s:
    s = s.rstrip() + '''

## Round 119 — `/slots` + `/metrics` diagnostics

- **Code (`crates/inferdna2-serve/src/{session,server}.rs`):**
  `Session::snapshot_slots()` (pos/tokens/bytes/kind/last_used sorted by pos) +
  `Session::snapshot_pool_limits()`; server `Shared` gains
  `Arc<Mutex<ServerState>>` holding counters (requests/errors/prompt/cached/
  generated/queue depth, last prompt/cached/prefill/decode, last error) and the
  last `Session` snapshot view. Worker updates it after every job (including
  errors); `submit()` increments queue depth before enqueue and decrements on
  send failure; worker decrements on dequeue. New GET routes: **`/slots`** (JSON
  list + pool limits + cached_prefix_tokens + counters) and **`/metrics`**
  (Prometheus text, 17 metrics with HELP/TYPE; `send_text` helper); 404 hint
  lists them. Handlers never touch the generation queue (read last published
  state). New unit test `diagnostics_views_report_slots_and_metrics` parses
  every metric line; serve tests 8→9.
- **Live Qwen4 serve** (ctx 1024, A/B/A, `INF_SNAP_DEBUG=1`): `/slots` → 7
  entries / 465,725,128 B, budget 2048 MiB / 48, cached_prefix 35, requests 3,
  generated 24, queue 0, errors 0, slots at pos 16/26×2/28×2/35×2 (boundary/
  prefill/end); `/metrics` → 84 prompt tokens, 44 cached, 24 generated, last
  cached 28, last decode 190.752 ms, snapshot entries 7, budget 2,147,483,648.
  Content-type `application/json` / `text/plain; version=0.0.4`.
- **Docs:** OPERATIONS endpoint reference (`/slots`, `/metrics` fields + last-
  published-state semantics), README/ARCHITECTURE endpoint lists, qwen4 page
  (introspection + live values, source map), STATUS milestone 119 + row + next
  steps, PLAN P3/P7 #4/#6, PRIOR_ART §6 item 8 done note, tools/ref README,
  handoff `round119_handoff.md`. Tests: engine 60+13 ignored, gguf 10, model 3,
  serve 9, tokenizer 4; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–118',
                  '# Round index — rounds 1–112 + follow-ups 113–119', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 119 docs updated')
