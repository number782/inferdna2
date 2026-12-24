def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('`cached_tokens`, GGUF Jinja chat templates\n(`enable_thinking`), and Muse vision `image_url` (data/file/local; no HTTP\nfetch). It is a\n**single-flight worker** (one request at a time) with no auth, no\ntool-calling/`json_schema` API and no batching; one model per process.',
     '`cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), OpenAI `tools` /\n`tool_choice` pass-through with non-streaming `<tool_call>` parsing into\n`message.tool_calls` + tool-result round-trips (round 126), and Muse vision\n`image_url` (data/file/local; no HTTP fetch). It is a\n**single-flight worker** (one request at a time) with no auth, no\n`json_schema`/streaming tool-call deltas and no batching; one model per process.'),
    ('| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s); 4096-tok ctx8192: 31.3 ms/step, prefill 110.4 s (r125 radix select; 113.7 s off) |',
     '| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s); 4096-tok ctx8192: 31.3 ms/step, prefill 110.4 s (r125 radix; 113.7 s off); 8000-tok ctx8192: 32.9 ms/step, prefill 299.2 s (r126 radix on) |'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–125 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–126 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), `response_format: json_object` constrained decoding (round 123), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no tools/`json_schema`, one model per process |',
     '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), `response_format: json_object` constrained decoding (round 123), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls`/tool round-trips (round 126), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no `json_schema`/streaming tool-call deltas, one model per process |'),
    ('  (ctx 8192): prefill **110.4 s** (113.7 s radix-off), decode **31.3 ms/step**\n  (34.8 radix-off), output `" is Paris"` identical (round-125 A/B, full GPU QSA;\n  2058 radix off/on 52.77→52.56 s, 32.7→32.3 ms, `" The capital"`). Cold serve request',
     '  (ctx 8192): prefill **110.4 s** (113.7 s radix-off), decode **31.3 ms/step**\n  (34.8 radix-off), output `" is Paris"` identical (round-125 A/B, full GPU QSA;\n  2058 radix off/on 52.77→52.56 s, 32.7→32.3 ms, `" The capital"`). 8000-token\n  prompt (ctx 8192, round 126, radix on): prefill **299.2 s** (26.7 tok/s),\n  decode 32.9 ms/step, output `" The capital"`; 16k/32k prompt runs not run\n  (measured scaling implies ~15 / ~45–50 min per run). Cold serve request'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  round124 addendum.

Full round index:'''
new = '''  round124 addendum.
- **126 — four-lane sprint (see round126 handoff for details):**
  - **Long-context radix:** 8000-token prompt ctx 8192 radix-on e2e = **299.2 s**
    prefill / 32.9 ms decode / `" The capital"` (full GPU QSA, 100 MiB state).
    16k/32k runs skipped: 4k→8k scaling (110→299 s) implies ~15 / ~45–50 min
    per run; 32k select bench still 3.3 ms/layer.
  - **Qwen4 attention/spec:** `qsa_attend_rows` + merge (8 query heads/KV head,
    split-K, shared q8 K/V in LDS) validated (maxdiff ≤5.2e-7 vs 16-WG) and
    benched at device-local K/V: pos 2040 **198.1 vs 253.1 µs split4 / 525.8
    16-WG** (1.28×/2.65×), pos 2100 sparse 201.4 vs 262.4 µs; pos 1000 146.6 vs
    163.8 µs; **default OFF** (`INF_QWEN4_QSA_ROWS=1`; splits auto 8/12 or
    `INF_QWEN4_QSA_ROWS_SPLITS`), e2e A/B not run. Batched-prefill + MTP/DFlash2
    assessment: batched B=16 natural (all dense types except BF16 have existing
    `gemm_*`; main gap grouped IQ MoE); target 12–20 s for 2058; MTP `blk.40`
    actually **30 tensors / 464 MiB**, expected 1.1–1.3×, DFlash2 **fits memory**
    (~0.8–0.9 GiB with rollback) — MTP first, DFlash2 conditional; see
    `tools/ref/qwen4_batch_mtp_assessment.md`.
  - **Serving:** OpenAI `tools`/`tool_choice` pass-through + tool history
    rendering + Qwen3 JSON/Qwen4 XML `<tool_call>` parsing into
    `message.tool_calls`/`finish_reason:"tool_calls"` (non-streaming; 400 for
    stream+tools, json_object+tools; Qwen3-0.6B live weather tool + tool-result
    follow-up). JSON grammar **fuzz/property tests**: 9 tests, ~4.4M exhaustive
    cases + random/mutation/chunking, no FSM bug; 3 documented value-layer gaps
    (raw non-UTF8 strings, unpaired `\\uXXXX` surrogates, f64 overflow) which
    syntax-only mode intentionally accepts. Tests now engine **61 passed + 19
    ignored**, gguf 10, model 3, **serve 30**, **tokenizer 7** (111 passed total).
  - **P7:** Magnitude-style **prefetch offline replay**: env `INF_MOE_ROUTE_TRACE`
    + Qwen3-30B trace (52 tok × 48 layers) + replay; verdict **TUNE / don't wire
    now** — best calibrated predictor 41% useful precision on non-resident
    experts, realized −0.15 ms/tok (oracle bound 11.18 ms/tok); precision on
    non-resident misses is the blocker. Femto phase-2 first slice: Vulkan
    **PTQ1_0 GEMV + 32-wide FWHT** kernels validated on real femto weights
    (GEMV vs CPU fold+dequant max_abs 3.1e-6; FWHT bit-exact), bench gate_up
    0.0335 ms/expert batched down 0.0264; remaining engine wiring/cache/other
    ops. Artifacts: `tools/ref/prefetch_replay.{py,md}`,
    `tools/ref/qwen4_batch_mtp_assessment.md`, `femto_gpu.rs` + shaders.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–125)', '## Recent milestones (rounds 108–126)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round125_handoff.md`; details for
114–125: `tools/ref/round114_handoff.md` … `round125_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round126_handoff.md`; details for
114–126: `tools/ref/round114_handoff.md` … `round126_handoff.md`; research:''', 1)
# next steps refresh
old2 = '''1. **femto-mini phase 2:** Vulkan PTQ1_0 GEMV + expert cache, serve/bench,
   long-context SWA validation, Inkling chat/tool parser, vision (`inkling2v`);
   `flow femto` already names these as phase-2 gaps.
2. **Qwen4 long-context quality/perf:** decide f16 default for >1k contexts or
   hot f32/f16 ring; sparse-path near-tie validation; **batched Qwen4 prefill**
   (B=8..32 on existing 16-token GEMMs + grouped expert loads; headless prefill
   r117 + split-K QSA r122: 52.6 s), further QSA row-oriented geometry;
   tiled scorer + radix top-k `qsa_select` **done round 124** for sparse
   `n_pool >= 512`, **validated round 125** (4096-token A/B radix off→on:
   prefill 113.7→110.4 s, decode 34.8→31.3 ms, output identical; bench
   0.64→0.33 ms/layer at 1024 pools, 4.89→0.79 at 4096); remaining 8k/32k e2e
   runs; then MTP/DFlash2 batched verify (MTP first
   unless ≥0.3 GiB VRAM free; DFlash2 needs ~272+242.5 MiB resident).
3. **Qwen4 serving usability:** multi-track prefix cache **done round 118**,
   `/slots`+`/metrics` diagnostics **done round 119**, snapshot persistence
   **done round 120**, non-streaming `logprobs` **done round 121**, JSON-object
   constrained decoding **done round 123**; next: token-id history for better
   multi-turn `cached_tokens`, trim GDN snapshot cost, optional OpenAI tools /`json_schema` mode.
4. **Muse:** GPU prompt/DFlash verify (1–2 weeks) to move DFlash clearly ahead
   of CPU-only; long-context KV q8 only if ≥16k matters.
5. **Docs/goal 6:** keep active docs current; archive round notes as they land.
6. **Prior-art follow-ups (round 116 scan, verified round 117; [PRIOR_ART §6](PRIOR_ART.md), PLAN P7):**
   Qwen4 prefill: headless + split-K QSA done (52.6 s), next batched prefill + row-oriented QSA
   attention / tiled-radix select; Qwen4 speculation: DFlash2 assets real but
   8 GB fit is the blocker → MTP first; Magnitude economic prefetch gate → offline
   replay then wire; multi-track prefix (llama #32358 donor sharing); femto
   phase 2: PrismML Vulkan PTQ1_0 shader pair + 32-wide FWHT; small serving wins.'''
new2 = '''1. **femto-mini phase 2:** PTQ1_0 GEMV + 32-wide FWHT **done round 126** as
   standalone validated Vulkan kernels (`femto_gpu.rs`; real-weight GEMV
   max_abs 3.1e-6; FWHT bit-exact; batched gate_up 0.0335 ms/expert). Next:
   wire engine forward (norms/attention/shortconv/loop MLPs/router/SiTU/head;
   dense Q3_K/F32/BF16 via existing kernels), expert cache/pool, batched visit
   scheduling, GPU vs CPU oracle gate (`flow femto` gaps).
2. **Qwen4 long-context quality/perf:** 8k prompt e2e done round 126 (299.2 s,
   32.9 ms decode); 16k/32k e2e still unrun (est. 15 / 45–50 min each).
   **Batched prefill B=16 is the top perf item** (assessment: target 12–20 s
   for 2058; dense types covered except BF16; grouped IQ MoE is main gap);
   row-oriented `qsa_attend_rows` done behind env (1.1–1.3× attention dispatch,
   e2e A/B pending); `qsa_select` radix done r124/125; MTP first (blk.40 30
   tensors/464 MiB, est. 1.1–1.3×), DFlash2 memory fits (~0.8–0.9 GiB with
   rollback) but is second; see `tools/ref/qwen4_batch_mtp_assessment.md`.
3. **Qwen4 serving usability:** tools/function-calling **done round 126**
   (non-streaming `tools`/`tool_choice`, tool history, Qwen3 JSON + Qwen4 XML
   `<tool_call>` parsing, tool-result round-trip; 400 for stream+tools);
   JSON-object mode + FSM fuzz done r123/126; remaining: `json_schema`/tool-call
   grammar, streaming tool-call deltas, token-id history, GDN snapshot cost.
4. **Muse:** GPU prompt/DFlash verify (1–2 weeks) to move DFlash clearly ahead
   of CPU-only; long-context KV q8 only if ≥16k matters.
5. **Docs/goal 6:** keep active docs current; archive round notes as they land.
6. **Prior-art follow-ups (round 116 scan, verified round 117; [PRIOR_ART §6](PRIOR_ART.md), PLAN P7):**
   Qwen4 prefill: headless/split-K/8k e2e done, next batched prefill + rows e2e
   + MTP verify; Magnitude prefetch offline replay **done round 126 → TUNE/do
   not wire yet** (41% useful precision; need longer traces/better predictors);
   femto phase 2 first slice done (PTQ1_0 GEMV + FWHT), engine wiring next;
   multi-track prefix donor sharing/small serving wins remain.'''
assert old2 in s
s = s.replace(old2, new2, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('| 4096-token prompt, ctx 8192 | prefill **110.4 s** (r125; 113.7 s radix-off), decode **31.3 ms/step** (34.8 radix-off) | — (not measured) | — (not measured) |',
     '| 4096-token prompt, ctx 8192 | prefill **110.4 s** (r125; 113.7 s radix-off), decode **31.3 ms/step** (34.8 radix-off) | — (not measured) | — (not measured) |\n| 8000-token prompt, ctx 8192 | prefill **299.2 s** (r126, radix on; 26.7 tok/s), decode **32.9 ms/step** | — (not measured) | — (not measured) |'),
    ('`INF_QWEN4_QSA_RADIX=0` disables the round-124 tiled-scoring + radix top-k `qsa_select` (default on for sparse selection with `n_pool >= 512`, i.e. contexts above 2048 cells).',
     '`INF_QWEN4_QSA_RADIX=0` disables the round-124 tiled-scoring + radix top-k `qsa_select` (default on for sparse selection with `n_pool >= 512`, i.e. contexts above 2048 cells). `INF_QWEN4_QSA_ROWS=1` enables the round-126 row-oriented 8-heads/KV attention (`qsa_attend_rows` + merge; default **off**, q8 only, `n_sel >= 256`; `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto splits 8/<1500 cells, 12/≥1500).'),
    ('Round-125 measured e2e: 4096-token prompt prefill 110.4 s / decode 31.3 ms with radix on (full GPU QSA).',
     'Round-125 measured e2e: 4096-token prompt prefill 110.4 s / decode 31.3 ms with radix on (full GPU QSA). **Round-126 `qsa_attend_rows` (row-oriented 8-heads/KV, split-K, shared q8 K/V in LDS):** validated vs 16-WG/split4 at dense 1000/2040 and sparse 2100 (maxdiff ≤5.2e-7/≤1.8e-7); bench attention-dispatch only, device-local K/V, includes ~62 µs submit/fence: pos 1000 16-WG 298.8 / split4 163.8 / **rows s8 146.6 µs** (1.12×/2.04×); pos 2040 525.8 / 253.1 / **rows s12 198.1 µs** (1.28×/2.65×); pos 2100 sparse 531.9 / 262.4 / **rows s14 201.4 µs** (1.30×/2.64×); kernel-work estimate ~136 vs ~191 µs at 2040. Default OFF; e2e A/B pending. **Round-126 8k prompt:** 8000 tokens ctx 8192 radix-on e2e 299.2 s prefill / 32.9 ms decode / `" The capital"` (full GPU QSA, 100 MiB state); 16k/32k prompt runs not run (scaling implies ~15 / ~45–50 min per run). **Batched prefill + MTP/DFlash2 assessment:** see [qwen4_batch_mtp_assessment.md](../../tools/ref/qwen4_batch_mtp_assessment.md) — batched B=16 natural (dense types covered except BF16; grouped IQ MoE main gap; target 12–20 s for 2058); MTP `blk.40` is 30 tensors / 464.24 MiB (not 29), est. 1.1–1.3×; DFlash2 memory fits (~0.8–0.9 GiB with rollback), so MTP first / DFlash2 conditional.'),
    ('- **No prompt batching**: prefill is still token-by-token; round 117 removed the per-token head/readback for non-final prompt tokens and round 122 added split-K QSA attention (2058 tokens = **52.6 s** GPU, 127.3 s host; 512 tokens 13.16 s). Remaining: batch B=8..32 on the existing 16-token GEMMs (only BF16 GEMM missing) + grouped token-expert loads (2058-token estimate ~12–20 s), further QSA attention work (8 query heads/KV head row-oriented geometry, 16 cells × 16 residues; attacks decode 32.7 ms at 2k and verify rows); tiled scorer + radix top-k `qsa_select` for ≥4k **landed round 124** (bench 6.2× at 4096 pools; r125 4096-token A/B: prefill 113.7→110.4 s, decode 34.8→31.3 ms, identical output). 5-token ~284 ms and 48-gen ~32.5–33.2 ms/step are steady-state.',
     '- **No prompt batching**: prefill is still token-by-token; round 117 removed the per-token head/readback for non-final prompt tokens and round 122 added split-K QSA attention (2058 tokens = 52.6 s; 4096 = 110.4 s; 8000 = **299.2 s** round 126, 32.9 ms decode; 16k/32k e2e unrun). Remaining: batch B=8..32 on existing 16-token GEMMs (only BF16 GEMM missing; **grouped IQ MoE is the main gap**) + grouped token-expert loads (assessment target 12–20 s for 2058; estimate 20–30 s if grouped MoE/GEMM underperforms; ~2–3 weeks); row-oriented `qsa_attend_rows` done behind env (1.1–1.3× attention dispatch, e2e A/B pending); tiled scorer + radix top-k `qsa_select` landed r124/125; MTP first (blk.40 30 tensors/464 MiB), DFlash2 conditional. 5-token ~284 ms and 48-gen ~32.5–33.2 ms/step are steady-state.'),
    ('- **Spec / MTP off**: `--spec` other than off/auto rejected; `blk.40` (29-tensor MTP QSA+MoE layer) unwired.',
     '- **Spec / MTP off**: `--spec` other than off/auto rejected; `blk.40` MTP layer unwired. Round-126 assessment: `blk.40` is actually **30 tensors / 464.24 MiB** (QSA 14.63, indexer 2.50, mHC 4.60, router 2.01, Q4_K routed experts 432.00, shared 1.69, `nextn.*` 6.82; all in shard 1; `nextn_predict_layers=1`; loader excludes it); draft step ~3.5–5 ms, k=3 ~11–15 ms/round → expected **1.05–1.35× (realistic 1.1–1.3×)**; GDN checkpoints ~264–330 MiB + QSA pool ~5–8 MiB; needs batched verify + 41st-layer engine and acceptance verification. DFlash2 (~0.8 GB external) **memory fits** (~0.29 GiB device + 0.24 GiB host tables; ~0.8–0.9 GiB with rollback vs ~1.37 GiB headroom) — MTP first, DFlash2 conditional on MTP acceptance/priority.'),
    ('`cargo test --release --workspace` (round 125: engine 60 passed + 14 ignored, gguf 10, model 3, serve 15, tokenizer 4).',
     '`cargo test --release --workspace` (round 126: engine **61 passed + 19 ignored**, gguf 10, model 3, serve 30, tokenizer 7; 111 passed total).'),
    ('[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md), [126](../../tools/ref/round126_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ qwen3.md
rw('docs/MODELS/qwen3.md', [
    ('request fields include `model`, `messages`/`prompt`, sampling fields, `stop`, `stream`, `chat_template_kwargs.enable_thinking`, non-streaming `logprobs`/`top_logprobs`, and `response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no tools/`json_schema`/streaming-logprobs/auth.',
     'request fields include `model`, `messages`/`prompt`, sampling fields, `stop`, `stream`, `chat_template_kwargs.enable_thinking`, non-streaming `logprobs`/`top_logprobs`, `response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), and `tools`/`tool_choice` (round 126: pass-through to the GGUF template, non-streaming `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no `json_schema`/streaming tool-call deltas/streaming-logprobs/auth.'),
    ('7. **Serve limitations:** single-flight, one model per process, no tools/`json_schema`/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs` and `json_object` constrained decoding are supported; `/v1/models` lists siblings though only one is served; `model` is ignored.',
     '7. **Serve limitations:** single-flight, one model per process, no `json_schema`/streaming tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding and non-streaming `tools` (Qwen3 JSON `<tool_call>` form) are supported; Qwen3-0.6B live weather tool + tool-result round trip validated round 126; `/v1/models` lists siblings though only one is served; `model` is ignored.'),
])

# ------------------------------------------------------------------ femto.md
rw('docs/MODELS/femto.md', [
    ('| Backend | **CPU reference only**: `FemtoCpu` f32 token-by-token forward with threaded matvecs (`Runner::FemtoCpu`); no Vulkan PTQ1_0/MoE kernels, no expert cache |',
     '| Backend | **CPU reference engine** (`FemtoCpu` f32 token-by-token with threaded matvecs; `Runner::FemtoCpu`); standalone **Vulkan PTQ1_0 GEMV + 32-wide FWHT** kernels validated on gfx1032 (round 126, not wired); no expert cache/serve yet |'),
    ('- **Tests.** `cargo test --release --workspace` (round 114: engine **60 passed + 13 ignored**, gguf 10, model 3, serve 6, tokenizer 4). New femto tests: 6 `femto_cpu` (clip, depth mix, SiTU, MoE select, plain+dynamic shortconv, RMSNorm), 7 `femto_prism` (FWHT vs explicit Sylvester 2..256, self-inverse 2..1024, symmetry/orthogonality, block layout/sign widths, fold round-trip `(W D H)(H D x) == W x` for 32/256/1024, inverse embedding, weight validation); gguf adds 4 PTQ1_0 tests; model adds the `inkling2_loop` metadata/prism/slot-mapping test.',
     '- **Tests.** `cargo test --release --workspace` (round 126: engine **61 passed + 19 ignored**, gguf 10, model 3, serve 30, tokenizer 7). Femto: 6 `femto_cpu`, 7 `femto_prism`, 4 gguf PTQ1_0, model `inkling2_loop`; round-126 `femto_gpu` adds 1 regular + 4 ignored GPU tests (PTQ1_0 GEMV + FWHT vs CPU).'),
    ('- **Port plan (our own shaders, validate on gfx1032):** (1) Vulkan PTQ1_0 GEMV pair — PTQ1_0 is 86.6 % of tensor bytes (5.35 GB) and a token reads ~669 MB at 48 visits; integer-dot support/perf on gfx1032 is unmeasured; (2) **32-wide FWHT** (or generic shared-memory FWHT for 32/256/1024) — `ffn_down_exps` has block 32 and no existing backend covers width 32; (3) golden blocks vs `femto_cpu` + fold round-trip; then MoE cache/state.',
     '- **Port plan (our own shaders, validate on gfx1032):** (1) Vulkan PTQ1_0 GEMV pair — PTQ1_0 is 86.6 % of tensor bytes (5.35 GB) and a token reads ~669 MB at 48 visits; integer-dot support/perf on gfx1032 is unmeasured; (2) **32-wide FWHT** (or generic shared-memory FWHT for 32/256/1024) — `ffn_down_exps` has block 32 and no existing backend covers width 32; (3) golden blocks vs `femto_cpu` + fold round-trip; then MoE cache/state.\n- **Round-126 first slice (done, standalone):** `shaders/ptq1_0_gemv.comp` (one wave32/WG per output row, lane owns blocks `lane, lane+32, …`; per-element trit map `q=(u8)(byte*3^n)`, `(q*3)>>8`, `(xi-1)*d`; `vec4` x; `w_word_off` for expert slices), `shaders/fwht32.comp` (subgroup shuffle XOR, `H(Dx)`/`D(Hz)` with 1/sqrt(32)), `shaders/fwht_block.comp` (generic 32/256/1024 cross-check), `femto_gpu.rs` module (`FemtoGpu` owns Vulkan + 3 pipelines; not wired to `FemtoCpu`/server). **Validation:** synthetic GEMV bit-exact with integer/f16 x, random x max_abs ≤5.34e-5; real `femto-mini-1.0_26B.gguf` tensor bytes (layers 0/6/17/23, experts 7/3/0/127, gate_up 2304×2304 blocks 256 and down 1152×2304 blocks 32): GPU fold+GEMV vs CPU fold+dequant+dot worst max_abs **3.099e-6**, rel 1.534e-6; FWHT forward/inverse **bit-exact** vs `HadamardFold` for (32..3072, block 32/256/1024); no layout mismatch found. **Bench (gfx1032):** PTQ1_0 batched gate_up 2304×2304 **0.0262–0.0266 ms** (44–45 GB/s), down 1152×2304 0.0246 ms, 2048×2048 0.0231 ms; chained fold→GEMV gate_up **0.0335 ms/expert**, down 0.0264 ms/expert; FWHT 0.24–0.28 µs/dispatch batched (submit/fence ~60–90 µs per call dominates tiny kernels). Implies Phase 2 must batch per visit; PTQ1_0 expert work ≈ 23 ms/token if resident; `ffn_down` only 9/32 lanes active.'),
    ('- **CPU reference only**: no Vulkan PTQ1_0/MoE kernels, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work.',
     '- **CPU reference engine only**: standalone Vulkan PTQ1_0 GEMV + FWHT kernels exist/validate (round 126) but the forward is **not wired**; still no GPU attention/norms/shortconv/loop/router/SiTU/head, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work.'),
    ('- **Prism**: `crates/inferdna2-engine/src/femto_prism.rs` — Sylvester/Walsh–Hadamard + FWHT, `HadamardFold` (`transform` = `H(D x)`, `inverse` = `D(H z)`), per-weight block/sign lookup, `validate_prism_weights`; 7 tests.',
     '- **Prism**: `crates/inferdna2-engine/src/femto_prism.rs` — Sylvester/Walsh–Hadamard + FWHT, `HadamardFold` (`transform` = `H(D x)`, `inverse` = `D(H z)`), per-weight block/sign lookup, `validate_prism_weights`; 7 tests.\n- **Phase-2 GPU slice (round 126)**: `crates/inferdna2-engine/src/femto_gpu.rs` (`FemtoGpu` standalone: PTQ1_0 GEMV + FWHT kernels, real-weight + synthetic validation, bench; 1 regular + 4 ignored tests); shaders `ptq1_0_gemv.comp`, `fwht32.comp`, `fwht_block.comp`.'),
    ('[round112_femto.md](../../tools/ref/round112_femto.md) (commands, validation, file table);',
     '[round112_femto.md](../../tools/ref/round112_femto.md) (commands, validation, file table); [round126_handoff.md](../../tools/ref/round126_handoff.md) (phase-2 PTQ1_0+FWHT slice);'),
])
print('round 126 docs part 1 updated')
