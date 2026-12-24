def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('  `vkAllocateMemory`; retries that fall back to CPU/host QSA are not valid\n  measurements).\n- SSE (`stream: true`):',
     '  `vkAllocateMemory`; retries that fall back to CPU/host QSA are not valid\n  measurements). Round-126 differential fuzz (9 tests, ~4.4M exhaustive cases +\n  random/mutation/chunking) found no FSM bug; three **value-layer gaps** are\n  intentional syntax-only behaviour: raw non-UTF-8 bytes in strings (partial\n  UTF-8 tokens), unpaired `\\uXXXX` surrogates, and f64-overflowing numbers.\n- **Tools / function calling (round 126):** chat accepts OpenAI `tools`\n  (array of `{"type":"function","function":{"name":…,"parameters":{…}}}`) and\n  `tool_choice` (`"auto"`/`"none"`/`"required"` or `{"type":"function",\n  "function":{"name":…}}`), passed to the GGUF Jinja template (`tools` var);\n  messages may carry assistant `tool_calls` (with `content:null`/absent) and\n  `role:"tool"` (`tool_call_id`, optional `name`, string or text-parts content).\n  Non-streaming responses with tools parse model output in both forms:\n  JSON `<tool_call>{"name":…,"arguments":{…}}</tool_call>` (Qwen3) and XML\n  `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`\n  (Qwen4/Qwen3.5 template) into `choices[0].message = {"role":"assistant",\n  "content":null,"tool_calls":[{"id":"call_<hex>","type":"function",\n  "function":{"name":…,"arguments":"<json string>"}}]}` with\n  `finish_reason:"tool_calls"`; text outside/malformed markup falls back to\n  plain content. **400:** `stream:true`+tools, `json_object`+tools (unless\n  `tool_choice:"none"`), invalid tools/tool_choice, `required`/named choice\n  without tools. Live Qwen3-0.6B: weather question → `get_weather`/Paris\n  `tool_calls`; tool-result follow-up → `"The weather in Paris is cloudy with a\n  temperature of 15°C."`; `tool_choice:"none"` plain; no-tools unchanged.\n  **Limits:** no streaming tool-call deltas; `required`/named tool_choice not\n  enforced; emitted names not validated; no `json_schema`; a template failure\n  with tools errors (500) instead of falling back.\n- SSE (`stream: true`):'),
    ('- **Not implemented:** tools/function-calling API (`tools`/`tool_calls`),\n  `response_format: json_schema` / arbitrary grammar / tool-call grammar,\n  streaming logprobs, multi-user auth/rate limiting. `json_object` object mode\n  is supported since round 123 (see above).',
     '- **Not implemented:** `response_format: json_schema` / arbitrary grammar /\n  tool-call grammar, streaming tool-call deltas, `tool_choice` enforcement,\n  streaming logprobs, multi-user auth/rate limiting. `json_object` object mode\n  (round 123) and non-streaming `tools`/`tool_calls` (round 126) are supported\n  (see above).'),
    ('both `" The capital"` (final runs full GPU QSA; transient alloc fallbacks\ndiscarded).',
     'both `" The capital"` (final runs full GPU QSA; transient alloc fallbacks\ndiscarded). Round-126 8000-token prompt (ctx 8192, radix on): prefill 299.2 s\n(26.7 tok/s), decode 32.9 ms/step, output `" The capital"`; 16k/32k not run\n(scaling implies ~15 / ~45–50 min per run).'),
    ('round-125\n  4096-token prompt A/B: prefill 113.68→110.36 s, decode 34.8→31.3 ms, output\n  identical; 2058: 52.77→52.56 s).',
     'round-125\n  4096-token prompt A/B: prefill 113.68→110.36 s, decode 34.8→31.3 ms, output\n  identical; 2058: 52.77→52.56 s). `INF_QWEN4_QSA_ROWS=1` enables the round-126\n  row-oriented 8-heads/KV attention (default off; q8, `n_sel>=256`;\n  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto 8/12). Note: `qsa_gpu_bench`\n  module now has 3 ignored tests; run a single bench with `--test-threads=1`\n  (or an exact filter) to avoid timing contention.'),
    ('`INF_MOE_GROUP_N64`, `INF_MOE_DECODE_OV`, `INF_MOE_PROF=1`,\n  `INF_MOE_PROF_ATTN`, `INF_MOE_PROF_DECODE`, `INF_GEMM64`, `INF_GEMV_R4`.',
     '`INF_MOE_GROUP_N64`, `INF_MOE_DECODE_OV`, `INF_MOE_PROF=1`,\n  `INF_MOE_PROF_ATTN`, `INF_MOE_PROF_DECODE`, `INF_GEMM64`, `INF_GEMV_R4`.\n  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes\n  (experts/hit/resident; round 126; default off, behavior unchanged).'),
])

# ------------------------------------------------------------------ ARCHITECTURE.md
rw('docs/ARCHITECTURE.md', [
    ('  `json_grammar.rs` byte FSM +\n  per-state allowed-token cache masks logits before sampling; EOS/EOT only after\n  the root object closes; streaming supported; no `json_schema`/tools); SSE',
     '  `json_grammar.rs` byte FSM +\n  per-state allowed-token cache masks logits before sampling; EOS/EOT only after\n  the root object closes; streaming supported); OpenAI `tools`/`tool_choice`\n  pass-through to the GGUF template, tool-message history, and non-streaming\n  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; no `json_schema`/streaming deltas); SSE'),
    ('  `Connection: close` per response; 400/404 JSON errors. v1 limits: single loaded model\n  (no hot-swap), no keep-alive/chunked encoding, no client-disconnect cancellation\n  (a dropped client\'s worker still finishes its token loop), `n=1`, no tools or\n  `json_schema`/arbitrary grammar (only `json_object`/`text`).',
     '  `Connection: close` per response; 400/404 JSON errors. v1 limits: single loaded model\n  (no hot-swap), no keep-alive/chunked encoding, no client-disconnect cancellation\n  (a dropped client\'s worker still finishes its token loop), `n=1`, no `json_schema`/\n  arbitrary grammar (only `json_object`/`text`), no streaming tool-call deltas.'),
])

# Insert MoE route-trace / femto_gpu / qwen4 rows notes in source map-ish sections.
s = open('docs/ARCHITECTURE.md', encoding='utf-8').read()
if 'INF_MOE_ROUTE_TRACE' not in s:
    anchor = '- `INF_MOE_OVERLAP`'
    if anchor in s:
        s = s.replace(anchor, '- `INF_MOE_ROUTE_TRACE=<path>` writes JSONL expert routes per (token, layer) for offline prefetch replay (round 126; default off).\n' + anchor, 1)
    else:
        s = s.replace('## ', '## ', 1)  # no-op; appended below
    open('docs/ARCHITECTURE.md', 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('### P1 — femto-mini phase 2 (biggest new capability)\nPhase 1 landed a validated CPU reference (round 112). Next:',
     '### P1 — femto-mini phase 2 (biggest new capability)\nPhase 1 landed a validated CPU reference (round 112). **Round 126 first slice:**\nstandalone Vulkan PTQ1_0 GEMV + 32-wide/generic FWHT (`femto_gpu.rs`, 3\nshaders) validated on gfx1032 with real femto weights (GEMV max_abs 3.1e-6;\nFWHT bit-exact; batched gate_up 0.0335 ms/expert, down 0.0264 ms/expert). Next:'),
    ('- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`\n  done round 121** (chat + completions, raw-logit log-softmax, rejects\n  stream/spec combinations); **`response_format: json_object` constrained\n  decoding done round 123** (byte FSM + per-state allowed-token mask; streaming;\n  syntax-only; rejects `json_schema`, logprobs/stop combos, spec); remaining:\n  tools/function-calling messages pass-through, `json_schema`/tool-call\n  grammar, token-id history; keep single-flight contract documented.',
     '- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`\n  done round 121**; **`response_format: json_object` constrained decoding\n  done round 123** (byte FSM + per-state allowed-token mask; streaming;\n  syntax-only; round-126 differential fuzz: 9 tests/~4.4M cases, no FSM bug,\n  3 documented value-layer gaps); **tools/function-calling pass-through done\n  round 126** (non-streaming `tools`/`tool_choice`, Qwen3 JSON + Qwen4 XML\n  `<tool_call>` parsing, tool-result round-trip; 400 stream+tools/json_object+\n  tools); remaining: `json_schema`, streaming tool-call deltas, `tool_choice`\n  enforcement, token-id history; keep single-flight contract documented.'),
    ('3. **Magnitude prefetch/auto-tune/KV flex** (P2): verified economic gate',
     '3. **Magnitude prefetch/auto-tune/KV flex** (P2): **round 126 offline replay\n   done** (`INF_MOE_ROUTE_TRACE`, Qwen3-30B 52-token trace, replay on resident\n   filtering + LOO calibration + economic gate): verdict **TUNE / do not wire\n   now** — cross-layer top-8 useful precision 41%, realized −0.15 ms/tok vs\n   11.18 ms/tok oracle bound; precision on non-resident experts is the blocker\n   (see [prefetch_replay.md](../tools/ref/prefetch_replay.md)). Next: longer\n   multi-prompt traces, token/bigram/span predictors, cache/hot-set tuning.\n   Original notes: verified economic gate'),
])

# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('   `n_pool >= 512`; **round-125 e2e:** 4096-token prompt prefill 113.68→\n   110.36 s (−2.9 %), decode 34.8→31.3 ms, output identical; 2058\n   52.77→52.56 s, identical. Strix "QSA',
     '   `n_pool >= 512`; **round-125 e2e:** 4096-token prompt prefill 113.68→\n   110.36 s (−2.9 %), decode 34.8→31.3 ms, output identical; 2058\n   52.77→52.56 s, identical. **Round 126:** 8000-token prompt ctx 8192 =\n   299.2 s prefill / 32.9 ms decode / `" The capital"` (16k/32k unrun; ~15 /\n   ~45–50 min est.); own row-oriented 8-heads/KV kernel `qsa_attend_rows`\n   validated (≤5.2e-7) and bench 1.28–1.30× split4 attention dispatch at\n   2040/2050 cells (default off); batched-prefill + MTP/DFlash2 assessment\n   written ([qwen4_batch_mtp_assessment.md](../tools/ref/qwen4_batch_mtp_assessment.md):\n   batch B=16 target 12–20 s; MTP blk.40 30 tensors/464 MiB; DFlash2 memory\n   fits, MTP first). Strix "QSA'),
    ('   prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output). *Next:* batched Qwen4 prefill B=8..32 on',
     '   prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output). *Also round\n   126:* 8k prompt e2e 299.2 s; `qsa_attend_rows` bench; batched/MTP/DFlash2\n   assessment; prefetch replay verdict TUNE; femto PTQ1_0+FWHT slice; tools +\n   FSM fuzz. *Next:* batched Qwen4 prefill B=16 on'),
])

# femto prior-art block: append round-126 status near "PrismML fork has Vulkan" or item 5
s = open('docs/PRIOR_ART.md', encoding='utf-8').read()
if 'round 126 first slice' not in s:
    old = '5. **femto phase 2** (P1): PrismML Vulkan PTQ1_0 shader pair exists'
    if old in s:
        s = s.replace(old, '5. **femto phase 2** (P1): **round 126 first slice done** — own Vulkan\n   PTQ1_0 GEMV + 32-wide/generic FWHT validated on real femto weights (GEMV\n   max_abs 3.1e-6, FWHT bit-exact; cf. `femto_gpu.rs`); remaining = engine\n   wiring/cache/other ops. PrismML Vulkan PTQ1_0 shader pair exists', 1)
        open('docs/PRIOR_ART.md', 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–125 | `round113_handoff.md` … `round125_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest |',
     '| 113–126 | `round113_handoff.md` … `round126_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 126' not in s:
    s = s.rstrip() + '''

## Round 126 — four-lane sprint (long context / Qwen4 / serving / P7)

- **L1 long-context radix:** 8000-token prompt (ctx 8192, repeated 8-id fixture,
  greedy, 2-gen) radix on, full GPU QSA: **prefill 299.2 s (26.7 tok/s), decode
  32.9 ms/step**, output `" The capital"`. 4096→8000 scaling 110→299 s implies
  ~15 min (16k) / ~45–50 min (32k) per run, so 16k/32k e2e were **not** run;
  32k selection remains ~3.3 ms/layer bench. 2058/4096 results from r125 stand.
- **L2 Qwen4 attention + assessment:** `qsa_attend_rows.comp` +
  `qsa_attend_rows_merge.comp`: grid [2 KV groups, splits], WG256 = 8 wave32
  subgroups (one per query head of the GQA group), stages split's q8 K/V rows in
  32-cell chunks (18 KB LDS), online softmax in registers, same partial layout;
  default **off** (`INF_QWEN4_QSA_ROWS=1`, splits auto 8/<1500 / 12/≥1500 or
  `INF_QWEN4_QSA_ROWS_SPLITS=2..32`, `n_sel>=256`, q8). Validated vs 16-WG/split4
  at pos 1000/2040/2100 (maxdiff ≤5.2e-7/≤1.8e-7). Attention-dispatch-only bench
  with device-local K/V (incl. ~62 µs submit/fence): pos 1000 16-WG 298.8 /
  split4 163.8 / rows s8 **146.6 µs**; pos 2040 525.8 / 253.1 / rows s12
  **198.1 µs** (1.28× split4, 2.65× 16-WG); pos 2100 sparse 531.9 / 262.4 /
  rows s14 **201.4 µs** (1.30×/2.64×); kernel-work est. ~136 vs ~191 µs at
  2040. No full-model e2e A/B yet (integration compile/review + kernel bench
  only). `qwen4_batch_mtp_assessment.md`: prefill still GEMV/token; all dense
  types have `gemm_*` except BF16 (~68 MiB); GDN kernels already accept count=m;
  main gap grouped IQ MoE for Qwen4's expert types; B=16 natural; target 2058
  **12–20 s** (20–30 s conservative), 2–3 weeks. MTP `blk.40` = **30 tensors /
  464.24 MiB** (Q4_K routed experts 432 MiB; `nextn_predict_layers=1`, loader
  excludes it); draft ~3.5–5 ms/k=3 11–15 ms → expected **1.05–1.35× (realistic
  1.1–1.3×)**; needs batched verify + 41st-layer engine/acceptance. DFlash2
  **fits memory** (~0.8–0.9 GiB with rollback vs ~1.37 GiB headroom) — MTP
  first, DFlash2 conditional (0.8 GB external, 5-layer Q8 drafter; acceptance
  unmeasured). Recommendation: batched B=16 → verify/rollback → MTP → DFlash2.
- **L3 serving:** OpenAI `tools` / `tool_choice` pass-through + tool message
  history rendering + non-streaming tool-call parsing: Qwen3 JSON
  `<tool_call>{"name":…,"arguments":{…}}</tool_call>` and Qwen4/Qwen3.5 XML
  `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`
  both parsed to `message.tool_calls` + `content:null` + `finish_reason:
  "tool_calls"`; malformed/extra text falls back to plain content.
  Live Qwen3-0.6B Q4: weather → `get_weather` Paris tool_call; tool-result
  follow-up → `"The weather in Paris is cloudy with a temperature of 15°C."`;
  `tool_choice:none` plain; no-tools unchanged; stream+tools and
  json_object+tools 400; invalid tool defs/choices 400; logprobs+tools 200.
  Limits: no streaming tool deltas, `required`/named choice not enforced,
  emitted names not validated, no `json_schema`. JSON grammar fuzz: 9 new
  tests, exhaustive length ≤5 structural (2.61M), value fragments (1.43M),
  131k unicode escapes, random 40k, 300 generated objects prefix/chunking,
  3.6k mutations, 5k random streams — **no FSM bug**; three documented
  value-layer gaps (raw non-UTF-8 strings, unpaired `\\uXXXX`, f64 overflow).
- **L4 P7:** Magnitude prefetch offline replay: `INF_MOE_ROUTE_TRACE=<path>`
  JSONL (experts/hit/resident per token×layer; default off, trace-off vs on
  byte-identical ids/text/hits); Qwen3-30B trace 52 tokens ×48 layers (29
  prefill+23 decode), 19,968 decisions, 86.5% hit, 42.35 misses/tok decode,
  75.9 MiB/tok; replay with resident filtering + LOO quantile calibration:
  cross-layer top-8 useful precision 41.0% (5.6% of misses, 2.39 correct +
  3.43 wrong/tok), temporal 66.7% but 0.39 pred/tok (all at first decode token),
  hot 15.5%; default gate (p*≥0.5) realized **−0.15 ms/tok** (oracle all-miss
  upper bound 11.18 ms/tok); half/zero-contention sensitivity +0.20/+0.65
  ms/tok → **TUNE / do not wire yet**; need longer traces + better
  non-resident predictors/cache tuning. Femto phase-2 slice: `ptq1_0_gemv.comp`
  (type-143 block 28 B, map/scale, `w_word_off` expert slices), `fwht32.comp`,
  `fwht_block.comp`, `femto_gpu.rs`; real femto weights: GPU fold+GEMV max_abs
  3.099e-6/rel 1.534e-6 vs CPU, FWHT bit-exact; bench ptq1_0 batched gate_up
  0.0262–0.0266 ms (44–45 GB/s), down 0.0246 ms, chained fold→GEMV 0.0335/
  0.0264 ms/expert, FWHT 0.24–0.28 µs batched; engine wiring/cache/other ops
  remain.
- **Tests:** `cargo test --release --workspace` green: engine **61 passed + 19
  ignored**, gguf 10, kernels 0, model 3, **serve 30**, **tokenizer 7**, total
  **111 passed / 19 ignored**; release rebuilt. Docs: qwen4/femto/qwen3/
  OPERATIONS/ARCHITECTURE/PLAN/PRIOR_ART/STATUS/README/ROUNDS/tools README/
  handoff + reports `qwen4_batch_mtp_assessment.md`, `prefetch_replay.{py,md}`;
  links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–125',
                  '# Round index — rounds 1–112 + follow-ups 113–126', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 126 docs part 2 updated')
