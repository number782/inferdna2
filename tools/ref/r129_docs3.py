def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ STATUS
rw('docs/STATUS.md', [
    ('`response_format: json_object` constrained decoding (round 123), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls`/tool round-trips + buffered streaming `delta.tool_calls` (rounds 126/127), `logit_bias` (round 127), sampling, `usage.cached_tokens`, stop strings/ids |',
     '`response_format: json_object` constrained decoding (round 123), `json_schema` subset (round 129), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls` (prose around calls kept as `content` since round 129) + tool round-trips + buffered streaming `delta.tool_calls` (rounds 126/127), `logit_bias` (round 127), sampling, `usage.cached_tokens`, stop strings/ids |'),
    ('''  - Tests now engine **61+19 ignored**, gguf 10, model 3, **serve 37**,
    tokenizer 7 (**118 passed total**); release rebuilt.

Full round index:''',
     '''  - Tests now engine **61+19 ignored**, gguf 10, model 3, **serve 37**,
    tokenizer 7 (**118 passed total**); release rebuilt.
- **129 — batch primitive, json_schema subset, Qwen4 tools live, prefetch held-out:**
  - **Batched Qwen4 prefill (primitive only, no e2e path):** `batch_gemm` +
    shape-aware `batch_project` (`BatchGemm` Q4_K/IQ/mHC-up/shared, Q5_K n32;
    `PackedGemv` mHC-down/BF16/F32) validated vs per-row GEMV on real weights
    (max_abs ≤1.31e-5, rel ≤3.75e-6). Fair m=16 dense cases: packed 16×GEMV
    9.40 ms → hybrid **6.92 ms (1.36×; pure GEMM 10.15 ms 0.93×)**; qkv 2.19×,
    wq 2.10×, wo 1.50×, mHC-up 1.50×. **Not wired:** layer-major batch still
    blocked by per-token `record_moe_gpu` fixed buffers/host syncs (~480/chunk),
    per-row QSA (~160 syncs/chunk) and unbatched mHC/PLE; dense-only ~2.3 ms/tok
    (~9 %) would be eaten by syncs. No `INF_QWEN4_BATCH`; old path unchanged.
    Report `tools/ref/qwen4_batch_prefill_r129.md`.
  - **`json_schema` subset constrained decoding:** order-preserving schema
    compiler/NFA for objects (declaration-order properties, `required`,
    `additionalProperties`), nested objects/arrays (`items`, `minItems`/
    `maxItems`), string/number/integer/boolean/null, scalar `enum`; unsupported
    keywords 400; no trailing whitespace in schema mode; streaming chat+
    completions; tools/logprobs/stop 400; greedy spec 500 `--spec off`;
    non-greedy spec works. Live Qwen3-0.6B: `{"capital": "Paris", "country":
    "France", "population": 67000000}` (order/types), nested+array+enum+optional,
    completions+stream finish stop; 20 bad-schema 400s; `json_object`/text
    regressions pass. Limits: fixed order, canonical keys/enums, no
    `format`/`pattern`/numeric/length; `json_grammar` 26 tests, serve 54 total.
  - **Qwen4 tools live + prose:** parser now keeps non-whitespace prose around
    `<tool_call>` blocks as `content` (pure markup still null; stream emits
    prose content delta then tool deltas). Live Qwen4-35B: content `"I'll check
    the weather in Paris for you right away."` + `get_weather` `{"city":
    "Paris"}` finish `tool_calls` (192 prompt/37 gen); tool-result follow-up
    `"The weather in Paris is currently 15°C with cloudy conditions."` (192/53
    cached); stream 4 events (role, prose, tool_call, finish)`; no-tools
    `"The capital of France is **Paris**."`.
  - **Prefetch held-out (kills r127 positive):** production 64-slot still
    failed alloc (65/64/63 slots; WDDM 5.4–6.0 GiB), so 5×160-decode traces at
    52/51 slots (r127 p1–p3 + new civics/palindrome). Held-out calibration:
    xlayer_all/N8 within-trace admits 5.43/tok at 41.7% prec (2.27 correct/tok)
    → **−0.245 ms/tok** (p1 +0.11, p2 −0.94, p3 −0.21, p4b −0.07, p5b −0.12);
    LOPO admits 0 (cross-prompt useful precision 16.3%). Token/bigram lead:
    pooled +0.19/+0.14 ms/tok, one trace +0.50, but LOPO 0 and eviction negative
    (token −0.18, bigram −0.21). **TUNE / do not wire**; r127 +0.09–0.18 was
    LOO optimism. Report `prefetch_replay.md` §12.
  - Tests: engine **61+20 ignored** (new ignored `batch_gemm_bench`), gguf 10,
    model 3, **serve 54**, tokenizer 7 → **135 passed / 20 ignored**.

Full round index:'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round128_handoff.md`; details for\n114–128: `tools/ref/round114_handoff.md` … `round128_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round129_handoff.md`; details for\n114–129: `tools/ref/round114_handoff.md` … `round129_handoff.md`; research:'),
    ('30.2 ms. **Batched prefill B=16\n   is the top perf item** (assessment: target 12–20 s for 2058; dense types\n   covered except BF16; grouped IQ MoE is main gap); `qsa_attend_rows` **default\n   on r128** (−2.4/−4.0/−4.8 % prefill at 2058/4096/8000, identical); `qsa_select`\n   radix done r124/125; MTP first (blk.40 30',
     '   **Batched prefill B=16 is the top perf item** (assessment target 12–20 s\n   for 2058); r129 landed the dense projection primitive (`batch_project`\n   1.36× fair m=16 hybrid, validated) but **no e2e path**: next is grouped MoE\n   + batched mHC/QSA (or async per-row MoE with per-row buffers); `qsa_attend_rows`\n   **default on r128** (−2.4/−4.0/−4.8 % prefill at 2058/4096/8000, identical);\n   `qsa_select` radix done r124/125; MTP first (blk.40 30'),
    ('3. **Qwen4 serving usability:** tools/function-calling **done r126**, **buffered\n   streaming tool deltas + `logit_bias` done r127**; JSON-object mode + FSM\n   fuzz done r123/126; remaining: `json_schema`/tool-call grammar, incremental\n   (non-buffered) tool deltas, `tool_choice` enforcement, token-id history,\n   GDN snapshot cost.',
     '3. **Qwen4 serving usability:** tools **done r126**, buffered streaming deltas\n   + `logit_bias` r127, **json_schema subset + Qwen4 live tool calls + prose\n   around `<tool_call>` done r129**; JSON-object/FSM fuzz r123/126; remaining:\n   general JSON Schema features (order/format/pattern/etc.), incremental\n   (non-buffered) tool deltas, `tool_choice` enforcement, token-id history,\n   GDN snapshot cost.'),
    ('   Qwen4 prefill: headless/split-K/rows(default on)/4k–32k e2e done, next batched\n   prefill + MTP verify; Magnitude prefetch offline replay **done round 126 → TUNE/do\n   not wire yet** (41% useful precision; need longer traces/better predictors;\n   round-127 reduced-cache 160-decode traces gave +0.09–0.18 ms/tok at full\n   contention — sign flip but still below go/no-go; TUNE stands);',
     '   Qwen4 prefill: headless/split-K/rows(default on)/4k–32k e2e done, r129 dense\n   batch primitive (1.36× fair, not wired), next grouped MoE/QSA/mHC batching +\n   MTP verify; Magnitude prefetch **held-out round 129 disproves r127 positive\n   (xlayer_all −0.245 ms/tok within-trace, LOPO admits 0; token/bigram +0.19/\n   +0.14 but eviction negative) → TUNE / do not wire**; hot-set/cache tuning\n   first;'),
])

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  SSE `delta.tool_calls`, round 127; 400 json_object+tools); `logit_bias`\n  added round 127; remaining: `json_schema`, incremental tool-call deltas,\n  `tool_choice` enforcement, token-id history; keep single-flight contract\n  documented.',
     '  SSE `delta.tool_calls`, round 127; 400 json_object+tools); `logit_bias`\n  added round 127; **`json_schema` subset done round 129** (order-preserving\n  object/array/type/enum compiler+NFA; unsupported keywords 400; streaming;\n  live Qwen3; prose around `<tool_call>` kept as content, Qwen4 live tool call\n  verified); remaining: general JSON Schema features (order/format/pattern/\n  numeric/length/etc.), incremental tool-call deltas, `tool_choice`\n  enforcement, token-id history; keep single-flight contract documented.'),
    ('2. **Qwen4 prefill / long-context:** rows default on (r128), 4k–32k e2e done;',
     '2. **Qwen4 prefill / long-context:** rows default on (r128), 4k–32k e2e done;\n   r129 `batch_project` dense primitive validated (hybrid 1.36× fair m=16;\n   `qsa_attend_rows` default); next grouped MoE + batched mHC/QSA/mHC or async\n   per-row MoE before `INF_QWEN4_BATCH`;'),
])

# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('batch B=16 target 12–20 s; MTP blk.40 30 tensors/464 MiB; DFlash2 memory\n   fits, MTP first). Strix',
     'batch B=16 target 12–20 s; r129 dense `batch_project` primitive 1.36× fair\n   m=16, e2e blocked on MoE/QSA/mHC batching; MTP blk.40 30 tensors/464 MiB;\n   DFlash2 memory fits, MTP first). Strix'),
    ('FSM fuzz. *Round 128:* rows default on + quiet 4k/8k/16k/32k e2e. *Next:*\n   batched Qwen4 prefill B=16 on\n   the existing 16-token GEMMs (only BF16 GEMM is missing) + grouped\n   token-expert loads (2058-token estimate ~12–20 s); row multi-head QSA now default on\n   (long/verify rows still per-head); tools/JSON-schema + incremental tool deltas.',
     'FSM fuzz. *Round 128:* rows default on + quiet 4k/8k/16k/32k e2e. *Round 129:*\n   `batch_project` dense primitive (1.36× fair m=16, not wired; MoE/QSA syncs\n   block e2e); `json_schema` subset + Qwen4 live tools/prose; prefetch held-out\n   kills r127 positive (xlayer_all −0.245 ms/tok, LOPO 0; token/bigram +0.19/\n   +0.14, eviction negative) → TUNE. *Next:* grouped MoE + batched QSA/mHC\n   (or async per-row MoE) for `INF_QWEN4_BATCH`; MTP verify; incremental tool\n   deltas + general schema features.'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–128 | `round113_handoff.md` … `round128_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment, buffered streaming tool-call deltas, `logit_bias`, rows default on + quiet 4k/8k/16k/32k e2e |',
     '| 113–129 | `round113_handoff.md` … `round129_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select`, end-to-end radix validation + Qwen4 JSON retest, 8k e2e, row-oriented QSA, tools/function calling, JSON grammar fuzz, prefetch replay, femto PTQ1_0+FWHT, batch/MTP/DFlash2 assessment, buffered streaming tool-call deltas, `logit_bias`, rows default on + quiet 4k/8k/16k/32k e2e, batch_project primitive, json_schema subset, Qwen4 live tools/prose, held-out prefetch replay |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 129' not in s:
    s = s.rstrip() + '''

## Round 129 — batch primitive, json_schema subset, Qwen4 live tools, prefetch held-out

- **Batched Qwen4 prefill — primitive only, e2e not wired:** `qwen4_gpu.rs`
  gained `batch_gemm` + shape-aware `batch_project` (`BatchGemm` for Q4_K/IQ/
  mHC-up/shared; Q5_K forced n32; `PackedGemv` for mHC-down `[8192→260]`/BF16/
  F32) with 16-row host-visible scratch (1.31 MiB); ignored
  `batch_gemm_bench`. Real-weight correctness vs per-row GEMV: max_abs ≤1.31e-5,
  rel ≤3.75e-6. Fair m=16 dense cases (16 packed GEMVs in 2 submits vs hybrid
  in one): **9.40 → 6.92 ms (1.36×; pure batch GEMM 10.15 ms 0.93×)**; qkv
  2.19×, wq 2.10×, wo 1.50× (n32), mHC-up 1.50×, ssm_out ~1.0×. **No
  `INF_QWEN4_BATCH` path**: layer-major wiring blocked by per-token
  `record_moe_gpu` fixed buffers/host syncs (~480/chunk), per-row QSA
  (~160 syncs/chunk), unbatched mHC/PLE; dense-only ~2.3 ms/tok (~9 %) would be
  eaten by syncs. Report `tools/ref/qwen4_batch_prefill_r129.md`.
- **`json_schema` subset constrained decoding (`json-schema`):** order-preserving
  schema compiler + NFA in `json_grammar.rs` (object `properties` in declaration
  order, `required`, boolean `additionalProperties`; nested objects/arrays with
  single `items` + `minItems`/`maxItems`; string/number/integer/boolean/null;
  scalar `enum`; `required` absent = all required; canonical keys/enums; no
  trailing whitespace in schema mode). 400 unsupported keywords/wrappers and
  tools/logprobs/stop combos; greedy `--spec` 500 `--spec off`; non-greedy spec
  works. Tests: `json_grammar` 26 (8 new), serve 54; live Qwen3-0.6B:
  `{"capital": "Paris", "country": "France", "population": 67000000}`, nested
  array+enum+optional object, enum number, optional skip, completions + stream
  finish stop, 20 bad-schema 400s, `json_object`/text regressions.
- **Qwen4 tools live + prose around `<tool_call>`:** parser keeps non-whitespace
  prose around tool blocks as `content` (pure markup null; malformed falls back;
  buffered stream emits prose content delta then tool deltas). Live Qwen4-35B:
  content `"I'll check the weather in Paris for you right away."` + tool_calls
  `get_weather` `{"city":"Paris"}` finish `tool_calls` (192 prompt/37 gen);
  tool-result follow-up `"The weather in Paris is currently 15°C with cloudy
  conditions."` (192/53 cached); stream 4 events; no-tools `"The capital of
  France is **Paris**."`. +3 server tests; Qwen3 tool regressions pass.
- **Prefetch held-out replay (`prefetch-r129`):** production 64-slot alloc still
  failed (65/64/63; WDDM 5.4–6.0 GiB), so five 160-decode traces at 52/51
  slots/layer (r127 p1–p3 + new p4b civics, p5b palindrome). Script rewritten
  with within-trace train/test + LOPO (self-test passes). Held-out: xlayer_all/
  N8 within-trace admits 5.43/tok at 41.7% precision (2.27 correct/tok) →
  **−0.245 ms/tok** (p1 +0.11, p2 −0.94, p3 −0.21, p4b −0.07, p5b −0.12); LOPO
  admits 0 (cross-prompt useful precision 16.3%). Token/bigram are the only
  positive lead (pooled +0.19/+0.14 ms/tok; p4b bigram +0.50) but LOPO 0 and
  eviction turns them negative (token −0.18, bigram −0.21). **TUNE / do not
  wire**; r127 +0.09–0.18 was LOO-calibration optimism. Report
  `prefetch_replay.md` §12.
- **Tests/build:** `cargo test --release --workspace` green — engine **61
  passed + 20 ignored**, gguf 10, model 3, **serve 54**, tokenizer 7 (**135
  passed / 20 ignored**); release rebuilt. Logs `tools/ref/r129_tests.txt`,
  `r129_build.txt`; live logs under `scan_work/r129_*`.
- **Docs/files:** qwen4_gpu.rs/qwen4_cpu.rs (batch primitive), json_grammar.rs/
  server.rs/session.rs (schema + prose), prefetch_replay.{py,md}; README,
  STATUS, OPERATIONS, ARCHITECTURE, qwen3, qwen4, PLAN, PRIOR_ART, ROUNDS,
  tools README, `tools/ref/qwen4_batch_prefill_r129.md`,
  `round129_handoff.md`.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–128',
                  '# Round index — rounds 1–112 + follow-ups 113–129', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 129 docs part 3 updated')
