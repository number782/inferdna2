# Round 129 handoff — batch prefill primitive, json_schema subset, Qwen4 live tools, held-out prefetch

Follow-up to round 128 (`859bb79`). Three parallel workstreams plus lead
validation. Headline: **Qwen4 live tool calling now works** (prose before
`<tool_call>`), **`json_schema` subset landed**, **prefetch held-out calibration
kills the r127 positive**, and **batch prefill landed only as a validated dense
primitive — no e2e path yet** (honest partial; blocker quantified).

## 1. Batched Qwen4 prefill — primitive only, e2e not wired (`batch-prefill`)

Report: [qwen4_batch_prefill_r129.md](qwen4_batch_prefill_r129.md) (tracked copy
of `scan_work/r129_batch_prefill_report.md`); logs
`scan_work/r129_batch_*`, `r129_engine_tests.txt`, `r129_release_build.txt`.

Landed in `crates/inferdna2-engine/src/qwen4_gpu.rs` (+`qwen4_cpu.rs` test-only
`gpu_ref`):
- 16-row host-visible `batch_x`/`batch_o` scratch (1.31 MiB), `BATCH_M=16`;
  `pub fn batch_gemm(kind, &MatRef, x, m)` (`C[m,out] = X[m,in] @ W^T`, one
  existing `dispatch_gemm`); ignored bench
  `qwen4_gpu::batch_gemm_bench::qwen4_batch_gemm_bench`.
- Shape-aware `pub fn batch_project` + `BatchProjectPolicy::{BatchGemm,
  PackedGemv}`: `BatchGemm` Q4_K/IQ/mHC-up/shared; **Q5_K forced n32**
  (`gemm_q5k`); `PackedGemv` (8 rows/submit via X/O slots + `run_jobs`) for
  mHC-down `[8192→260]` Q8_0 and BF16/F32 (beta_alpha, QSA wk/wv/idx_q/idx_k).
  Covers all dense/shared projections including BF16/F32.
- Correctness vs per-row GEMVs on real Qwen4 weights: **max_abs ≤1.31e-5,
  max_rel ≤3.75e-6**; bench passes. Engine tests: 61 passed + 20 ignored
  (+1 ignored bench), 0 failed.

Fair m=16 dense projections (16 row-GEMVs packed in 2 submits vs one batch):

| strategy | total | vs packed 16×GEMV |
|---|---:|---:|
| 16×GEMV packed (2 submits) | 9.40 ms | 1.00× |
| pure `batch_gemm` | 10.15 ms | 0.93× |
| **hybrid `batch_project`** | **6.92 ms** | **1.36×** |

Per-case hybrid: qkv_gate 1184→542 µs (2.19×), wq 1535→730 µs (2.10×), wo
896→597 µs (1.50× n32), mHC-up 366→244 µs (1.50×), ssm_out 661→659 µs (~1.0×),
mHC-down kept packed GEMV (~450–520 µs).

**Why no e2e path / no `INF_QWEN4_BATCH`:** layer-major batch is blocked by
non-batched inner ops, not projections:
- Routed MoE (`record_moe_gpu`) is per-token with fixed `router_dev`/
  `mhc_mix_dev`/`moe_out_dev` buffers; per-row fallback would need host
  write+sync+readback per token/layer (~480 syncs/chunk; est. 3–6 ms/token).
- QSA `prep/select/attend` is per-row; per-row fallback ~160 syncs/chunk (est.
  1.5–3 ms/token).
- mHC/PLE row batching not written.
Dense-only hybrid saves ~2.3 ms/token (~9 %, 2058 ≈47–48 s at zero overhead),
which those syncs would eat. Old token path/defaults/state untouched. Next:
grouped MoE + batched mHC/QSA (or async per-row MoE with per-row buffers) before
wiring; `batch_project` + policy are ready to plug in.

## 2. `json_schema` subset constrained decoding (`json-schema`)

Files: `crates/inferdna2-serve/src/json_grammar.rs` (+~3000 lines: raw
order-preserving JSON reader, schema compiler, NFA byte machine,
`SchemaConstraint`/`Constraint`/`ResponseFormat`; 8 new tests; total 26),
`session.rs` (`GenParams.json_schema`; baseline mask; spec/logprobs/stop
validation labels), `server.rs` (parse/build/validation; 1 new test).
`json_object`/text paths and existing FSM/tests untouched.

Supported subset:
- Root or nested `object`/`array`/`string`/`number`/`integer`/`boolean`/`null`.
- object: `properties` (ALWAYS emitted in schema declaration order, read from
  raw body), `required`, boolean `additionalProperties` (extras never emitted);
  `required` absent => all declared props mandatory (documented deviation);
  optional props may be skipped in order via NFA epsilon closure.
- array: single `items`, `minItems`/`maxItems` (unbounded if absent).
- string: JSON strings (raw bytes ≥0x20, standard escapes); number: full JSON
  number grammar; integer: `-?(0|[1-9]\d*)`; boolean/null; `enum`: non-empty
  scalar list (string/number/bool/null, canonical JSON bytes; escape-equivalent
  keys/enums rejected); `title`/`description` ignored.
- Wrapper: `schema` required; `name` str?, `strict` bool? (same enforced
  behavior), `description` str?; other wrapper fields 400.
- Schema mode: leading whitespace between tokens OK; **no trailing whitespace**
  after completed root (only EOS/EOT; fixes completions looping `\n \n...`).
- 400 for unsupported keywords (`oneOf/anyOf/allOf/not/$ref/$defs/pattern/
  format/minimum/maximum/minLength/maxLength/minProperties/maxProperties/
  uniqueItems/const/nullable/...`, tuple items, schema-valued
  additionalProperties, enum combined with object/array, nesting >32, missing
  type, etc.), missing/invalid wrapper, tools/logprobs/stop combos. Greedy
  `--spec`+schema => 500 `--spec off` error (same as json_object); non-greedy
  `--spec prompt` works.

Tests/live: `json_grammar` 26, serve 54 total; workspace 135 passed/20 ignored.
Live Qwen3-0.6B (`r129_schema_live2.log`, ~50 checks, ALL PASSED):
`{"capital": "Paris", "country": "France", "population": 67000000}` (order +
types), declaration order `country,capital,population`, nested array + enum +
optional object, enum+number `{"sentiment":"positive","confidence":1}`, optional
skip, completions non-stream + SSE stream finish stop, 20 bad-schema/wrapper
400s, `json_object`/text regressions.
Limits: fixed declaration order only; canonical keys/enums; no `format`/
`pattern`/numeric/length/uniqueItems; array without `items` rejected; same
value-layer gaps as `json_object` (raw UTF-8/surrogates/f64 overflow).

## 3. Qwen4 tools live + prose around `<tool_call>` (`json-schema` follow-up + lead)

- `server.rs`: new `ParsedToolCalls { calls, content }` + `parse_tool_response`;
  text outside `<tool_call>` blocks preserved as `content` (trimmed pieces
  joined `\n`; whitespace-only => None; pure markup => None; raw markup never in
  content; malformed block/no parsable block => plain fallback). Non-stream:
  `content: prose|null` + `tool_calls` + `finish_reason:"tool_calls"`. Buffered
  stream: role chunk, one prose content delta if any, tool_calls deltas, finish
  + usage, `[DONE]`. +3 server tests; updated 3 old prose-rejection tests;
  Qwen3 streaming tool regression passes (`r129_tools_stream_retest.log`).
- **Live Qwen4-35B-A3B** (`scan_work/r129_qwen4_tools_live.py`,
  `r129_q4tools_run3.log`, ALL ASSERTIONS PASSED):
  - non-stream weather: `content: "I'll check the weather in Paris for you right
    away."`, `tool_calls:[{get_weather, arguments:"{\"city\":\"Paris\"}"}]`,
    finish `tool_calls`, 192 prompt / 37 gen (6.16 s prompt, 1.22 s gen);
  - tool-result follow-up: `"The weather in Paris is currently 15°C with cloudy
    conditions."` (192 cached / 53 new, 14 gen);
  - buffered `stream:true`+tools: 4 events — role, prose content delta,
    tool_calls delta, finish(`tool_calls`)+usage; no markup anywhere;
  - no-tools: `"The capital of France is **Paris**."`.
  Qwen4 prepends a sentence before the XML call (unlike Qwen3 pure JSON); the
  prose fix makes this a valid tool response instead of plain fallback.

## 4. Prefetch held-out replay — r127 positive was LOO optimism (`prefetch-r129`)

Report: `tools/ref/prefetch_replay.md` §12 + top Round-129 verdict; script
`prefetch_replay.py` (~1600 lines rewritten; self-test passes). Verified R-policy
against r126 script on held-out halves: 76,800 transitions, 0 raw-top8 / 0
R-useful mismatches.

Production 64-slot trace still blocked: two attempts (`--expert-cache-mib 5600`)
failed at 65/64/63 slots then `vkAllocateMemory(11408B)`; WDDM budget 5.4–6.0
GiB vs r126 6.32 GiB. Fallback: 5 traces × 160 decode (800 tok) at 52/51 slots:
r127 p1–p3 + new p4b civics (92.1% hit, 19.44 miss/tok, 41.5 ms) and p5b
palindrome (84.8%, 45.34, 38.7 ms).

Held-out (calibration on train only; pooled step 40.84 ms, t_copy 0.2725):
- **Within-trace** (train prompt+first 80 decode, test last 80): xlayer_all/N8 R
  admits 5.43/tok at 41.7% calibrated precision (2.27 correct, 3.17 wrong) →
  **−0.245 ms/tok** (p1 +0.112, p2 −0.940, p3 −0.208, p4b −0.068, p5b −0.123).
  xlayer_all F admits 0. xlayer_all R raw useful precision 32.2%, recall 11.1%.
- Token R: 6.73 adm, 55.1% prec, 3.71 correct, **+0.187 ms/tok**; bigram R 7.49,
  53.4%, +0.140; combined_cal R +0.037; temporal/hot 0.
- **LOPO** (5 folds, 800 test tok): xlayer_all R 39.39 cand/tok, useful precision
  **16.3%** (folds 15.6/24.1/14.6/8.5/21.8), gate admits **0**; token 16.3%/0;
  bigram 18.2%/0; temporal 0.04 at 41.4% (−0.002).
- Why r127 flipped: first-half xlayer_all precision 43–61% vs second-half
  25–41%; LOO calibration over-admitted late tokens. r127 +0.09–0.18 was LOO.
- Sensitivity: 1× eviction (w=2·t_copy) turns token −0.178, bigram −0.207;
  xlayer 0; zero contention xlayer +4.49/token +2.00/bigram +1.93; p4b bigram
  +0.504 only outlier full-contention cell.
- **Verdict: TUNE / do not wire** (fails ≥0.55 held-out precision, ≥2 correct/
  tok, ≥+0.5 ms/tok incl eviction pooled/LOPO/eviction). Token/bigram + online
  calibration is the only lead; hot-set/cache tuning first (5 fewer misses/tok =
  1.36 ms/tok). Do not wire on r126/r127 LOO numbers.

## Tests / build / docs

- `cargo test --release --workspace`: exit 0 — engine **61 passed + 20 ignored**,
  gguf 10, model 3, **serve 54**, tokenizer 7 → **135 passed / 20 ignored**;
  `cargo build --release` green. Logs `tools/ref/r129_tests.txt`,
  `tools/ref/r129_build.txt`.
- Docs: README, STATUS (milestone 129 + next steps), OPERATIONS
  (json_schema/tools prose/not-implemented), ARCHITECTURE, qwen3, qwen4 (batch
  primitive + tests count), PLAN (P2/P3/P7), PRIOR_ART, ROUNDS (Round 129),
  tools/ref README, `tools/ref/qwen4_batch_prefill_r129.md`, this handoff.
- No unrelated processes killed; GPU runs under `gpu_lock.py`/own lock, only own
  server/runner children terminated; no lock left held.

## Next

1. **Batched Qwen4 prefill B=16:** implement grouped MoE + batched mHC/QSA (or
   async per-row `record_moe_gpu` with per-row buffers) then wire
   `INF_QWEN4_BATCH` using `batch_project`; target 35–42 s dense-only / 12–20 s
   with grouped MoE; validate greedy ids vs token path before default.
2. **Serving:** general JSON Schema features if needed (order? format/pattern/
   numeric/length), incremental tool-call deltas, `tool_choice` enforcement,
   token-id history; keep streaming-tools limits documented.
3. **Prefetch:** hot-set/cache tuning first; optional token/bigram + online
   calibration on production 64-slot traces when VRAM allows; do not wire.
4. **Femto engine wiring; Muse GPU verify; MTP verify.**
