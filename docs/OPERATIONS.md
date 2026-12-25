# Operations: build, CLI, server, environment

This is the practical reference for building and operating inferdna2. For
model-specific architecture/numbers see [MODELS/](MODELS/); for current
status see [STATUS.md](STATUS.md). `inferdna2 --help` is authoritative for the
exact flag list.

## Build and prerequisites

- Windows 10/11 + AMD Adrenalin (Vulkan 1.4), Rust stable (edition 2024),
  `ash` raw Vulkan bindings, no Vulkan SDK required.
- GLSL compiler: vendored `tools/glslang/bin/glslang.exe` (or set
  `INF_GLSLANG` / put `glslang`/`glslangValidator`/`glslc` on `PATH`). The
  build script compiles every `shaders/*.comp` to SPIR-V (`--target-env
  vulkan1.3`); an invalid shader fails `cargo build`.
- `cargo build --release` → `target\release\inferdna2.exe`. Tests:
  `cargo test --release --workspace`. `inferdna2-qwen35-ref.exe` is a CPU
  reference tool for the Qwen35 hybrid math; `m0` runs hardware microbenchmarks.

## Model paths used on the dev machine

| Model | Path |
|---|---|
| Qwen3-0.6B | `models\Qwen3-0.6B-Q4_K_M.gguf` (0.37 GB), `models\Qwen3-0.6B-IQ3_XXS.gguf` |
| Qwen3-30B-A3B | `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GB; profile `models\Qwen3-30B-A3B-IQ3_XXS.gguf.profile.json` auto-loads), `models\Qwen3-30B-A3B-Q4_K_M.gguf` (17.28 GB) |
| ERNIE-4.5-21B-A3B | `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (not currently on disk) |
| Qwen35-4B | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf`; `S:\qwen4\Ornith-1.5-9B-uncensored.Q4_K_M.gguf` |
| Qwen35-MoE 35B-A3B | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` |
| Muse-Glimmer-1.5-30B | `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`; draft `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; vision `S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf` |
| Qwen4-35B-A3B | `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (pass the first shard; shard 2 resolves automatically) |
| femto-mini-1.0_26B | `S:\qwen4\femto-mini-1.0_26B.gguf`; vision `S:\qwen4\mmproj-femto-mini-1.0_26B-Q8_0.gguf` (not wired yet) |

Other GGUFs under `S:\qwen4` (e.g. `deepseek2`, `gemma4`, `llama`, `lfm3`,
`minicpm5_moe`, `laguna`, `nemochonk`, older ternary files) are **not
supported** — see [STATUS.md](STATUS.md#models).

## Commands

| Command | Purpose |
|---|---|
| `inferdna2 info` | Device, queues, features, memory heaps, subgroup info |
| `inferdna2 m0` | Hardware microbenchmarks (PCIe, sync, ALU) |
| `inferdna2 gguf <model.gguf>` | GGUF/split-set metadata + tensor inventory |
| `inferdna2 q4 <model.gguf>` | qwen4exp plan: config, mHC/PLE/QSA/MoE roles, quant gaps |
| `inferdna2 flow <model.gguf>` | feature → capability → reusable module flow + gaps (round 114: Qwen4/Qwen35-MoE/Muse/femto-aware; `generic`/`partial`/`missing` rows are listed under gaps; wiring diagnostic, not a speed report) |
| `inferdna2 tok <model.gguf> <text…>` | Tokenizer round-trip/piece dump (`--chat`, `--think`) |
| `inferdna2 run <model.gguf> [opts]` | One-shot generation (`--raw`, `--max-new`, `--prompt`, `--prompt-ids`, `--ids-file`, `--dump-logits`, `--token-ids`) |
| `inferdna2 chat <model.gguf> [opts]` | Interactive multi-turn chat, streams tokens; `/exit /quit /clear /think` |
| `inferdna2 bench <model.gguf> [opts]` | Prefill/decode benchmark table (`--runs`, `--json`, `--prompt`, `--max-new`, spec stats) |
| `inferdna2 calibrate <model.gguf> [opts]` | MoE routing histogram → `<model>.profile.json` (`--out`, `--prompts-file`, `--max-new`) |
| `inferdna2 serve <model.gguf> [opts]` | OpenAI-compatible HTTP server (`--host`, `--port`, `--model-id`, `--max-tokens`, `--think`, `--quiet`, `--mmproj`) |

### Quick examples

```powershell
# Qwen3 / Qwen3-MoE
.\target\release\inferdna2.exe run models\Qwen3-0.6B-Q4_K_M.gguf --prompt "What is 2+2?" --max-new 32
.\target\release\inferdna2.exe run models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 16 --token-ids
.\target\release\inferdna2.exe chat models\Qwen3-30B-A3B-Q4_K_M.gguf --think --max-new 256
.\target\release\inferdna2.exe bench models\Qwen3-30B-A3B-IQ3_XXS.gguf --runs 1 --max-new 8 --json
.\target\release\inferdna2.exe calibrate models\Qwen3-30B-A3B-Q4_K_M.gguf --max-new 8

# Qwen35 / Qwen35-MoE
.\target\release\inferdna2.exe run S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf --prompt "The capital of France is" --raw --max-new 8
.\target\release\inferdna2.exe run S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 8 --ctx 4096

# Muse (CPU + Vulkan offload; DFlash2; vision)
.\target\release\inferdna2.exe run S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 8
.\target\release\inferdna2.exe run <muse> --prompt "The capital of France is" --max-new 32 --spec draft --draft S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-k 14
.\target\release\inferdna2.exe run <muse> --prompt "Describe this image." --mmproj S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf --image shot.png --max-new 64

# Qwen4 (GPU path; default q8 QSA history; f16 near-lossless; host references)
.\target\release\inferdna2.exe run S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --prompt "The capital of France is" --raw --max-new 8 --token-ids --dump-logits
$env:INF_QWEN4_QSA_KV='f16'; .\target\release\inferdna2.exe run <qwen4> --prompt "The capital of France is" --raw --max-new 8
$env:INF_SNAP_DEBUG='1'; .\target\release\inferdna2.exe serve <qwen4> --ctx 4096 --port 8080
$env:INF_QWEN4_HOST_QSA='1'; .\target\release\inferdna2.exe run <qwen4> --prompt "…" --raw --max-new 8   # reference attention

# femto-mini (CPU reference; slow)
.\target\release\inferdna2.exe gguf S:\qwen4\femto-mini-1.0_26B.gguf
.\target\release\inferdna2.exe tok  S:\qwen4\femto-mini-1.0_26B.gguf "The capital of France is"
.\target\release\inferdna2.exe run  S:\qwen4\femto-mini-1.0_26B.gguf --raw --prompt "The capital of France is" --max-new 8 --token-ids
```

### Common model flags

- `--ctx <n>` — KV/context length (default 16384 MoE/Qwen4, 4096 dense/Muse;
  Qwen4 GPU QSA supports up to 32768, above → host QSA fallback).
- `--kv <q8|f16|q4>` — KV format (default q8; q4 for 128K Qwen3 path).
- `--chunk <n>` / `--moe-chunk <n>` — dense / grouped MoE prefill chunk sizes
  (defaults 128 / 512; 0 = token-by-token for MoE).
- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget
  (**default 6144 since round 132**; auto-capped to fit; qwen35moe uses
  `INF_Q35MOE_CACHE_MB`, default 4096). **Round-130 tuning (Qwen3-30B
  IQ3_XXS):** 6144 MiB fits 69–70 slots/layer (vs 65 at 5632) and gives
  36.2→34.8 ms/step at 24-gen (40.9→36.0 misses/tok) and 31.3→30.4 ms/step at
  128-gen (18.9→14.6 misses/tok), identical greedy ids; exact slot count
  depends on the live budget (68–69 under r132's co-tenant load). **Round-132
  default validation:** CLI and serve defaults flipped to 6144. IQ3_XXS:
  68–69 slots (2–3 failed allocs at 71/70/69), 36.0–37.4 misses/tok, upload
  2333–2425 MB (vs 2671 at 5632), ids identical. **Q4_K_M** (`models\Qwen3-30B-A3B-Q4_K_M.gguf`,
  2.92 MiB/slot, 16.35 GiB pageable arena): 6144 auto-caps to **41 slots**
  (43 requested, 2 failed; vs 40 at 5632), 46.7 misses/tok (−6.7 %), upload
  6452 MB (−4.5 %), ids identical; it runs cleanly. Q4 decode timings are
  IO/page-cache-confounded (142–146 ms/step fast window vs 646–813 when the
  arena pages out; expected ~142–150 at 41 slots vs ~145–152 at 40); Q4
  one-shot wall is dominated by the 39–145 s arena preload from S:. Load time
  is ~0.4–0.9 s higher and very short runs can be net slower in wall time;
  sustained decode/serve reuse benefits. Protect/preload/prefill-scoring
  changes gave no gain (protect `slots/8` optimal; full preload best).
  `INF_MOE_CACHE_FIT=1` raises the request to the current budget fit
  (≤ one slot/expert) automatically — **stays opt-in, default off** (6144
  reaches the same slots with fewer failed allocs; ~0.8 s extra; leaves
  little free VRAM); `INF_MOE_CACHE_FIT=0/off/false/no` disables. Keep the
  near-tie caveat for long runs: slot layouts change prefill accumulation
  order; 24-gen IDs matched across 5632/6144/fit on both models (and 18/18
  r130 runs), the r130 flip was one near-tie at token 102 of a 128-gen IQ3
  run in a non-default config.
- `--yarn-factor`, `--yarn-orig-max`, `--yarn-beta-fast/slow`, `--yarn-mscale`,
  `--yarn-low/high/attn-factor`, `--no-yarn` — YaRN RoPE scaling (auto when
  `--ctx` > native; dense/Qwen3/Qwen35 only).
- `--profile <path>` — MoE expert profile JSON (auto `<model>.profile.json`;
  `""` disables).
- `--cpu-share <n>` — CPU-compute n threads of missed MoE experts (Q4_K/Q6_K;
  default off).
- `--spec <off|prompt|draft|auto|mtp>`, `--draft <gguf>`, `--spec-k <n>`,
  `--spec-ngram <n>` — speculative decoding; see [STATUS.md](STATUS.md).
- `--ngl <n>` — Muse layer offload count (default 31 + GPU head; 0 CPU-only).
- `--mmproj`, `--image`, `--image-max-tokens` — Muse vision (`run`/`chat`;
  requires chat template, i.e. no `--raw`).
- Sampling: `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`,
  `--presence-penalty`, `--frequency-penalty`, `--seed`, `--stop`, `--stop-id`.
- Qwen4 has no extra CLI flag for its K/V format; use `INF_QWEN4_QSA_KV=f16`.

## Serving

`inferdna2 serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--model-id id]
[--max-tokens 256] [--ctx N] [--mmproj <clip.gguf>] [--spec …] [--draft …]
[--think] [--quiet]`

Endpoints:

- `GET /health` → `{"status":"ok","model":"<id>","backend":"inferdna2"}`
- `GET /v1/models` → loaded model `id`; **also lists sibling GGUFs in the same
  directory** (including shards/mmproj) even though only the loaded model is
  served; the request `model` field is echoed but not used for routing.
- `GET /slots` (round 119) → JSON snapshot/prefix view: `object:"list"`, `model`,
  `data` (one entry per retained snapshot: `id`, `pos`, `tokens`, `bytes`,
  `kind` = `prefill`/`end`/`boundary`, `last_used`), pool limits
  (`snapshot_entries`, `snapshot_bytes`, `snapshot_budget_bytes`,
  `snapshot_budget_mib`, `snapshot_max`), `cached_prefix_tokens` (live KV
  length), and counters (`requests_total`, `generated_tokens_total`,
  `queue_depth`, `errors_total`).
- `GET /metrics` (round 119) → Prometheus text (`text/plain; version=0.0.4`):
  `inferdna2_up`, `_uptime_seconds`, `_requests_total`, `_errors_total`,
  `_prompt_tokens_total`, `_cached_prompt_tokens_total`,
  `_generated_tokens_total`, `_queue_depth`, `_cached_prefix_tokens`,
  `_snapshot_entries`, `_snapshot_bytes`, `_snapshot_budget_bytes`,
  `_snapshot_max`, and `_last_{prompt_tokens,cached_prompt_tokens,prefill_ms,
  decode_ms}`. Counters update after each queued job finishes; `/slots` and
  `/metrics` never wait on the generation worker — they read the last
  published state even while a job is running.
- `POST /v1/chat/completions` — `messages` (OpenAI roles; Muse `image_url`
  content parts when `--mmproj`), `max_tokens`, sampling fields, `stop`,
  `stop_token_ids`, `stream`, `enable_thinking` / `chat_template_kwargs`,
  `response_format` (`{"type":"json_object"}`, `{"type":"json_schema",...}` or `{"type":"text"}`; see below), `tools`/`tool_choice`, `logit_bias` and `n` (below).
- `POST /v1/completions` — `prompt`, same sampling/stop/stream fields; also
  accepts `response_format` and `n`.
- **Constrained JSON object (round 123):** `response_format: {"type":
  "json_object"}` (or `{"type":"text"}` = normal) makes the server decode by a
  byte-level JSON grammar (`json_grammar.rs`): each step only vocabulary tokens
  whose raw bytes keep the output a valid prefix of some JSON **object** are
  allowed; all other logits are masked to `-∞` before sampling. The root must
  be an object (`{}`), nested objects/arrays/strings/numbers/booleans/null and
  escapes are supported; EOS/EOT are allowed only after the root object closes
  (trailing whitespace is fine). Streaming works (SSE deltas assemble the JSON
  text). Works on chat and completions; BPE tokenizers only (SPM rejected),
  `--spec off` required. Rejected with **400**: unknown `response_format.type`;
  `logprobs` + `json_object`; `stop`/`stop_token_ids` + `json_object`
  (`json_schema` is supported for a subset; see round-129 bullet below). It validates JSON **syntax only** (no schema/keys), and hitting
  `max_tokens` before the root closes yields truncated (invalid) JSON with
  `finish_reason: "length"`. Allowed-token sets are cached per distinct parser
  state; raw token bytes are cached per process after the first JSON request.
  Live Qwen3-0.6B Q4 (0.13–0.35 s/request): `{"name": "Alice", "age": 25,
  "city": "New York"}`; `{\n  "capital": "Paris"\n}`; nested array + numbers
  (`count/ratio/ok/nothing`); Japanese `"greeting": "こんにちは"`; streaming
  `{"answer": "4", "confidence": 0.95}`; 400s for json_schema/yaml/
  json+logprobs/json+stop; plain chat unchanged. Qwen4 live retested round 125
  on the full GPU path (248,320 vocab): `{"capital": "Paris", "country":
  "France"}` (2.19 s), `{"city": "東京", "country": "日本", "greeting":
  "こんにちは"}` (1.80 s), nested `items` of 3 `{name, price}` objects (3.94 s)
  — all valid JSON, finish `stop` (the round-123 attempt had hit transient
  `vkAllocateMemory`; retries that fall back to CPU/host QSA are not valid
  measurements). Round-126 differential fuzz (9 tests, ~4.4M exhaustive cases +
  random/mutation/chunking) found no FSM bug; three **value-layer gaps** are
  intentional syntax-only behaviour: raw non-UTF-8 bytes in strings (partial
  UTF-8 tokens), unpaired `\uXXXX` surrogates, and f64-overflowing numbers.
- **Schema-constrained JSON (round 129; extended round 132):** `response_format: {"type":
  "json_schema","json_schema":{"name":str?,"schema":{...},"strict":bool?}}`
  decodes only bytes allowed by a schema-compiled NFA over JSON (same token
  mask loop as `json_object`; streaming chat+completions). Supported subset:
  root/nested `object` or `array`/`string`/`number`/`integer`/`boolean`/`null`;
  object `properties` (ALWAYS emitted in schema declaration order),
  `required`, boolean `additionalProperties` (extras never emitted); array
  single `items`, `minItems`/`maxItems` (unbounded if absent); scalar `enum`
  and **`const`** (round 132; scalar only, canonical JSON bytes; `const`+`enum`
  intersects; escape-equivalents rejected); **`minLength`/`maxLength`**
  (round 132; Unicode code points, raw UTF-8 / simple escapes / `\uXXXX` /
  valid surrogate pair each 1; strict UTF-8 + no lone surrogates); **exact
  decimal numeric bounds** `minimum`/`maximum`/`exclusiveMinimum`/
  `exclusiveMaximum` (round 132; draft-07 numeric and draft-04 boolean form;
  tightest wins; `integer` bounds normalized to inclusive integer endpoints;
  no f64; >2^53 and long fractions exact) on `number`/`integer`;
  **`minProperties`/`maxProperties`** (round 132; emitted property count,
  declaration order respected); `title`/`description` ignored. `required`
  absent => all declared props are mandatory (documented deviation); optional
  props under `required` may be skipped in order. Token-mask prefix pruning is
  exact for the supported number syntax (e.g. `-` dead for min≥1, `2` dead for
  [1000,1999], `101e-1` alive for [0,100]). Rejected **400** (clear
  `response_format.json_schema.schema:` message): `oneOf`/`anyOf`/`allOf`/
  `not`/`$ref`/`$defs`/`format`/`pattern`/`multipleOf`/`uniqueItems`/
  `nullable`/tuple items/schema-valued `additionalProperties`/unknown
  keywords; `const` object/array or `const`+other constraints; `enum`+
  constraints; missing `type`; array without `items`; nesting >32;
  unsatisfiable bounds / `minLength>maxLength` / property-count conflicts;
  missing/null/invalid wrapper. Note behavior change: `{"type":"integer",
  "enum":[1.0]}` / `const: 1.0` now 400 (r129 emitted `1.0` under integer).
  Also 400: `tools`+json_schema, `logprobs`+json_schema, `stop`/`stop_token_ids`+
  json_schema; greedy `--spec`+schema => 500 `--spec off` error (same
  convention as `json_object`; non-greedy `--spec prompt` works). No trailing
  whitespace after the completed root in schema mode (EOS/EOT only); leading
  whitespace between tokens allowed. Live Qwen3-0.6B Q4 (r129 + r132): r132
  79 checks, 77 ok (9/10 generation requests `finish_reason:"stop"`, every
  constraint verified incl. streaming; const+int `{"status":"ok","code":200}`;
  unicode const `{"label":"café","n":1}`; int bounds
  `{"population":1234567,"rank":1}`; number bounds
  `{"score":1,"temperature":-10}`; min/max props
  `{"name":"Lena","age":28,"city":"New York"}`; const+enum
  `{"answer":"yes","confidence":0.75}`; exclusive `{"digit":1,"ratio":0.5}`;
  exact-2 props `{"a":12,"b":3456789}`; SSE 18 chunks
  `{"color":"green","count":2}`; 16/16 malformed/unsupported 400s). The 2
  "failed" checks were one prompt where the model emitted 130 spaces until
  `max_tokens` (`finish_reason:"length"`, no JSON) — not a constraint
  violation; leading whitespace before root is allowed by the r129 grammar
  and can eat budget. Limits: fixed declaration order, canonical keys/enums/
  const, no `format`/`pattern`/`multipleOf`/`uniqueItems`; same value-layer
  gaps as `json_object` (raw UTF-8/surrogates/f64 overflow not validated).
- **Assistant token-id history (round 131; round-132 positive demo):** chat requests remember exact
  generated content token ids keyed by assistant text (`INF_TOKEN_HISTORY`
  cap, default 64; `0` disables; `INF_TOKEN_HISTORY_DEBUG=1` logs
  `[history] sanitize/record` lines + whether `ids == re-encode`). On the next
  request, matching plain assistant history before the last user message is
  replaced by unique PUA sentinels (`U+E000 DSHTOK{nonce}_{k} U+E001`), the
  template is rendered with sentinels, and the recorded ids are spliced back
  via `Tokenizer::encode_with_overrides`. Enabled only for `qwen3*`, `qwen35*`,
  `qwen4exp`, `ernie4_5-moe` (Muse escapes content, Inkling format differs →
  disabled). Only plain chat (`!tools`, `!think`, `n==1`, no images, no stop
  strings) is recorded; think-tag/tool_calls/images/whitespace-edge/after-last-
  user messages are never rewritten; sentinels are verified absent from all
  message fields. **Live 2-turn tests (Qwen4/Qwen3-0.6B):** debug confirms
  `record ids == re-encode` and `sanitize overrides=1`, but `cached_tokens`
  delta was **0** (Qwen4 43→43, Qwen3 21→21): the tested generations were
  canonical (6/6 sampled outputs too), so re-tokenized content already matched
  the previous KV. The mechanism only helps when generated ids differ from
  re-tokenizing the text; the unit test with differing ids shows the exact
  recorded ids spliced contiguously. **Round-132 non-canonical demo (Qwen4):**
  turn 1 `logit_bias {"284":25}` (`"is"` token)×24 at temp 0.6 seed 1 gives
  content `"is"×24` — generated ids 24, canonical re-encode 12
  (`record ids=24 reencode=12 equal=false`). Turn 2 with that assistant
  content: ON prompt 81 / cached **59** / new 22 vs OFF prompt 69 / cached
  **36** / new 33 — **+23 cached tokens**, identical turn-1 and turn-2 output
  (`The capital of Italy is Rome.`). Qwen3 non-think does not benefit
  (`cached=21` ON/OFF even with `overrides=1`) because its generation prompt
  has the think scaffold that history rendering omits; Qwen4 effort-off is the
  beneficiary. Canonical generations remain delta 0. Details
  [token_history_r132.md](../tools/ref/token_history_r132.md).
- **`n` choices (round 130):** non-streaming chat and completions accept
  `n` in `1..=8` (default 1) and return `choices` with `index` `0..n-1`, each
  with its own `message`/`text`, `logprobs` and `finish_reason`. Choices are
  generated sequentially from the same prompt (prefix cache is reused);
  `temperature > 0` seeds choices `seed`, `seed+1`, …; `temperature 0` yields
  identical choices. Tools/JSON-constrained modes/`logit_bias` apply per choice.
  `usage` counts `prompt_tokens` once, sums `completion_tokens` across choices,
  and reports `prompt_tokens_details.cached_tokens` from the first choice.
  `n>1` with `stream:true` returns **400** (non-streaming only); invalid `n`
  (0, >8, non-integer) returns 400. Live Qwen3-0.6B: chat n=2 (indices 0/1;
  temp 0.8 seed 42; usage 21 prompt + 2 completion), chat n=2+logprobs (per-
  choice logprobs), completions n=2, n=1 unchanged, stream+n/invalid n 400.
- **Logit bias (round 127):** chat and completions accept `logit_bias`: a JSON
  object mapping token-id strings to additive biases in `-100..100` (e.g.
  `{"59604": -100}`). Entries are added to the raw logits before logprobs /
  JSON-constraint masking / sampling; unknown token ids are ignored; invalid
  keys (non-u32), non-numeric values or out-of-range values return **400**.
  Works with streaming, `json_object`, `tools` and non-streaming `logprobs`;
  rejected when speculative decoding is active (500; use `--spec off`). Live
  Qwen3-0.6B: baseline `"The capital of France is **Paris**"`; banning both
  `"Paris"` (59604) and `" Paris"` (12095) -> `"The capital of France is
  **Borde"`; boosting 59604 +100 -> `"ParisParisParis..."`; completions ban ->
  `"...? A) Rome B) Rome"`; stream+ban and logprobs+ban (`logprobs` count 8)
  consistent; bad shapes/values 400.
- **Tools / function calling (round 126, streaming round 127):** chat accepts OpenAI `tools`
  (array of `{"type":"function","function":{"name":…,"parameters":{…}}}`) and
  `tool_choice` (`"auto"`/`"none"`/`"required"` or `{"type":"function",
  "function":{"name":…}}`), passed to the GGUF Jinja template (`tools` var);
  messages may carry assistant `tool_calls` (with `content:null`/absent) and
  `role:"tool"` (`tool_call_id`, optional `name`, string or text-parts content).
  Responses with tools parse model output in both forms:
  JSON `<tool_call>{"name":…,"arguments":{…}}</tool_call>` (Qwen3) and XML
  `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`
  (Qwen4/Qwen3.5 template) into `choices[0].message = {"role":"assistant",
  "content":prose_or_null,"tool_calls":[{"id":"call_<hex>","type":"function",
  "function":{"name":…,"arguments":"<json string>"}}]}` with
  `finish_reason:"tool_calls"`. **Round 129 prose:** non-whitespace text
  outside `<tool_call>` blocks is preserved as `content` (trimmed pieces joined
  with `
`; pure markup => `content:null`; never raw markup in content);
  malformed block/no parsable block falls back to plain content. Qwen4 emits
  leading prose (`"I'll check the weather in Paris for you right away."`) before
  its XML call; live Qwen4 now returns `tool_calls` `get_weather`/`{"city":"Paris"}` + that prose; tool-result follow-up -> `"The weather in Paris is
  currently 15°C with cloudy conditions."` (192/53 prompt cached); buffered
  stream = role + prose content delta + `delta.tool_calls` + finish; no-tools
  chat `"The capital of France is **Paris**."`. **Streaming with tools (round 131, true incremental):** `stream:true` +
  active tools is no longer buffered. Prose outside `<tool_call>` streams as
  `delta.content` chunks as generated (only a suffix that could be a partial
  `<tool_call>`/`</think>` + trailing whitespace is held; markup never leaks);
  leading ` thinking`/`</think>` is held and dropped when a call follows (kept
  raw when none follows). Qwen3 JSON: a `delta.tool_calls` start chunk
  (`index`, `id`, `type`, `function.name`, `arguments:""`) is emitted once
  `"name"` parses; canonical argument fragments (sorted keys, compact;
  concatenation == non-stream `arguments_string()`) are emitted at argument /
  top-level close, typically before generation ends. Qwen4 XML: each call is
  emitted when its `</tool_call>` block closes (multiple blocks in order).
  Role chunk `{"role":"assistant","content":null}` is written lazily; finish
  chunk is `tool_calls` if any call was emitted and includes `usage`, then
  `[DONE]`; no raw markup. Malformed before any call chunk → raw text as
  content with no tool chunks and original finish; malformed after a valid name
  was streamed keeps the start (`arguments:""`) and delivers the raw malformed
  span as content (`finish_reason:"tool_calls"`; non-stream would raw-fallback);
  `n>1` stream 400; `tool_choice:"none"` takes the normal token stream, as do
  requests with no active tools. Live round-131: Qwen3 start/name +179 ms, args
  +244 ms, finish +258 ms (name 79 ms / args 14 ms before finish; old buffered
  first delta == finish); Qwen4 first content **1.25 s before finish**, call
  70 ms before (run2); streamed content+args equal non-stream for both models;
  two-call prompts emit both calls in order (indices 0/1, distinct ids).
  **400:** `json_object`+tools (unless `tool_choice:"none"`), invalid
  tools/tool_choice, `required`/named choice without tools. **Limits:** JSON
  arguments arrive at argument/top-level close (not per character; canonical
  sorted-key equality is only knowable at `}`); XML args at block close; a
  block that turns malformed only after a valid name was streamed keeps the
  start and delivers the raw malformed span as content; mid-stream `</think>`
  without a leading think block cannot retract already-streamed prose; leading
  whitespace of the first prose piece is kept raw (needed for byte-exact plain
  fallback), so a later tool call keeps it where non-stream trims;
  `required`/named tool_choice not enforced; emitted names not validated;
  `json_schema`+tools 400; template failure with tools errors (500) instead of
  falling back.
- SSE (`stream: true`): `data: {chunk}` events, ends with `data: [DONE]`.
- `usage` includes `prompt_tokens`, `completion_tokens`, `total_tokens`,
  `prompt_tokens_details.cached_tokens`; `finish_reason` is `stop` or `length`.
- **Logprobs (round 121; streaming round 132):** chat accepts `logprobs:
  true` and optional `top_logprobs: 0..20`; completions accepts `logprobs: N`
  (0 = off; N top alternatives). **Since round 132 both are supported with
  `stream: true`** on the baseline (non-tools, non-spec) path: chat content
  chunks carry `logprobs: {"content":[{token, logprob, bytes:null,
  top_logprobs:[{token, logprob, bytes:null}]}]}` — one entry per generated
  token even when visible text is merged/held back (entries buffered and
  flushed with the next content chunk; leftovers in a trailing empty-delta
  chunk before finish); role and finish chunks carry `logprobs:null` when
  requested. Completions chunks carry `{"tokens":[...],
  "token_logprobs":[...], "top_logprobs":[{token: logprob},...]}` (+ trailing
  empty-text chunk if entries remain), finish `logprobs:null` + usage. Non-
  logprobs stream shapes are unchanged (chat: no `logprobs` key; completions:
  `logprobs:null`). Non-stream shapes are unchanged. Values are log-softmax of
  the **raw model logits** (before temperature/penalties), so a greedy top-1
  logprob need not be 0 (e.g. Qwen4 `The` = −0.0741); `bytes` is always
  `null`. **Still 400:** `tools`+`stream:true`+logprobs (`logprobs is not
  supported with tools and stream=true (omit tools or use a non-streaming
  request)`), constrained `json_object`/`json_schema`+logprobs (stream and
  non-stream), `n>1`+`stream:true`; speculative decoding + logprobs is
  rejected (`--spec off` required; existing Session error). Live Qwen3-0.6B
  r132: 22 requests, all assertions pass; streamed entries/content equal
  non-stream, entry count == `usage.completion_tokens`, max|Δlogprob| = 0
  (chat incl. top 0/20/25-clamp/stop/emoji; completions incl. top 1/2/3/20-
  clamp/stop/emoji + 400s; plain streams unchanged).
- Error responses: JSON `{"error":{"code":400,"message":"…","type":"invalid_request_error"}}`.

Behaviour and limits:

- **Single-flight worker:** one generation at a time; concurrent requests
  queue FIFO. One model per process, no hot-swap, no auth, no batching.
- **Prefix/KV reuse:** Qwen3/30B/Qwen35/Muse use KV rollback/snapshots; Qwen4
  uses `Q4SN` full-state snapshots (identical prompt ≈ full reuse; multi-turn
  reuse to the assistant-header boundary; `INF_SNAP_DEBUG=1` logs save/restore
  positions, bytes, ms). Host fallbacks for Qwen4 disable snapshots.
  Qwen4 chat prompts use the real GGUF template (round 114: 28 tokens for
  `"The capital of France is"`, system line `Reasoning effort is set to off.`;
  `--think` sets effort high). Serve tests: req1 1548 ms (`cached_tokens=0`),
  identical req2 297 ms (`cached_tokens=28`, prompt 0 ms); multi-turn turn 2
  (53-token prompt) restores pos=35 → `cached_tokens=35/53`, 971 ms vs fresh
  2430 ms, same `"The capital of Germany is **Berlin**."`; prefill/end snapshot
  save ≈ 38–44 ms, restore ≈ 16 ms. Long-prefix real-template test (round
  115): 72-token user1 / 95-token turn-2 restores pos=77 →
  `cached_tokens=77/95`, 989 ms vs fresh 3864 ms, same content; 67.1 MB
  snapshot, restore 15.2 ms. Round-111 numbers (17/17, 13/40, 64/90) were
  measured with the built-in ChatML fallback prompt. **Round 118 multi-track:**
  snapshots are keyed by token prefix in one LRU pool
  (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); several conversation tracks stay warm
  and switching back restores them. Live run (ctx 1024): A cold 28/0 1477 ms;
  B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms; B again 28/28
  298 ms; B turn-2 35/52 715 ms. Draft-attached sessions only restore snapshots
  along the live KV sequence. `INF_SNAP_DEBUG=1` logs `restore pos=… (N tracked)`
  and `cache entries=… bytes=…` (with `INF_SNAP_DEBUG=1` it adds one line per
  stored snapshot). **Round 120 persistence:** set `INF_SNAP_DIR=<dir>` to
  persist prefill/end snapshots as `<dir>/snap-<hash>.bin` and reload matching
  ones at startup (boundary checkpoints stay RAM-only). Files carry canonical
  model path, arch, ctx, kind, pos, tokens, logits and state bytes; other
  model/ctx/versions are skipped (not deleted); newest mtime wins duplicates;
  LRU-evicted files are deleted; `reset()` is memory-only. Live two-process
  test: run 1 A+B → 4 files / 270,296,292 B; fresh process loaded 4 and A
  repeat restored 28/28, B repeat 28/28, A turn-2 35/53 cached, same content;
  restores ~16 ms, saves ~37–47 ms.
- **Speculation:** greedy (`temperature 0`) requests only; Muse DFlash2
  disables prefix reuse; prompt-lookup reuses; `--spec mtp` qwen35 only.
- **Vision:** Muse only; `image_url` accepts `data:image/...;base64,`,
  `file://`, or a local path; **no HTTP fetch** server-side.
- **Not implemented:** general JSON Schema beyond the documented subset
  (arbitrary property order, `pattern`/`format`/`multipleOf`/`uniqueItems`/
  `oneOf`/`anyOf`/`$ref`/unions, tuple items, schema-valued
  `additionalProperties`), arbitrary grammar / tool-call grammar,
  `tool_choice` enforcement (`required`/named), `n>1` streaming (and
  `n>1`+stream+logprobs), `echo`/prompt logprobs, spec+logprobs, multi-user
  auth/rate limiting. `json_object` (round 123), `json_schema` subset (round
  129 + round-132 `const`/length/numeric-range/property-count constraints),
  `tools`/`tool_calls` non-stream + **incremental** stream (rounds 126/127/131),
  `logit_bias` (round 127), `n` choices (round 130) and streaming logprobs
  (round 132) are supported (see above).

Typical timings on the dev box (loaded desktop): Qwen3-0.6B 17-token chat +
8 gen ≈ 0.10 s (repeat ≈ 0.096 s, 16/17 cached); Qwen3-30B IQ3 8-gen ≈ 0.4 s
after prompt; Qwen4 28-token chat + 8 gen ≈ 1.55 s cold / 0.30 s warm (repeat
identical prompt, `cached_tokens=28`); multi-turn turn-2 (53 tokens) 971 ms
with `cached_tokens=35/53` vs 2430 ms fresh; long-prefix turn-2 (95 tokens)
989 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-118 multi-track: A cold 1477 ms; B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms; B again 28/28 298 ms; B turn-2 35/52 715 ms (ctx 1024). Round-117 headless Qwen4
prefill (non-final tokens skip head/readback): 2058 prompt tokens 57.2 s (62.36 s
before; decode 35.5 ms/step), 512 tokens 13.54 s (14.79 s), 8-gen output identical;
serve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).
Round-122 split-K q8 QSA attention (default on for n_sel>=64): 2058 prompt
56.94→52.56 s (decode 36.7→32.7 ms/step), 512 prompt 13.46→13.16 s, outputs
identical. Round-124/125 tiled scorer + radix select (sparse n_pool>=512):
4096-token prompt (ctx 8192) 113.68→110.36 s prefill, decode 34.8→31.3 ms,
both `" is Paris"`; 2058 prompt radix off→on 52.77→52.56 s, decode 32.7→32.3 ms,
both `" The capital"` (final runs full GPU QSA; transient alloc fallbacks
discarded). Round-128 quiet 8000-token prompt (ctx 8192, rows+radix on): prefill 213.3 s
(37.5 tok/s), decode 32.2 ms/step (224.1 s rows-off); 16000-token (ctx 16384):
451.8 s (35.4 tok/s), decode 34.5 ms/step; 32000-token (ctx 32768): 1026.5 s (31.9 tok/s), decode 41.2 ms/step,
output `" is Paris"`; 8k/16k output `" The capital"` (round-126 299.2 s 8k
run was under external load).
Round-111 fallback-prompt equivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token
turn-2 with 64 cached ≈ 1.06 s vs 3.40 s fresh. First Muse request after a cold boot can be
dominated by mmap/disk reads (~9.6 s prompt).

## Environment variables

The full set is large; the ones worth knowing (defaults in parentheses):

**Build/runtime**
- `INF_GLSLANG` — path to glslang compiler.
- `INF_GPU_POLL=0` — disable device-coherent submit polling (falls back to
  fences; Qwen4 uses `PollSync` by default).

**Context / KV / snapshots**
- `INF_SNAP_STRIDE` (16; 0 = off), `INF_SNAP_KEEP` (8, 1–16),
  `INF_SNAP_DEBUG=1` — hybrid/Qwen4/Qwen35/Muse prefix snapshots (logs
  save/restore and multi-track cache entries/bytes). `INF_SNAP_CACHE_MIB`
  (default 2048) and `INF_SNAP_MAX` (default 48) bound the multi-track
  snapshot pool; least-recently-used entries are evicted (at least one is
  kept, even if it alone exceeds the byte budget). `INF_SNAP_DIR=<dir>` —
  optionally persist prefill/end snapshots to disk and reload matching ones at
  startup (see prefix-reuse notes; boundary checkpoints stay RAM-only; remove
  the dir to purge).
- `INF_SPEC_DEBUG=1` — per-step speculative diagnostics.

**Qwen4**
- `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) — near-lossless f16 QSA
  K/V history (340 MiB @16k, 83 cache slots; 680/75 @32k) instead of q8 (200
  MiB, 87 slots / 400/82). `INF_QWEN4_QSA_GQA=1|auto` — opt-in GQA-shared
  long-context attention (validated, slower on RX 6600M; default 16-WG).
  `INF_QWEN4_QSA_SPLIT=0` disables split-K q8 QSA attention (round 122; default
  on, used when `n_sel >= 64` && not GQA/f16); `INF_QWEN4_QSA_SPLITS=2..8`
  (default 4) selects the split count. `INF_QWEN4_QSA_RADIX=0` disables the
  round-124 tiled scorer + radix top-k sparse selection (default on for
  `n_pool >= 512`, i.e. contexts above 2048 cells; bench 0.64→0.33 ms/layer at
  1024 pools and 4.89→0.79 ms at 4096 pools, host-visible bench pool; round-125
  4096-token prompt A/B: prefill 113.68→110.36 s, decode 34.8→31.3 ms, output
  identical; 2058: 52.77→52.56 s). Round-126
  row-oriented 8-heads/KV attention is **default on since round 128** (q8,
  `n_sel>=256`; `INF_QWEN4_QSA_ROWS=0` disables; `INF_QWEN4_QSA_ROWS_SPLITS=2..32`
  overrides auto 8/12). E2E A/B off→on (identical outputs): 2058 prefill
  52,134→50,905 ms / decode 30.1→29.4 ms; 4096 109,150→104,812 ms / 31.4→30.2 ms;
  8000 quiet 224.1→213.3 s / 33.0–34.0→32.2 ms.
  Note: `qsa_gpu_bench`
  module now has 3 ignored tests; run a single bench with `--test-threads=1`
  (or an exact filter) to avoid timing contention.
- `INF_QWEN4_MODEL <path>` — model path for the ignored Qwen4 oracle tests
  (`cargo test --release -p inferdna2-engine qwen4_ -- --ignored`).
- `INF_QWEN4_CACHE_SLOTS <n>` — explicit expert-cache slots (overrides the
  format/ctx auto-reserve; too high may make QSA state allocation fail →
  host QSA fallback).
- `INF_QWEN4_BATCH` — layer-major batched prefill (B=16, remainder m<B same
  path). **Round-132 default policy:** unset/empty → ON for prompt chunks
  **≥24 tokens**; `0`/`off`/`false`/`no` → force off (token path); `1` or any
  other non-empty value → force on regardless of length. Threshold 24 from
  the clean r130 short sweep: 5 ids +5.2 %, 8 +2.0 %, 12 +1.0 % slower;
  16 −4.2 %, 24 −2.4 %, 32 −0.9 % (noisy; earlier 32 −5.8 %). Batches GDN
  `attn_qkv_gate` + `ssm_out` over rows in one ring command buffer per
  layer/chunk with per-row mHC/beta_alpha/conv/delta/router/routed-MoE/combine;
  QSA layers + PLE stay per row; snapshots clamp chunks to boundaries and
  match token output. **Round-132 device-local scratch:** `batch_x`/`batch_o`
  are device-local; host-visible `batch_x_host`/`batch_o_host` are used only
  by the public `batch_gemm`/`batch_project` API (+ two copies/barriers), so
  the e2e GDN row staging no longer touches PCIe. Numbers (greedy, identical
  `" The capital"`): same-window 2058 ctx8192 **off 56,021.2 ms (36.7 tok/s,
  cold 70.9 s load) → default 46,284.9 ms (44.5 tok/s, 11.9 s load) → forced
  46,284.4 ms**; the loaded off inflated the ratio (−17.4 %), expected
  quiet-window gain −7–8 % (r130: 50,600→46,632 prefill, −7.8 %; 4096
  103,976→96,628, −7.1 %); batch absolute 46.28 s ≈ r130 batch, so
  device-local scratch is neutral-to-small, not a proven extra −10 %.
  Short default policy: 8/16 ids take token path (`. The`/`.` equal to
  explicit-off), 24/32 use batch (` Paris.`; d24 895.4 vs off 946.7 ms,
  d32 1068.8 vs 1144.3, different windows, directional only). Requires GPU
  MoE+QSA+PLE, single PLE layer, `!trace`, fits ctx; otherwise silently token
  path. `INF_QWEN4_BATCH_DEBUG=1` logs `policy: mode={default|off|forced}
  on=… ids=… default_min=24` plus eligibility. Not re-run r132: 4096 (r130
  −7.1 % evidence stands), default-on snapshot restore (CLI 2058 runs created
  snapshots without error), Qwen4 cache-slot tuning (auto 90/4060 MiB), QSA
  wq+wo re-attempt (needs device-local QSA prep input path / BF16 batch GEMM).
- `INF_QWEN4_HOST_QSA=1` — reference host QSA attention (+ GPU MoE; no
  snapshots); `INF_QWEN4_HOST_MOE=1` — r105 host top-k/cache path
  (bit-exact reference; no GPU QSA); `INF_QWEN4_GPU_TRACE=1` — old host path
  with trace; `INF_QWEN4_GPU=0` — pure CPU reference.
- `INF_QWEN4_PROF=1` — per-token stage timings; `INF_QWEN4_MOE_STATS=1` —
  cache miss stats; `INF_QWEN4_DLD=6` — DLD option; `INF_QWEN4_THREADS`.
  Additional tuning toggles (`INF_QWEN4_MOE_DEFER`, `INF_QWEN4_MOE_NODMA`,
  `INF_QWEN4_NO_DOWN8`, `INF_QWEN4_NO_GATEUP_FUSE`, `INF_QWEN4_NO_MOE_BATCH`,
  `INF_QWEN4_GDN_OLD`) are for A/B diagnostics; see round handoffs.
- `INF_LOGITS_OUT=<path>` (with `--dump-logits`) — writes the full
  post-softcap logit vector (f32 LE) for oracle comparison.

**Qwen3 / MoE**
- `INF_MOE_POLL=0`, `INF_MOE_PREFILL`, `INF_MOE_OVERLAP`, `INF_MOE_PROTECT`,
  `INF_MOE_GROUP16_MIN`, `INF_MOE_GROUP16_Q6K`, `INF_MOE_ATTN_GQA=0`,
  `INF_MOE_GROUP_N64`, `INF_MOE_DECODE_OV`, `INF_MOE_PROF=1`,
  `INF_MOE_PROF_ATTN`, `INF_MOE_PROF_DECODE`, `INF_GEMM64`, `INF_GEMV_R4`.
  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes
  (experts/hit/resident; round 126; default off, behavior unchanged).
  `INF_MOE_CACHE_FIT=1` auto-fits the expert cache to the device budget
  (round 130; opt-in, default off; `0/off/false/no` disables).
  `INF_TOKEN_HISTORY=<cap>` (serve; default 64; `0` disables) and
  `INF_TOKEN_HISTORY_DEBUG=1` control assistant token-id history (round 131;
  see Serving above).
- `INF_CPU_SHARE_MIN` / `INF_CPU_SHARE_MAX` / `INF_CPU_SHARE_DEBUG=1` —
  CPU-share limits/timings.

**Qwen35 / Qwen35-MoE**
- `INF_QWEN35_CPU=1`, `INF_Q35_BATCH` (default 16; 0 token-by-token),
  `INF_Q35MOE_BATCH=0`, `INF_Q35MOE_CACHE_MB` (default 4096, max 4096),
  `INF_Q35MOE_GROUP=0` (disable grouped routed MoE).

**Muse**
- `INF_MUSE_THREADS` (default all logical CPUs, max 16), `INF_MUSE_BATCH`
  (16), `INF_MUSE_PROF=1`, `INF_MUSE_TILED=0`, `INF_MUSE_TILE_R`,
  `INF_MUSE_ECOQOS=1`, `INF_MUSE_Q8K=0`, `INF_MUSE_GPU_ATTN=0`,
  `INF_MUSE_GPU_ATTN_MIN` (64), `INF_MUSE_GPU_HEAD=0`, `INF_MUSE_ATTN_PAR=0`,
  `INF_MUSE_SILU_PAR=0`. **Round-131 GPU chunk paths (opt-in, default off):**
  `INF_MUSE_GPU_VERIFY=1` (DFlash/prompt-lookup verify chunks m≤16: offloaded
  layers' 8 matmuls + head on GPU), `INF_MUSE_GPU_PREFILL=1` (prompt chunks
  **m≤16 by default since round 132**, `INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 =
  r131 all-chunks behavior), `INF_MUSE_GPU_CHUNK_PROF=1` stage timers.
  Default/off allocates no new buffers. r132 back-to-back on the 55-token p2:
  verify 1916.0→1350.9 ms, 16-gen 2729.0→2163.4 ms, ids identical/14/14;
  prompt-lookup gen 2927.1→2391.1 ms, verify 1302.5→1048.3; short-prompt
  prefill 1401.7→1157.1 ms (−17.4 %); p2 55-tok stays CPU with the gate
  (`gpu_layers=0`), so r131's p2 prefill regression no longer applies by
  default. The LDS/SoA GEMM variant was parity-clean (bit-identical) but not
  a reliable win at m=15 → reverted to r131 shader. Both flags remain opt-in
  (short-prompt DFlash near-tie caveat; n24/n32/short DFlash parity not re-run
  this window).
- DFlash2: `INF_DFLASH_THREADS`, `INF_DFLASH_PROGRESS=1`,
  `INF_DFLASH_DEBUG=1`.

**Muse vision**
- `INF_VISION_THREADS`, `INF_VISION_PROGRESS=1`, `INF_VISION_ONLY=1`,
  `INF_VISION_DUMP=<dir>`.

**femto-mini**
- `INF_FEMTO_THREADS` (default available logical CPUs, cap 16),
  `INF_FEMTO_TRACE=1` (per-layer timings), `INF_LOGITS_OUT` as above.
- **GPU (round 131):** `--femto-gpu` on `run`/`chat` or `INF_FEMTO_GPU=1`
  (serve via env; default off; GPU init/alloc failure logs and falls back to
  CPU). LRU expert-slice cache: `INF_FEMTO_GPU_EXPERT_MB` (default
  `min(free−384 MiB, 3072 MiB)` → **1849 slots/3071 MiB** here since round
  132 (ctx64 free 6525; default ctx4096 free 5013 → 3072, ~1.9 GiB left;
  0 ⇒ min 8 slots; 4096 not default); alloc failure halves+retries (exercised
  live: 1849→924 slots under co-tenant VRAM pressure); `INF_FEMTO_GPU_TRACE=1`
  per-layer timings, `INF_FEMTO_GPU_CACHE_TRACE=1` per-token hits/upload/
  evictions. Round-132 speed: `phase2(i)+phase1(i+1)` merged into one submit
  and router meta direct-mapped host-visible (`HOST_CACHED`), 8/8-hit visit
  1.97→1.31 ms (mixed-tree base; r131 quiet was 1.7 ms); Hello16 121.2–123.5
  ms/tok vs 145.0 r131, prompt1 97.4–100.0 vs 181.6, default ctx Hello4 119.1
  vs 132.9; 0 evictions at 3072 (vs 16/10 at 2048). GPU snapshots unsupported (session replays;
  `supports_state_snapshot()==false`); `--femto-gpu` is not a `serve` CLI flag
  (use `INF_FEMTO_GPU=1`).

## Troubleshooting

- **`ready in … cache N MiB (M slots/layer)`**: expert-cache auto-fit. Fewer
  slots than expected means VRAM is tight (desktop, QSA state, snapshots or
  other models). Qwen4's auto-reserve shrinks slots for the QSA state; see
  the log line `QSA GPU attention: ctx=… MiB K/V+pool state (q8_0|f16)`.
- **Qwen4 fell back to host QSA** (`ctx 1048576 > 32768; using host QSA
  attention` at startup, or `QSA GPU attention: state alloc failed`): the
  model was opened before `--ctx` was known (CLI passes it now), or VRAM was
  too tight; `INF_QWEN4_CACHE_SLOTS` lower (e.g. 70) or close VRAM consumers.
  Host QSA is slower but valid.
- **Qwen4 snapshot failures**: log `[snapshot] save failed` / `restore`; check
  `INF_SNAP_DEBUG=1`, free VRAM for the staging buffer, and that the engine is
  on the GPU QSA path (host fallbacks disable snapshots). Snapshot store is in
  host RAM (~67 MiB short prefix, ~270 MiB full 16k).
- **Muse first request slow**: cold mmap/disk read of 10 GiB; warm runs are
  much faster. `--ngl` may drop under VRAM pressure; `INF_MUSE_GPU_ATTN=0`
  isolates host attention.
- **femto**: first prefill reads 5.76 GiB from disk (~125 s); warm decode
  ~4.25 s/token. Set `INF_FEMTO_THREADS` to control threads.
- **PowerShell stderr noise**: PowerShell wraps native stderr lines as
  `NativeCommandError` even when the process exits 0; check `$LASTEXITCODE`
  and the output/logs rather than the red banner.
- **Qwen4 long-context near-ties**: use `INF_QWEN4_QSA_KV=f16` (near-lossless
  K/V) or `INF_QWEN4_HOST_QSA=1`; q8 K/V drift grows over long prefills.

## Verification commands used for the latest rounds

```powershell
cargo build --release
cargo test --release --workspace
python tools/ref/check_links.py --all
python tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke
python tools/ref/smoke_models.py --heavy      # + Qwen3-30B, Muse, femto raw8 (slow)
.\target\release\inferdna2.exe tok <qwen4> "The capital of France is" --chat   # 28-token real template
.\target\release\inferdna2.exe flow <model.gguf>                               # Qwen4/Qwen35-MoE/Muse/femto-aware
.\target\release\inferdna2.exe run <qwen4> --prompt "The capital of France is" --raw --max-new 8 --token-ids --dump-logits
$env:INF_QWEN4_QSA_KV='f16'; .\target\release\inferdna2.exe run <qwen4> --prompt "The capital of France is" --raw --max-new 8 --token-ids
.\target\release\inferdna2.exe run S:\qwen4\femto-mini-1.0_26B.gguf --raw --prompt "The capital of France is" --max-new 8 --token-ids
.\target\release\inferdna2.exe serve <qwen4> --ctx 4096 --port 8080   # with INF_SNAP_DEBUG=1 for reuse logs
```

`cargo test --release --workspace` at round 114: engine 60 passed + 13 ignored
(GPU/microbench `#[ignore]`s), gguf 10, model 3, serve 6, tokenizer 4; all
other crates 0. See `tools/ref/round108_handoff.md` … `round114_handoff.md`
and `docs/HISTORY/M6_VALIDATION.txt` for the validation trail.
