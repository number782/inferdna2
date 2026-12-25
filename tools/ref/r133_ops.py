def read(p):
    return open(p, encoding='utf-8').read()


def write(p, s):
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rbetween(p, start, end, new):
    s = read(p)
    i = s.index(start)
    j = s.index(end, i + len(start))
    write(p, s[:i] + new + s[j:])


P = 'docs/OPERATIONS.md'
s = read(P)

# 1. cache flag block
i = s.index('- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget')
j = s.index('- `--yarn-factor`', i)
cache_new = '''- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget
  (**default 6144 since round 132**; auto-capped to fit; qwen35moe uses
  `INF_Q35MOE_CACHE_MB`, default 4096). r130 tuning (IQ3_XXS 24-gen
  36.20→34.75 ms/step) validated on **128-gen** in r133: IQ3 5632/65 slots →
  6144/69: 32.2→**31.3 ms/step**, misses 18.90→15.46/tok (**−18.2 %**), upload
  5245.5→4332.1 MB (**−17.4 %**), 128/128 ids identical to r130 baseline;
  Q4_K_M 40→42 slots: 43.3→**41.1 ms/step**, misses 43.24→37.72 (**−12.8 %**),
  upload 18.8→16.7 GB (**−11.3 %**), 128/128 identical. Clean Q4 decode is
  42–46 ms/step (r132's 142–813 ms was IO/co-tenant confounded); Q4 one-shot
  wall still dominated by arena preload. **Near-tie verdict (r133, 33 runs):**
  24-gen 11/11 identical; Q4 64-gen at 41 slots flips at tokens 61–63 for 5/5
  runs (`due to Rayleigh scattering` → `due to the scattering of`); 128-gen
  IQ3 p2 at 67/68 slots flips at 124/36 — layout-deterministic and coherent,
  not corruption. If long greedy output must match the old 5632 layout, pass
  `--expert-cache-mib 5632` (65/40 slots matched every r133 prompt/length);
  default 6144 stays. `INF_MOE_CACHE_FIT=1` raises the request to current fit
  (≤ one slot/expert) — **opt-in, default off**: 6144 already reaches the same
  slots (or better) with fewer failed allocs (fit only adds 1–3 attempts;
  leaves little free VRAM); `=0/off/false/no` disables. Protect/preload/
  prefill-scoring changes gave no gain. Reports `qwen3_cache_r133.md`,
  `qwen3_cache_tune_r130.md`.
'''
s = s[:i] + cache_new + s[j:]

# 2. schema bullet
i = s.index('- **Schema-constrained JSON (round 129; extended round 132):**')
j = s.index('- **Assistant token-id history', i)
schema_new = '''- **Schema-constrained JSON (round 129; r132/r133 extensions):** `response_format:
  {"type":"json_schema","json_schema":{"name":str?,"schema":{...},"strict":bool?}}`
  compiles the schema to an order-preserving byte NFA + token mask (same loop
  as `json_object`; streaming chat+completions). Supported: root/nested
  `object` (declaration-order emission, `required`, boolean
  `additionalProperties`), `array` (single `items`, `minItems`/`maxItems`),
  `string`/`number`/`integer`/`boolean`/`null`; scalar `enum` + scalar `const`
  (canonical JSON bytes; `const`+`enum` intersection; escape-equivalents
  rejected); **`minLength`/`maxLength`** in Unicode code points (raw UTF-8,
  simple escapes, `\\uXXXX`/valid surrogate pair = 1; strict UTF-8, no lone
  surrogates); **exact-decimal** `minimum`/`maximum`/`exclusiveMinimum`/
  `exclusiveMaximum` (draft-07 numeric + draft-04 boolean; tightest wins;
  integer bounds normalized; arbitrary precision, no f64); **`minProperties`/
  `maxProperties`** (emitted count); **`pattern`** (regex subset: literals
  incl. non-ASCII, `.`, `* + ? {m,n}` ≤64, classes/negated, `|`, groups,
  `^`/`$`, `\\d \\w \\s \\D \\W \\S`, `\\n \\r \\t \\f \\v \\0 \\xHH
  \\uHHHH`, escaped metas; code-point NFA over decoded content; lookaround/
  backrefs/flags/`\\p`/lazy/`[]` rejected 400; ≤1024 chars/≤4096 states);
  **`format`** date-time (RFC3339), date (calendar), time (no leap second
  :60), email (practical), uuid, ipv4, ipv6 (no IPv4-mapped/zone), hostname
  (RFC1123, no trailing dot); unknown format 400; **`multipleOf`** exact
  decimal (0/negative 400; ≤12 significant digits/exponent ±12; with bounds
  bounds also limited); **`uniqueItems`** for scalar arrays (decoded strings,
  exact numbers 1==1.0==1e0, bool/null; objects/arrays 400); **`anyOf`/
  `oneOf`** over scalar literal branches (oneOf disjointness enforced;
  overlap 400), **`allOf`** scalar-only merge (string lengths/pattern/format,
  numeric bounds/multipleOf exact LCM, enums/consts), **`not`** only to
  exclude scalar literals; object/array/mixed unions → 400 clear. `title`/
  `description` ignored. `required` absent ⇒ all declared props mandatory
  (documented deviation); optional props may be skipped in order. Exact
  prefix-reachability pruning in the token mask for numbers/bounds/
  multipleOf. **Leading-whitespace guard (r133):** at most **32 whitespace
  bytes** before the root in both `json_object` and `json_schema` (then only
  tokens starting the root are allowed; whitespace between tokens uncapped;
  normal leading spaces/newlines unchanged) — fixes the r132 live case where
  Qwen3 emitted 130 spaces until `max_tokens`. Rejected 400: `oneOf`/`anyOf`/
  `allOf`/`not` outside the subsets above, `$ref`/`$defs`/`definitions`,
  `nullable`/`default`/`examples`/`$schema`/`prefixItems`/`contains`/
  `propertyNames`/`if`-`then`-`else`/`dependent*`, tuple items, schema-valued
  `additionalProperties`, unknown keywords; `const`/`enum`+constraints;
  unsatisfiable bounds/counts; missing `type`; array without `items`; nesting
  >32; invalid wrapper. Behavior change: `{"type":"integer","enum":[1.0]}` /
  `const: 1.0` now 400 (r129 emitted `1.0` under integer). Also 400:
  `tools`+json_schema, `logprobs`+json_schema, `stop`/`stop_token_ids`+
  json_schema; greedy `--spec`+schema 500 `--spec off` (non-greedy `--spec
  prompt` works). No trailing whitespace after the completed root (EOS/EOT
  only). **Live r133 (Qwen3-0.6B): 53/53 checks pass** (pattern/format/
  multipleOf/uniqueItems/anyOf/allOf/not + whitespace guard + 10 400 cases;
  r132 live 79 checks 77 ok: 9/10 generation requests stop with constraints
  verified incl. streaming; 2 fails were the whitespace-loop prompt). Tests:
  json_grammar **46** (32 old + 14 new; serve total 98). Limits: fixed
  declaration order, canonical keys/enums/const, no regex lookaround/
  backrefs/Unicode properties, simple email, no object/array anyOf/allOf/
  not; same value-layer gaps as `json_object` (raw UTF-8/surrogates/f64
  overflow not validated). Reports `json_schema_r133.md`, `json_schema_r132.md`.
'''
s = s[:i] + schema_new + s[j:]

# 3. history bullet
i = s.index('- **Assistant token-id history')
j = s.index('- **Logprobs (round 121; streaming round 132):**', i)
hist_new = '''- **Assistant token-id history (rounds 131–133):** chat requests remember
  exact generated content ids keyed by assistant text (`INF_TOKEN_HISTORY`
  cap default 64; `0` disables; `INF_TOKEN_HISTORY_DEBUG=1` logs
  `[history] sanitize/record` + whether `ids == re-encode`). Matching plain
  assistant history before the last user is replaced by unique PUA sentinels
  (`U+E000 DSHTOK{nonce}_{k} U+E001`), rendered, then recorded ids spliced
  back (`Tokenizer::encode_with_overrides`). Enabled only for `qwen3*`,
  `qwen35*`, `qwen4exp`, `ernie4_5-moe`; **Qwen4 r133 tool-call turns:** for
  qwen4exp, assistant turns with `tool_calls` (prose + XML) are recorded
  keyed by canonical (content, ordered name+arguments) and replayed by
  replacing content with sentinels + clearing tool_calls; applies before the
  last user and for tool-result follow-ups; safety: caller-edited content/
  order never matches, and `tool_history_order_safe` skips the only case
  where clearing tool_calls would reorder tool results. Think turns remain
  excluded (Qwen3 strips/relocates the think scaffold; Qwen4 high-effort
  reasoning is not returned → raw-id splice would corrupt). **Live r133
  Qwen4 3-turn tool conversation:** `record tool ids=37/35/59`,
  `tool sanitize total_overrides=1/2/1`, answers and calls identical ON/OFF
  (`The current weather in Paris is: ...`; `I'll get the weather for Rome
  now.`), cached ON==OFF (turn2 245, turn3 308 — canonical ids; delta 0).
  **Positive non-canonical demo (r132):** Qwen4 turn1 `logit_bias {"284":25}`
  (token `"is"`)×24 temp 0.6 seed 1 → 24 generated ids vs 12 re-encoded;
  turn2 cached **ON 59 vs OFF 36 (+23)**, new 22 vs 33, identical answers;
  canonical generations remain delta 0; Qwen3 non-think cannot benefit
  (scaffold). Reports `token_history_r132.md`.
'''
s = s[:i] + hist_new + s[j:]

# 4. logprobs / streaming API bullet
i = s.index('- **Logprobs (round 121; streaming round 132):**')
j = s.index('- Error responses:', i)
lp_new = '''- **Logprobs (round 121; streaming round 132):** chat accepts `logprobs: true`
  and optional `top_logprobs: 0..20`; completions accepts `logprobs: N` (0 =
  off; N top alternatives). Both supported with `stream: true` on the baseline
  (non-tools/non-spec) path: chat content chunks carry `logprobs:
  {"content":[{token, logprob, bytes:null, top_logprobs:[{token, logprob,
  bytes:null}]}]}` — one entry per generated token even when visible deltas
  merge/hold back (entries buffered, flushed with next content chunk; leftovers
  in a trailing empty-delta chunk); role/finish `logprobs:null` when requested.
  Completions chunks carry `{"tokens":[...], "token_logprobs":[...],
  "top_logprobs":[{token: logprob}]}`; finish `logprobs:null` + usage. Non-
  logprobs stream shapes unchanged; non-stream shapes unchanged. Values are
  log-softmax of the raw logits before temperature/penalties; `bytes` null.
  **Still 400:** tools+stream+logprobs, constrained json_object/json_schema +
  logprobs (stream+non-stream), spec+logprobs (existing Session error),
  echo+logprobs/top_logprobs (prompt-position logits unavailable), n>1+stream
  was 400 but is **now supported** (see below). Live r132: 22 requests all
  pass (entry count == completion_tokens, max|Δlogprob| = 0; emoji merge).
- **Streaming `n>1` (round 133):** `n` 1..=8 now works with `stream:true` on
  chat and completions (`n=1` legacy path byte-identical). Choices generate
  sequentially from the same prompt (seed `seed+i` if sampled), SSE chunks
  carry per-choice `index` grouped ascending: chat role → content/tool deltas
  (or logprobs) → finish per choice; completions text/tool/logprob deltas →
  finish per choice; per-choice tool-call ids use `stamp+i`; then a final
  `choices:[]` chunk with aggregate `usage` (prompt counted once, completion
  summed) + `[DONE]` (n=1 keeps usage on finish). Invalid n → 400; error →
  SSE error + `[DONE]`. Live r133: chat n=2 greedy, n=2 sampled temp 0.8 seed
  42, n=3+logprobs top2, tools auto n=2 (distinct ids), completions n=2
  sampled / n=3 greedy / n=2+logprobs; assembled per-choice content/logprobs
  equal non-stream; usage equal; n=1 unchanged.
- **`tool_choice` enforcement (round 133):** `"required"` requires ≥1 call
  (all names must be supplied tools); named
  `{"type":"function","function":{"name":...}}` requires ≥1 call and all
  calls use that name (prompt tool list filtered to it). Up to 3 attempts:
  attempt 0 normal; attempts 1–2 append a directive to the last user message;
  responses validated via `parse_tool_response` (Qwen3 JSON + Qwen4 XML);
  streaming enforced requests are buffered per attempt, validated, then emitted
  as incremental chunks (auto stays incremental). Exhaustion: non-stream **500**
  `tool_choice 'required'/'<name>' was not satisfied after 3 attempts (last
  failure: ...)`; stream SSE error + `[DONE]`. Applies per choice for n>1;
  `auto`/absent/`none` unchanged; required-without-tools / unknown-name 400
  unchanged; retry log `[serve] tool_choice enforcement: attempt k/3 failed
  (...); retrying`. Live r133 Qwen3 and Qwen4: required/named/auto/none
  non-stream+stream pass; failure matrix (max_tokens=1) returns 500 / SSE
  error; auto prose stays prose; none suppresses calls.
- **`echo` (round 133, completions):** `echo:true` prepends the prompt text
  (string / first string / decoded token-ids) to each choice's `text`, and as
  the first per-choice chunk in streaming; works with n>1 and stop strings;
  `usage` counts generated tokens only. `echo:true` + `logprobs`/`top_logprobs`
  → **400** `echo is not supported together with logprobs (prompt-position
  logits are not available; omit echo or omit logprobs)`; `echo+logprobs:0`
  allowed; `echo:false` unchanged. Prompt-position logprobs are **not**
  implemented (not faked). Live r133: non-stream, stream n=1/n=2, echo+stop
  (`stop:["Paris"]`), 400 matrix pass.
'''
s = s[:i] + lp_new + s[j:]

# 5. not implemented
i = s.index('- **Not implemented:** general JSON Schema beyond the documented subset')
j = s.index('Typical timings on the dev box', i)
ni_new = '''- **Not implemented / closed:** general JSON Schema beyond the subsets above
  (object/array unions `oneOf`/`anyOf`/`allOf`, non-literal `not`, regex
  lookaround/backrefs/Unicode properties, schema-valued `additionalProperties`,
  tuple items); arbitrary grammar / tool-call grammar; prompt-position
  logprobs (`echo+logprobs` 400); think-turn token history (unsafe; excluded);
  multi-user auth/rate limiting; Qwen4 MTP/DFlash2 (blk.40 464 MiB 41st layer
  + batched verify; no local oracle — research backlog), Qwen4 grouped/async
  MoE and multi-row mHC-down kernel (concrete blockers in `qwen4_batch_r133.md`),
  Qwen4 cache slots >90 (hard u32 4 GiB offset cap); Muse verify default-on
  (short-DFlash near-tie flip; opt-in), Muse draft-on-GPU (VRAM 1.75 GB doesn't
  fit free ~1.2 GB), Muse chunk attention on GPU (~30 ms only); Qwen35-MoE
  batched MTP verify (reverted: verify −19.5 % but catch-up/acceptance net
  flat/worse; patch saved in `qwen35_mtp_r133.md`); multi-track snapshot donor
  sharing. Supported now: `json_object` (123), `json_schema` subset
  (129/132/133), `tools`/`tool_calls` non-stream + incremental stream
  (126/127/131), `tool_choice` enforcement (133), `logit_bias` (127), `n`
  choices non-stream (130) and **stream (133)**, streaming logprobs (132),
  `echo` completions (133), token history content (131/132) + Qwen4 tool-call
  turns (133).
'''
s = s[:i] + ni_new + s[j:]

# 6. Qwen4 env batch block
i = s.index('- `INF_QWEN4_BATCH` — layer-major batched prefill')
j = s.index('- `INF_QWEN4_HOST_QSA=1`', i)
q4_new = '''- `INF_QWEN4_BATCH` — layer-major batched prefill (B=16, remainder m<B same
  path). **Default policy:** unset/empty → ON for prompt chunks **≥24 tokens**;
  `0`/`off`/`false`/`no` → force off; `1`/any other non-empty → force on.
  `INF_QWEN4_BATCH_DEBUG=1` logs `policy: mode=default|off|forced on=… ids=…
  default_min=24` + eligibility. GDN layers batch `attn_qkv_gate`/`ssm_out`,
  per-row mHC/beta/alpha/conv/delta/router/MoE/combine; QSA/PLE per row;
  snapshots clamp to boundaries. **QSA fast path (round 133, automatic):**
  device-local per-row `qsa_in` (five O slots), per-row prep/attention-output
  descriptor sets writing attention outputs into `batch_x` rows, batched `wo`,
  per-row BF16 projections, batched `wq`→`batch_o`→`qsa_in` one-copy burst,
  per-row combine reading `batch_o`; falls back to old loop when ineligible.
  Logs `[qwen4-batch] QSA fast path: device-local qsa_in rows, batched wq/wo,
  per-row BF16 + attention output sets`. **Numbers (greedy, identical):**
  2058 ctx8192 clean A/B base 45,176.8/45,039.9 → new **41,632.5/41,535.0 ms
  (−7.8 %)**; 4096 ctx8192 default-on **86,900.8 ms** (vs r132 96,945.8 ms,
  −10.3 %; r130 96,628.3), text `is Paris`; 32 ids `[11751,13]` same;
  snapshot/default serve PASS (`r133_snapshot_live_run2.log`: long1 cached
  16/new 46, long2 cached 62/62 0 ms same content, follow-up cached 67/new 21
  token path, `Paris, Berlin, Rome,` / `Madrid, Rome, Berlin,`). Cache slots
  >90 are **blocked by the hard u32 4 GiB−1 MiB cache offset cap** (clamp 90;
  4060 MiB/90 slots × 40 layers); raising needs u64/segmented offsets across
  MatRef/WBuf/kernels. Grouped/async MoE and multi-row mHC-down kernel are
  not implemented (see `qwen4_batch_r133.md`); Qwen4 MTP/DFlash2 not wired
  (research backlog: 41st layer `blk.40`, batched verify, no local oracle).
'''
s = s[:i] + q4_new + s[j:]

# 7. Muse env
i = s.index('**Muse**\n')
j = s.index('**Muse vision**', i)
muse_new = '''**Muse**
- `INF_MUSE_THREADS` (default all logical CPUs, max 16), `INF_MUSE_BATCH`
  (16), `INF_MUSE_PROF=1`, `INF_MUSE_TILED=0`, `INF_MUSE_TILE_R`,
  `INF_MUSE_ECOQOS=1`, `INF_MUSE_Q8K=0`, `INF_MUSE_GPU_ATTN=0`,
  `INF_MUSE_GPU_ATTN_MIN` (64), `INF_MUSE_GPU_HEAD=0`, `INF_MUSE_ATTN_PAR=0`,
  `INF_MUSE_SILU_PAR=0`. **GPU chunk paths (opt-in, default off):**
  `INF_MUSE_GPU_VERIFY=1` (DFlash/prompt-lookup verify chunks m≤16: offloaded
  layers' 8 matmuls + head on GPU), `INF_MUSE_GPU_PREFILL=1` (prompt chunks
  **m≤16 by default since round 132**, `INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 =
  r131 all-chunks), `INF_MUSE_GPU_CHUNK_PROF=1` stage timers. Default/off
  allocates no new buffers. r132 back-to-back on 55-tok p2: verify
  1916.0→1350.9 ms, 16-gen 2729.0→2163.4 ms, 14/14 ids identical;
  prompt-lookup gen 2927.1→2391.1, verify 1302.5→1048.3; short prefill
  1401.7→1157.1 ms (−17.4 %); p2 55-tok stays CPU (`gpu_layers=0`). r132
  LDS/SoA GEMM variant parity-clean but noise-level → reverted to r131
  shader; r133 aligned/n32/m8 GEMM variants bit-exact but slower e2e
  (n32 ffn +10–18 %, gen 2260 vs 2292) → reverted. Verify stays **opt-in**:
  exact failing short-DFlash case (CPU `[13796,26,589,7963,323,11698,373,
  13796]` vs GPU `[13796,26,589,7963,323,26049,373,30827]`, GPU == base
  greedy; token-5 near-tie 0.0018 vs 0.0765). Draft-on-GPU not attempted
  (1.75 GB draft doesn't fit free ~1.2 GB); chunk attention only ~30 ms; CPU
  21 layers ~560 ms.
- **Packed Q4_K DFlash draft (round 133, automatic, default on):**
  `muse_dflash.rs`/`muse_cpu.rs` keep Q4_K draft weights packed (raw GGUF rows
  1.44 GiB) + RG8 tiled dequant + AVX2 dot; BF16 selector tables raw; RAM
  ~2.5 GiB vs ~11 GiB. Draft 778.6→604.7 ms (−22 %); 16-gen 2168→1990 ms
  (−8.2 %); root A/B base 2177.4 → new 1789.2/1765.8 ms; ids identical
  `[589,…,290]`, 14/14. Reports `muse_gpu_r133.md`.
- DFlash2: `INF_DFLASH_THREADS`, `INF_DFLASH_PROGRESS=1`,
  `INF_DFLASH_DEBUG=1`.

'''
s = s[:i] + muse_new + s[j:]

# 8. femto env
i = s.index('**femto-mini**\n')
j = s.index('## Troubleshooting', i)
femto_new = '''**femto-mini**
- `INF_FEMTO_THREADS` (default available logical CPUs, cap 16),
  `INF_FEMTO_TRACE=1` (per-layer timings), `INF_LOGITS_OUT` as above.
- **GPU default since round 133:** `run`/`chat`/serve use the GPU forward by
  default (`FemtoCpu::open_default_gpu`; log `[femto] GPU forward backend...`
  + `[inferdna2] inkling2_loop GPU forward ...`); **`--femto-cpu`** or
  `INF_FEMTO_GPU=0/off/false/no` selects the CPU reference; `--femto-gpu`
  still forces GPU; any Vulkan init/alloc failure logs and falls back to CPU.
  LRU expert-slice cache: `INF_FEMTO_GPU_EXPERT_MB` (default
  `min(free−384 MiB, 3072 MiB)` → **1849 slots/3071 MiB**; 0 ⇒ min 8 slots;
  alloc failure halves+retries, exercised live 1849→924). **Round-133 upload
  overlap:** two persistent mapped `HOST_CACHED` staging buffers (4 MiB target
  chunks, split >3 MiB) with async transfer-queue chunk k while host copies
  k+1 + parallel host memcpy (`INF_FEMTO_GPU_UPLOAD_THREADS` default 4;
  `_CHUNK_KB` 4096; `_SPLIT_MIN_KB` 3072; `_PIPE=0` disables; `_TRACE=1`).
  Clean A/B (Hello16 ctx64, exact ids): gen 144.8/144.5 → **120.9/121.0
  ms/tok (−16.3 %)**; prompt1 148.0 ms/tok exact; default ctx4096 Hello4
  141.2 ms/tok exact; upload 135 MB/tok, host-copy ~45 ms ∥ PCIe ~50 ms.
  `INF_FEMTO_GPU_TRACE=1` adds token-stage trace (`emb/layers/out+head/read`;
  warm trace: emb 0.24, layers 137.5 [sub1 54.5, upload 72.7], out+head 5.24,
  read 0.99 ms/fwd); `INF_FEMTO_GPU_CACHE_TRACE=1` per-token hits/upload/
  evictions. GPU snapshots unsupported → session forces full replay
  (`cached_tokens=0`; repeated identical serve requests deterministic);
  `--femto-gpu`/`--femto-cpu` are not `serve` CLI flags (use env). 7/7 ignored
  GPU tests pass serialized (`--test-threads=1`; parallel opens OOM).
  Pool 4096 not default (leaves <1 GiB at ctx4096; c3072 already 0 evictions
  on Hello16/prompt1). CPU reference remains 4.04 s/tok CLI.

'''
s = s[:i] + femto_new + s[j:]

write(P, s)
print('OPERATIONS round133 updated')
