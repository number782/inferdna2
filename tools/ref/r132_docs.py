def read(p):
    return open(p, encoding='utf-8').read()


def write(p, s):
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rw(p, pairs):
    s = read(p)
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    write(p, s)


def rline(p, needle, new_line):
    s = read(p)
    lines = s.splitlines(True)
    hit = [i for i, l in enumerate(lines) if needle in l]
    assert hit, f'{p}: line not found: {needle!r}'
    nl = '\n' if lines[hit[0]].endswith('\n') else ''
    lines[hit[0]] = new_line + nl
    write(p, ''.join(lines))


def rbetween(p, start, end, new):
    s = read(p)
    i = s.index(start)
    j = s.index(end, i + len(start))
    write(p, s[:i] + new + s[j:])


# ================================================================== README
rline('README.md', '| Qwen3-30B-A3B |',
      '| Qwen3-30B-A3B | `models\\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB, profile auto-load) | Vulkan MoE streaming | Mature; ~33 ms/step; 26–28 tok/s 64-gen; **default `--expert-cache-mib 6144` since r132** (IQ3 68–69 slots; Q4_K_M auto-caps 41; ids identical; −3–4 %/step) |')
rline('README.md', '| Muse-Glimmer-1.5-30B |',
      '| Muse-Glimmer-1.5-30B | `S:\\qwen4\\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), GPU verify/prefill opt-in | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r131/r132 `INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms; prefill gate m≤16** |')
rline('README.md', '| Qwen4-35B-A3B (`qwen4exp`) |',
      '| Qwen4-35B-A3B (`qwen4exp`) | `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse; **r132 `INF_QWEN4_BATCH` default ON for prompts ≥24 tokens** (2058 46.3 s; −7–8 % quiet, 4096 −7.1 % r130; r131 QSA/mHC attempts slower → reverted) |')
rw('README.md', [
    ('  `INF_QWEN4_BATCH=1` layer-major B=16 prefill (round 130,\n  default off; GDN qkv/ssm_out batched; 2058 −7.8 %, 4096 −7.1 %; r131\n  QSA-projection/mHC batch attempts were +2.2–2.7 s slower → reverted);',
     '`INF_QWEN4_BATCH` layer-major B=16 prefill (round 130; GDN qkv/ssm_out\n  batched; **round 132 default ON for prompt chunks ≥24 tokens**, `=0` off,\n  `=1` forces; device-local batch scratch; 2058 46.3 s vs off 56.0 in a\n  loaded same-window run, −7–8 % quiet, 4096 −7.1 % r130; identical greedy;\n  short prompts <24 stay token path; r131 QSA/mHC attempts were +2.2–2.7 s\n  slower → reverted; `INF_QWEN4_BATCH_DEBUG=1` logs policy);'),
    ('- **Qwen3-30B cache:** `--expert-cache-mib 6144` gives 69–70 slots/layer and\n  −3–4 % decode step vs default 5632/65 (round 130; identical ids);\n  `INF_MOE_CACHE_FIT=1` auto-fits to the device budget (opt-in, default off;\n  leaves little free VRAM); load-time tradeoff documented in OPERATIONS.',
     '- **Qwen3-30B cache:** **default `--expert-cache-mib 6144` since round 132**\n  (CLI + serve); IQ3_XXS 68–69 slots/layer, −3–4 % decode step vs old 5632/65\n  (r130; identical ids); Q4_K_M auto-caps to 41 slots (vs 40; −6.7 % misses,\n  −4.5 % upload, identical ids; r132); `INF_MOE_CACHE_FIT=1` stays opt-in\n  auto-fit (default off; 6144 reaches the same slots with fewer failed\n  allocs); load-time/Q4-IO caveats in OPERATIONS.'),
    ('- **femto GPU (round 131):** `--femto-gpu` on `run`/`chat` or\n  `INF_FEMTO_GPU=1` (serve via env; default off, falls back to CPU if GPU\n  init/alloc fails); LRU expert-slice cache `INF_FEMTO_GPU_EXPERT_MB` (default\n  min(free−384 MiB, 2048 MiB) → 1232 slots/2046 MiB here; 3072 MiB tested).\n  Hello 16/16 and prompt1 8/8 exact; 143–145 ms/tok vs 287 ms r130 and\n  4.04 s/tok CPU CLI; 79.7 % cache hits, upload 129.6 MB/tok (−80.6 %);\n  snapshots replay; `INF_FEMTO_GPU_TRACE`/`INF_FEMTO_GPU_CACHE_TRACE`.',
     '- **femto GPU (rounds 131–132):** `--femto-gpu` on `run`/`chat` or\n  `INF_FEMTO_GPU=1` (serve via env; default off, falls back to CPU if GPU\n  init/alloc fails); LRU expert-slice cache `INF_FEMTO_GPU_EXPERT_MB` (default\n  min(free−384 MiB, 3072 MiB) → **1849 slots/3071 MiB** here; 0 ⇒ min 8 slots;\n  alloc failure halves+retries and was exercised live). **Hello 16/16 and\n  prompt1 8/8 exact; 121.2–123.5 ms/tok Hello16** (vs 145.0 r131), prompt1\n  97.4–100.0 (vs 181.6), default ctx4096 Hello4 119.1 (vs 132.9); merged\n  phase2(i)+phase1(i+1) submit + direct-mapped host meta; 79.7 % hits, upload\n  129.6 MB/tok; per-visit 8/8-hit 1.31 ms; snapshots replay;\n  `INF_FEMTO_GPU_TRACE`/`INF_FEMTO_GPU_CACHE_TRACE`.'),
    ('- **Muse GPU verify/prefill (round 131):** `INF_MUSE_GPU_VERIFY=1` runs\n  offloaded layers\' verify matmuls (+ head) on GPU (DFlash/prompt-lookup\n  chunks m≤16); `INF_MUSE_GPU_PREFILL=1` for prompt chunks m≤64 (short prompts\n  win, p2 neutral/slower); opt-in, default off. p2 DFlash k14: verify\n  1883→1368 ms (−27 %), 16-gen 2651→2196 ms (−17 %); greedy ids identical on p2\n  n16/n24/n32 + prompt-lookup; short-prompt prefill −22 %; near-tie caveat —\n  keep opt-in (docs/MODELS/muse.md).',
     '- **Muse GPU verify/prefill (rounds 131–132):** `INF_MUSE_GPU_VERIFY=1` runs\n  offloaded layers\' verify matmuls (+ head) on GPU (DFlash/prompt-lookup\n  chunks m≤16); `INF_MUSE_GPU_PREFILL=1` GPUs prompt chunks **m≤16 by default**\n  (`INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131 all chunks); opt-in, default\n  off. Back-to-back r132 on the 55-tok p2: verify **1916→1351 ms (−29.5 %)**,\n  16-gen **2729→2163 ms (−20.7 %)**; prompt-lookup 2927→2391 ms; short\n  prefill 1401.7→1157.1 (−17.4 %); p2 55-tok stays CPU; ids identical on p2\n  n16 + prompt-lookup; short-prompt DFlash near-tie caveat → keep opt-in. The\n  r132 LDS/SoA GEMM variant was parity-clean but not a reliable win → reverted\n  (docs/MODELS/muse.md).'),
    ('non-streaming `logprobs`/`top_logprobs` (chat; `logprobs: N` for completions),\n`response_format: {"type":"json_object"}` constrained JSON-object decoding and\n`response_format: {"type":"json_schema"}` schema-constrained decoding for a\ndocumented subset (round 129; byte/NFA grammar + token mask; streaming;\norder-preserving properties; syntax/schema-constrained, no general JSON Schema),',
     '`logprobs`/`top_logprobs` (non-streaming and **streaming since round 132** for\nchat and completions baseline path; `logprobs: N` for completions; streaming\nentries one per generated token, identical to non-stream),\n`response_format: {"type":"json_object"}` constrained JSON-object decoding and\n`response_format: {"type":"json_schema"}` schema-constrained decoding for a\ndocumented subset (round 129; **round 132 adds `const`, `minLength`/`maxLength`\n(Unicode code points), exact-decimal `minimum`/`maximum`/`exclusiveMinimum`/\n`exclusiveMaximum` (draft-07 + boolean draft-04), `minProperties`/`maxProperties`**;\nbyte/NFA grammar + token mask; streaming; order-preserving properties;\nschema-constrained, no general JSON Schema),'),
    ('token-id history (round 131; `INF_TOKEN_HISTORY=0` disables) splices exact\ngenerated content ids when the template renders assistant history verbatim;\nmeasured `cached_tokens` delta was 0 on canonical generations (Qwen4 43→43,\nQwen3 21→21) — it only helps non-canonical tokenizations; Qwen3 non-think\'s\nthink scaffold is not part of history rendering. Full details and',
     'token-id history (round 131; `INF_TOKEN_HISTORY=0` disables) splices exact\ngenerated content ids when the template renders assistant history verbatim;\ncanonical generations show delta 0 (Qwen4 43→43, Qwen3 21→21), but a forced\nnon-canonical Qwen4 turn (`logit_bias` `"is"`×24 → 24 ids vs 12 re-encoded)\ngave **cached 36→59 (+23), new 33→22, identical output** (round 132 demo);\nQwen3 non-think\'s think scaffold is not part of history rendering. Full details and'),
])
rline('README.md', '| Qwen3-30B-A3B IQ3_XXS |',
      '| Qwen3-30B-A3B IQ3_XXS | ~33 ms/step; **30.4 ms/step / 14.6 misses/tok** at 128-gen with 6144 MiB cache (r130; 31.3/18.9 at 5632); **6144 default since r132**; Q4_K_M auto-caps 41 slots (misses −6.7 %, ids identical) | p2 70–160 tok/s prefill with profile; expert misses ≈ PCIe-bound |')
rline('README.md', '| Muse-Glimmer-1.5-30B IQ3_XXS |',
      '| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14 accepted; **r131/r132 `INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms; prefill GPU gate m≤16** |')
rline('README.md', '| Qwen4-35B-A3B IQ3_XXS |',
      '| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 52.6 s prefill / 32.7 ms/step; 4096-tok ctx8192: 104.8 s / 30.2 ms/step (r128 rows on; 109.2 s / 31.4 rows-off); 8000: 213.3 s / 32.2 ms; 16000: 451.8 s / 34.5 ms; 32000: 1026.5 s / 41.2 ms; **r130 batch: 2058 46.6 s, 4096 96.6 s (−7.8/−7.1 %); r132 default ON ≥24 tokens: same-window 2058 56.0→46.3 s (loaded); r131 QSA/mHC attempts slower → reverted** |')
rline('README.md', '| femto-mini-1.0_26B PTQ1_0 |',
      '| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads; in-run 1.44 s/token); **GPU `--femto-gpu` ~121–124 ms/token r132** (Hello16; prompt1 97–100 ms/tok; default ctx Hello4 119.1; pool 3072 MiB/1849 slots; 79.7 % hit; Hello 16/16 + prompt1 8/8 exact; opt-in) | prompt1 5 tok ~14.5 s warm, ~125 s cold (5.76 GiB read); GPU upload 129.6 MB/tok, 0 evictions at 3072 MiB |')

# ================================================================== OPERATIONS
rw('docs/OPERATIONS.md', [
    ('- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget\n  (default 5632, auto-capped to fit; qwen35moe uses `INF_Q35MOE_CACHE_MB`,\n  default 4096). **Round-130 tuning (Qwen3-30B IQ3_XXS):** 6144 MiB fits\n  69–70 slots/layer (vs 65 at 5632) and gives 36.2→34.8 ms/step at 24-gen\n  (40.9→36.0 misses/tok) and 31.3→30.4 ms/step at 128-gen (18.9→14.6\n  misses/tok), identical greedy ids; exact slot count depends on the live\n  budget (6144→69–70). Load time is ~0.4–0.9 s higher and very short runs can\n  be net slower in wall time; sustained decode/serve reuse benefits. Protect/\n  preload/prefill-scoring changes gave no gain (protect `slots/8` optimal;\n  full preload best). `INF_MOE_CACHE_FIT=1` raises the request to the current\n  budget fit (≤ one slot/expert) automatically — **opt-in, default off**\n  (untested on Q4_K_M/ERNIE; leaves little free VRAM under pressure).',
     '''- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget
  (**default 6144 since round 132**; auto-capped to fit; qwen35moe uses
  `INF_Q35MOE_CACHE_MB`, default 4096). **Round-130 tuning (Qwen3-30B
  IQ3_XXS):** 6144 MiB fits 69–70 slots/layer (vs 65 at 5632) and gives
  36.2→34.8 ms/step at 24-gen (40.9→36.0 misses/tok) and 31.3→30.4 ms/step at
  128-gen (18.9→14.6 misses/tok), identical greedy ids; exact slot count
  depends on the live budget (68–69 under r132's co-tenant load). **Round-132
  default validation:** CLI and serve defaults flipped to 6144. IQ3_XXS:
  68–69 slots (2–3 failed allocs at 71/70/69), 36.0–37.4 misses/tok, upload
  2333–2425 MB (vs 2671 at 5632), ids identical. **Q4_K_M** (`models\\Qwen3-30B-A3B-Q4_K_M.gguf`,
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
  run in a non-default config.'''),
    ('- **Assistant token-id history (round 131):** chat requests remember exact',
     '''- **Assistant token-id history (round 131; round-132 positive demo):** chat requests remember exact'''),
    ('  recorded ids spliced contiguously. Qwen3 non-think\'s think scaffold is not\n  part of history rendering (no extension there).',
     '''  recorded ids spliced contiguously. **Round-132 non-canonical demo (Qwen4):**
  turn 1 `logit_bias {"284":25}` (`"is"` token)×24 at temp 0.6 seed 1 gives
  content `"is"×24` — generated ids 24, canonical re-encode 12
  (`record ids=24 reencode=12 equal=false`). Turn 2 with that assistant
  content: ON prompt 81 / cached **59** / new 22 vs OFF prompt 69 / cached
  **36** / new 33 — **+23 cached tokens**, identical turn-1 and turn-2 output
  (`The capital of Italy is Rome.`). Qwen3 non-think does not benefit
  (`cached=21` ON/OFF even with `overrides=1`) because its generation prompt
  has the think scaffold that history rendering omits; Qwen4 effort-off is the
  beneficiary. Canonical generations remain delta 0. Details
  [token_history_r132.md](../tools/ref/token_history_r132.md).'''),
    ('- **Logprobs (round 121):** chat accepts `logprobs: true` and optional\n  `top_logprobs: 0..20`; completions accepts `logprobs: N` (0 = off; N top\n  alternatives). Non-streaming only: `stream: true` + logprobs returns 400\n  (`logprobs is not supported with stream=true`). Chat response\n  `choices[0].logprobs = {"content":[{token, logprob, bytes:null,\n  top_logprobs:[{token, logprob, bytes:null}]}]}`; completions response\n  `choices[0].logprobs = {"tokens":[...], "token_logprobs":[...],\n  "top_logprobs":[{token: logprob}]}`. Values are log-softmax of the **raw\n  model logits** (before temperature/penalties), so a greedy top-1 logprob\n  need not be 0 (e.g. Qwen4 `The` = −0.0741); `bytes` is always `null`.\n  Speculative decoding + logprobs is rejected (`--spec off` required).',
     '''- **Logprobs (round 121; streaming round 132):** chat accepts `logprobs:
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
  clamp/stop/emoji + 400s; plain streams unchanged).'''),
    ('  Restores ~16 ms, saves ~37–47 ms.',
     '  Restores ~16 ms, saves ~37–47 ms.'),
    ('- **Not implemented:** general JSON Schema beyond the documented subset\n  (arbitrary property order, regex/numeric/length constraints, `$ref`, unions),\n  arbitrary grammar / tool-call grammar, incremental tool-call deltas,\n  `tool_choice` enforcement, streaming logprobs, multi-user auth/rate limiting.\n  `json_object` (round 123), `json_schema` subset (round 129), `tools`/\n  `tool_calls` non-stream + buffered stream (rounds 126/127) and `logit_bias`\n  (round 127) are supported (see above).',
     '''- **Not implemented:** general JSON Schema beyond the documented subset
  (arbitrary property order, `pattern`/`format`/`multipleOf`/`uniqueItems`/
  `oneOf`/`anyOf`/`$ref`/unions, tuple items, schema-valued
  `additionalProperties`), arbitrary grammar / tool-call grammar,
  `tool_choice` enforcement (`required`/named), `n>1` streaming (and
  `n>1`+stream+logprobs), `echo`/prompt logprobs, spec+logprobs, multi-user
  auth/rate limiting. `json_object` (round 123), `json_schema` subset (round
  129 + round-132 `const`/length/numeric-range/property-count constraints),
  `tools`/`tool_calls` non-stream + **incremental** stream (rounds 126/127/131),
  `logit_bias` (round 127), `n` choices (round 130) and streaming logprobs
  (round 132) are supported (see above).'''),
    ('- `INF_QWEN4_BATCH=1` — round-130 layer-major batched prefill (B=16,\n  remainder m<B same path; default **off**; `0`/unset = token path). Batches\n  GDN `attn_qkv_gate` + `ssm_out` over rows in one ring command buffer per\n  layer/chunk with per-row mHC/beta_alpha/conv/delta/router/routed-MoE/combine;\n  QSA layers + PLE stay per row; snapshots clamp chunks to boundaries and\n  match token output. Greedy A/B identical: 32 ids 1,127.7→1,062.7 ms\n  (−5.8 %); 2058 50,600.1→46,631.7 ms (**−7.8 %** prefill, wall 62.15→58.02 s);\n  4096 ctx8192 103,975.5→96,628.3 ms (**−7.1 %**, wall 116.03→108.03 s);\n  decode unchanged. Requires GPU MoE+QSA+PLE, single PLE layer, `!trace`,\n  fits ctx; otherwise silently token path. `INF_QWEN4_BATCH_DEBUG=1` logs the\n  eligibility check.',
     '''- `INF_QWEN4_BATCH` — layer-major batched prefill (B=16, remainder m<B same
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
  wq+wo re-attempt (needs device-local QSA prep input path / BF16 batch GEMM).'''),
    ('  `INF_MUSE_GPU_VERIFY=1` (DFlash/prompt-lookup verify chunks m≤16: offloaded\n  layers\' 8 matmuls + head on GPU), `INF_MUSE_GPU_PREFILL=1` (prompt chunks\n  m≤64), `INF_MUSE_GPU_CHUNK_PROF=1` stage timers. Default/off allocates no\n  new buffers.',
     '''  `INF_MUSE_GPU_VERIFY=1` (DFlash/prompt-lookup verify chunks m≤16: offloaded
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
  this window).'''),
    ('  `min(free−384 MiB, 2048 MiB)` → 1232 slots/2046 MiB here; 0 ⇒ min 8 slots;\n  3072 MiB tested = 1849 slots; alloc failure halves+retries);\n  `INF_FEMTO_GPU_TRACE=1` per-layer timings, `INF_FEMTO_GPU_CACHE_TRACE=1`\n  per-token hits/upload/evictions. GPU snapshots unsupported (session replays;',
     '''  `min(free−384 MiB, 3072 MiB)` → **1849 slots/3071 MiB** here since round
  132 (ctx64 free 6525; default ctx4096 free 5013 → 3072, ~1.9 GiB left;
  0 ⇒ min 8 slots; 4096 not default); alloc failure halves+retries (exercised
  live: 1849→924 slots under co-tenant VRAM pressure); `INF_FEMTO_GPU_TRACE=1`
  per-layer timings, `INF_FEMTO_GPU_CACHE_TRACE=1` per-token hits/upload/
  evictions. Round-132 speed: `phase2(i)+phase1(i+1)` merged into one submit
  and router meta direct-mapped host-visible (`HOST_CACHED`), 8/8-hit visit
  1.97→1.31 ms (mixed-tree base; r131 quiet was 1.7 ms); Hello16 121.2–123.5
  ms/tok vs 145.0 r131, prompt1 97.4–100.0 vs 181.6, default ctx Hello4 119.1
  vs 132.9; 0 evictions at 3072 (vs 16/10 at 2048). GPU snapshots unsupported (session replays;'''),
])

# json_schema / history lines earlier were replaced by exact pairs above; patch JSON schema block:
rw('docs/OPERATIONS.md', [
    ('- **Schema-constrained JSON (round 129):** `response_format: {"type":',
     '- **Schema-constrained JSON (round 129; extended round 132):** `response_format: {"type":'),
    ('  root/nested `object` or `array`/`string`/`number`/`integer`/`boolean`/`null`;\n  object `properties` (ALWAYS emitted in schema declaration order),\n  `required`, boolean `additionalProperties` (extras never emitted); array\n  single `items`, `minItems`/`maxItems` (unbounded if absent); `enum` of\n  scalar string/number/bool/null values (canonical JSON; escape-equivalent keys\n  or enum values rejected); `title`/`description` ignored. `required` absent =>\n  all declared props are mandatory (documented deviation); optional props under\n  `required` may be skipped in order. Rejected **400** (clear\n  `response_format.json_schema.schema:` message): `oneOf`/`anyOf`/`allOf`/\n  `not`/`$ref`/`$defs`/`format`/`pattern`/numeric/length/`uniqueItems`/`const`/\n  `nullable`/tuple items/schema-valued `additionalProperties`/unknown keywords;\n  missing `type`; array without `items`; enum+object/array; nesting >32;\n  missing/null/invalid wrapper. Also 400: `tools`+json_schema,\n  `logprobs`+json_schema, `stop`/`stop_token_ids`+json_schema; greedy\n  `--spec`+schema => 500 `--spec off` error (same convention as `json_object`;\n  non-greedy `--spec prompt` works). No trailing whitespace after the completed\n  root in schema mode (EOS/EOT only; avoids completions looping), leading\n  whitespace between tokens allowed. Live Qwen3-0.6B Q4: basic\n  `{\\n  "capital": "Paris",\\n  "country": "France",\\n  "population": 67000000\\n}`;\n  order `country,capital,population`; nested array/enum/optional object; enum\n  `{"sentiment":"positive","confidence":1}`; optional skip; completions and\n  streaming finish `stop`; 20 bad-schema/wrapper 400s; regressions\n  `json_object`/text unchanged. Limits: fixed declaration order, canonical\n  keys/enums, no `format`/`pattern`/numeric/length etc.; same value-layer gaps\n  as `json_object` (raw UTF-8/surrogates/f64 overflow not validated).',
     '''  root/nested `object` or `array`/`string`/`number`/`integer`/`boolean`/`null`;
  object `properties` (ALWAYS emitted in schema declaration order),
  `required`, boolean `additionalProperties` (extras never emitted); array
  single `items`, `minItems`/`maxItems` (unbounded if absent); scalar `enum`
  and **`const`** (round 132; scalar only, canonical JSON bytes; `const`+`enum`
  intersects; escape-equivalents rejected); **`minLength`/`maxLength`**
  (round 132; Unicode code points, raw UTF-8 / simple escapes / `\\uXXXX` /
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
  gaps as `json_object` (raw UTF-8/surrogates/f64 overflow not validated).'''),
])

# ================================================================== ARCHITECTURE
rw('docs/ARCHITECTURE.md', [
    ('  with prompt/completion token counts; non-streaming `logprobs`/`top_logprobs`\n  (raw-logit log-softmax; streaming logprobs unsupported); constrained JSON\n  object mode (`response_format: json_object`; `json_grammar.rs` byte FSM +\n  per-state allowed-token cache masks logits before sampling; EOS/EOT only after\n  the root object closes; streaming supported); round-129 schema mode compiles\n  `json_schema` subset to an order-preserving byte NFA (required/optional\n  props, types, enums, arrays) sharing the same allowed-token mask cache; OpenAI `tools`/`tool_choice`',
     '  with prompt/completion token counts; `logprobs`/`top_logprobs` non-streaming\n  and **streaming since round 132** (raw-logit log-softmax; chat content entries\n  / completions tokens+token_logprobs+top_logprobs per chunk via `StreamText`\n  buffering one entry per generated token; shared entry builders with the\n  non-stream path); constrained JSON\n  object mode (`response_format: json_object`; `json_grammar.rs` byte FSM +\n  per-state allowed-token cache masks logits before sampling; EOS/EOT only after\n  the root object closes; streaming supported); round-129 schema mode compiles\n  `json_schema` subset to an order-preserving byte NFA (required/optional\n  props, types, enums, arrays, minItems/maxItems; **round 132:** scalar\n  `const`, `minLength`/`maxLength` in Unicode code points, exact-decimal\n  `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` (numeric + draft-04\n  boolean), `minProperties`/`maxProperties`, exact prefix-reachability pruning)\n  sharing the same allowed-token mask cache; OpenAI `tools`/`tool_choice`'),
    ('  sentinels; `Tokenizer::encode_with_overrides` splices recorded generated\n  content ids; qwen3*/qwen35*/qwen4exp/ernie only; live cached delta 0 on\n  canonical generations); sampling',
     '  sentinels; `Tokenizer::encode_with_overrides` splices recorded generated\n  content ids; qwen3*/qwen35*/qwen4exp/ernie only; live cached delta 0 on\n  canonical generations, +23 cached on a forced non-canonical Qwen4 turn); sampling'),
])

# ================================================================== qwen3.md
rw('docs/MODELS/qwen3.md', [
    ('- `--expert-cache-mib 5632` (auto-capped to fit VRAM; minimum ~1130 MiB);',
     '- `--expert-cache-mib 6144` (default since round 132; auto-capped to fit VRAM; minimum ~1130 MiB);'),
    ('- **30B expert cache:** default `--expert-cache-mib 5632`, auto-fitted to the VRAM budget; 36–37 slots/layer on this card for Q4_K_M (1.17 MiB slots); IQ3_XXS auto-fit la',
     '- **30B expert cache:** default `--expert-cache-mib 6144` since round 132 (was 5632), auto-fitted to the VRAM budget; IQ3_XXS 68–69 slots/layer; Q4_K_M auto-caps to 41 slots (2.92 MiB slots; r132; 40 at 5632); r130 IQ3 timing: 36–37 slots/layer was the old 3500–4096 range; IQ3_XXS auto-fit la'),
])
# append r132 cache paragraph to qwen3 cache bullet (line 74-75 area):
s = read('docs/MODELS/qwen3.md')
anchor = '- **Round-130 cache tuning (IQ3_XXS, 29-token prompt, greedy):**'
i = s.index(anchor)
j = s.find('\n- ', i + len(anchor))
assert j != -1
add = ('\n- **Round-132 default validation (6144 default; Q4_K_M added):** CLI `--expert-cache-mib`\n  default and serve default are now **6144 MiB**; `INF_MOE_CACHE_FIT` stays\n  opt-in. IQ3_XXS: 68–69 slots (2–3 failed allocs at 71/70/69), 36.0–37.4\n  misses/tok, upload 2333–2425 MB vs 2671.5 at 5632, ids identical to r126/\n  r130 baseline. Q4_K_M (`models\\Qwen3-30B-A3B-Q4_K_M.gguf`, 16.35 GiB pageable\n  arena): 40 slots at 5632 → **41 slots at 6144** (43 requested, 2 fails),\n  misses 50.04→46.7/tok (−6.7 %), upload 6753.6→6452.2 MB (−4.5 %), engine hit\n  74.2→75.0 %, ids identical. Q4 decode timing is IO-confounded (142–146\n  ms/step in fast windows vs 646–813 when the arena pages out; expected\n  ~142–150 at 41 vs ~145–152 at 40 slots); Q4 one-shot wall is dominated by\n  the 39–145 s arena preload. `INF_MOE_CACHE_FIT=1`: raises 65→73 (4 fails)\n  IQ3 / 40→44 (3 fails) Q4, lands 69 / 41 slots — same stats, more failed\n  allocs → stays opt-in. Near-tie caveat for long runs (r130: one token-102\n  flip at 128-gen in a non-default config; all 24-gen runs + r132 10/10 runs\n  matched ids). Report [qwen3_cache_r132.md](../../tools/ref/qwen3_cache_r132.md).')
s = s[:j] + add + s[j:]
write('docs/MODELS/qwen3.md', s)

# ================================================================== qwen4.md batch bullet
rbetween('docs/MODELS/qwen4.md',
         '- **Batched prefill (round 130 e2e, default off; r131 attempts negative):**',
         '- **QSA GPU limit**:',
         '''- **Batched prefill (round 130 path; r132 default-on; r131 attempts negative):** `INF_QWEN4_BATCH` layer-major B=16 path (`Qwen4Cpu::prefill`/`prefill_with_snapshots`; **round-132 default policy:** unset/empty → ON for prompt chunks **≥24 tokens**, `0`/`off`/`false`/`no` → forced off, any other non-empty (e.g. `1`) → forced on regardless of length; still requires GPU MoE+QSA+PLE, single PLE layer, `!trace`, fits ctx; debug `INF_QWEN4_BATCH_DEBUG=1` prints `policy: mode=default|off|forced on=… ids=… default_min=24`). Per chunk: initial residuals staged in `batch_res[16]`, one ring command buffer per layer; **GDN layers** batch `attn_qkv_gate` (hidden→12288) and `ssm_out` (4096→hidden) over rows via `record_batch_proj`, with per-row mHC/`beta_alpha`/`q35_conv`/`q4_delta_gnorm`/router/routed-MoE/combine; **QSA layers** and the **PLE layer** stay per row; final row of the final chunk skips its MoE combine so `finish_head` matches the token path; snapshots clamp chunks to `snap_after` boundaries; remainder `m<16` same path. **Round-132 device-local scratch:** `batch_x`/`batch_o` moved from host-visible to device-local (`alloc_f32(..., false)`); new `batch_x_host`/`batch_o_host` (+1.31 MiB) serve only the public `batch_gemm`/`batch_project` API (upload→copy→GEMM→copy→download + barriers), so the e2e row staging/batched GEMMs stay on device. Greedy results identical: r130 quiet A/B 32 ids 1,127.7→1,062.7 ms (−5.8 %); **2058 50,600.1→46,631.7 ms (−7.8 %; 40.7→44.1 tok/s; wall 62.15→58.02 s)**; **4096 ctx8192 103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged. **r132 same-window 2058 ctx8192** (14:57–15:01, greedy, all `" The capital"`): off (`=0`, 70.9 s cold load) **56,021.2 ms** / default (11.9 s load) **46,284.9 ms (44.5 tok/s)** / forced `=1` **46,284.4 ms**; the loaded off inflates the ratio (−17.4 %), expected quiet gain −7–8 %; batch absolute ≈ r130 batch, so device-local scratch is neutral-to-small, not a proven extra win. **Short default policy:** 8/16 ids token path (texts `. The`/`.` equal explicit-off), 24/32 batch (` Paris.`; 895.4 vs 946.7 ms, 1068.8 vs 1144.3 ms, different windows, directional only); threshold 24 from clean r130 sweep 5 +5.2 %, 8 +2.0 %, 12 +1.0 %, 16 −4.2 %, 24 −2.4 %, 32 −0.9 % noisy (earlier 32 −5.8 %). **Round-131 attempts (reverted; files byte-identical to r130 then):** QSA-projection batching only (2058 off 51,057.0→on 50,018.0 ms, +2.67 s worse than r130 batch; 32 ids 1,076.7 vs 1,144.6); QSA + true batched mHC (4 `mhc_*_batch` shaders; 50,767.4→49,582.8 ms, +2.23 s worse); both exact. Why: QSA `idx_q/idx_k/wk/wv` are BF16 on all 10 layers → only `wq`+`wo` batchable; host-visible `batch_o` staging + 5×16 copies/barriers + per-row mixed/qsa_attn copies exceed savings; mHC down `[8192→260]` Q8_0 has 9 WGs low occupancy + per-row copies. Next: device-local QSA prep input path + BF16 batch GEMM for qsa wq+wo, dedicated multi-row mHC-down kernel/row-strided offsets, grouped/async MoE. Not re-run r132: 4096 (r130 −7.1 % stands), snapshot restore with default-on batch (2058 runs created snapshots without error), Qwen4 cache-slot tuning (auto 90/4060 MiB). Reports [qwen4_batch_r132.md](../../tools/ref/qwen4_batch_r132.md), [qwen4_batch_r131.md](../../tools/ref/qwen4_batch_r131.md), [qwen4_batch_e2e_r130.md](../../tools/ref/qwen4_batch_e2e_r130.md).
- **QSA GPU limit**:''')

# ================================================================== femto.md
rline('docs/MODELS/femto.md', '| Backend |',
      '| Backend | **CPU reference** (`FemtoCpu` f32 token-by-token, threaded matvecs; `Runner::FemtoCpu`); **GPU engine** `FemtoGpuForward` + LRU expert-slice cache (rounds 131–132; `--femto-gpu` on `run`/`chat` or `INF_FEMTO_GPU=1`, default off with CPU fallback; **121–123.5 ms/tok Hello16, prompt1 97–100 ms/tok**, pool 3072 MiB/1849 slots, Hello 16/16 + prompt1 8/8 exact); GPU snapshots unsupported (session replays) |')
rline('docs/MODELS/femto.md', '| Status |',
      '| Status | Phase-1 reference, validated against a locally patched llama.cpp oracle: greedy ids exact prompt1 **8/8**, "Hello" **16/16**, chat start exact; first-step logits r=0.99997. **Round-131 GPU engine (opt-in):** LRU expert-slice cache + Runner/CLI wiring; ~143–145 ms/tok. **Round-132 GPU speed round:** merged `phase2(i)+phase1(i+1)` submit + direct-mapped host meta + default pool 3072 MiB; **121.2–123.5 ms/tok Hello16** (−15–16 % vs r131 145.0), prompt1 97.4–100.0 (−45–46 % vs 181.6), default-ctx Hello4 119.1 (−10.4 % vs 132.9); 8/8-hit visit 1.31 ms; 7/7 ignored GPU tests + alloc-fallback exercised live; Hello 16/16 + prompt1 8/8 + ctx4096 Hello4 exact. Default CPU path unchanged; snapshots CPU-only; no serve default, vision, or Inkling parser |')
rw('docs/MODELS/femto.md', [
    ('- **Arcan / Maya confirm semantics, not formats:**',
     '''- **Round-132 GPU speed round:** (1) router meta is now a direct-mapped `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` buffer (`femto_mk_f32_host`/`read_f32_host`) — no per-visit staging alloc/transfer/submit (was 0.58 ms/visit); (2) `phase2(i)` and `phase1(i+1)` merged into one command buffer/submit (`pending_phase2`; `layer()` leaves phase 2 open, next `layer()` appends phase 1, `forward()` flushes before prelude copy/pass bank copies/postlude/head; barrier after final `rec_add`); (3) default pool cap 2048→**3072 MiB** (`min(free_after_arena−384, 3072)` → **1849 slots/3071 MiB**, ctx64 free 6525, default ctx4096 free 5013 → ~1.9 GiB left; c3072 0 evictions on Hello16/prompt1 vs 16/10 at c2048; 4096 not default); (4) token-stage trace (`emb= layers= out+head= read= total=`) only with `INF_FEMTO_GPU_TRACE=1`. **Results:** Hello16 **1,938.5 ms/16 = 121.2 ms/tok** (prompt 274.6, decode avg 129.2) and 1,976.6 ms/16 = 123.5 (vs r131 2,320.4/145.0: −15.2 to −16.4 %); prompt1 8 **778.8 ms/8 = 97.4 ms/tok** (prompt 963.6, decode avg 111.3) and 800.2/8 = 100.0 (vs r131 1,452.8/181.6: −44.9 to −46.4 %; r131 had 10 evictions/87.5 misses/tok); default ctx4096 Hello4 **476.6 ms/4 = 119.1 ms/tok** vs r131 531.5/132.9 (−10.4 %). Trace (mixed-tree `r132_target` base, structural only): 8/8-hit visits **1.97→1.31 ms** (rec1 .03 + sub1 .75 + meta .58 + phase2 .60 → sub1 1.21 + rec2 0; ×48 ≈ −32 ms/tok floor); upload>0 4.68→4.02; upload ~2.83 unchanged; r131 quiet visit was 1.7 ms → predicted r132 quiet floor ~1.0–1.1 ms (~48–53 ms/tok). All exact: Hello 16/16, prompt1 8/8, ctx4096 Hello4; `expert_cache_lru_policy` + **7/7 ignored GPU tests pass** incl. forward parity; alloc-fallback exercised live (1849-slot alloc failed under co-tenant VRAM → retried 924 slots, tests passed). No CLI/runner/session edits; not measured: token-stage split (trace timed out on lock), c3072 per-token counters, true-r131 same-window A/B (r132_target was a mixed-tree build, discarded; r131 references used). Report [femto_gpu_r132.md](../../tools/ref/femto_gpu_r132.md).
- **Arcan / Maya confirm semantics, not formats:**'''),
])
rline('docs/MODELS/femto.md', '- **GPU engine is opt-in and has no snapshots/batched visits yet:**',
      '- **GPU engine is opt-in and has no snapshots/batched visits yet:** `--femto-gpu`/`INF_FEMTO_GPU=1` (default CPU reference) runs **121–124 ms/tok** (r132; 1.31 ms/8/8-hit visit under load, predicted ~1.0–1.1 quiet); remaining: embedding + 200k-row Q3_K head + 800 KB logits readback (token-stage split not yet measured quiet), upload ~15–20 ms/tok overlap, pool 4096 for long runs, GPU-side router→gather to drop host meta, wider cache; GPU init-failure fallback implemented and alloc-fallback exercised live; serve-env path not live-tested; GPU snapshots unsupported (replay); no batched prefill. CPU reference remains ~4.04 s/tok CLI (16 threads) / 1.44 s/tok in-run.')

# ================================================================== muse.md
rline('docs/MODELS/muse.md', '| Backend |',
      '| Backend | **CPU AVX2** (mmap weights; Q8_K + IQ3_XXS/Q4_K/Q5_K; default 16 threads) + **Vulkan layer offload** (`--ngl`, default 31 layers + GPU Q5_K head) + GPU attention/VRAM KV for offloaded layers at `ctx ≥ 64`; `--ngl 0` = CPU-only; **round-131/132 opt-in GPU verify/prefill chunk paths** (`INF_MUSE_GPU_VERIFY=1` verify m≤16; `INF_MUSE_GPU_PREFILL=1` prompt m≤16 by default, `INF_MUSE_GPU_PREFILL_MAX` 1..64; default off) |')
rw('docs/MODELS/muse.md', [
    ('- **Where the time goes:**',
     '''- **Round-132 gate + re-validation:** `INF_MUSE_GPU_PREFILL=1` now applies only to prompt chunks **m≤16** (`INF_MUSE_GPU_PREFILL_MAX`, default 16, clamp 1..64; `64` restores r131 all-chunks behavior), so p2's 55-token prompt takes the CPU chunk path (`gpu_layers=0` in stage prof) and the r131 p2 prefill regression no longer applies by default; short m=6 still uses GPU. Back-to-back under `gpu_lock` on the r131 55-token p2 prompt: DFlash k14 OFF→ON verify **1916.0→1350.9 ms (−29.5 %)**, 16-gen **2729.0→2163.4 ms (−20.7 %)**, draft 755.9→752.6 ms, accepted 14/14 both, ids identical and equal r131 `[589,7202,…]`; prompt-lookup k8 n16 gen 2927.1→2391.1 ms, verify 1302.5→1048.3 (ids identical); short-prompt prefill 1401.7→1157.1 ms (−17.4 %, id `[13796]`); p2 prefill 55-tok with gate = CPU path (same code as OFF; measured 4142.7 off vs 4772.4 gated — window noise; `MAX=64` GPU chunk 3711.9 in this window, opposite to r131's +2–5 %, not clean evidence). **LDS/SoA IQ3_XXS GEMM variant** (LDS table staging + dword-aligned rows) was parity-clean (`muse_gemm_iq3_soa_matches_generic`: neq=0/max_diff=0e0 on 4 shapes) but **not a reliable win** at m=15 (verify 1350.9 vs r131 1368, gen 2163.4 vs 2196, ffn 449.3 vs 457.6 — all within noise; chunk 1350.1 vs 1332.6 +1.3 %; wo 50.5 vs 41.9; short-prompt GPU layers 496.4 vs 398.2) → **reverted to the r131 shader** (saved at `scan_work/r132_muse_gemm_iq3_soa_lds.comp`); only the gate landed (`muse_cpu.rs` +14/−2). Not re-run this window: n24/n32 parity, short-prompt DFlash near-tie (r131 caveat stands), chat; both `INF_MUSE_GPU_VERIFY` and `INF_MUSE_GPU_PREFILL` stay **opt-in**. Report [muse_gpu_r132.md](../../tools/ref/muse_gpu_r132.md).
- **Where the time goes:**'''),
])
rline('docs/MODELS/muse.md', '3. **DFlash verify and prompt prefill are CPU by default:**',
      '3. **DFlash verify and prompt prefill are CPU by default:** round-131 opt-in GPU paths (`INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms; `INF_MUSE_GPU_PREFILL=1`: prompt chunks m≤16 by default via `INF_MUSE_GPU_PREFILL_MAX`=16; short prompt −17.4 %; p2 55-tok stays CPU) with identical ids on p2 DFlash n16 + prompt-lookup and 14/14 accepted; short-prompt DFlash near-tie caveat → opt-in; LDS/SoA GEMM variant parity-clean but not a reliable win → reverted; fixed k, f32 draft weights (~11 GiB RAM, ~2.7 s load), no draft-prefix reuse, snapshots CPU-only; GPU IQ3_XXS GEMM ~0.8 TFLOPS is the next lever (next ideas: aligned loads only / 8-token tile / n=32; chunk attention only ~30 ms, CPU 21 layers ~684 ms ≈ GPU 31 layers ~648 ms).')

print('round 132 docs part 1 updated')
