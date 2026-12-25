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
rline('README.md', '| Qwen35-MoE |',
      '| Qwen35-MoE | `S:\\qwen4\\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB) | Vulkan hybrid MoE | Mature; ~39 ms/step (25.7 tok/s); MTP wired; **r134 batched-MTP opt-in tested net slower** (P1 +3.7 %, P2 +22.7 %, P3 −7.1 %; aggregate +7.6 %) → default sequential MTP unchanged; k-adaptation/resident-MTP/catch-up patch saved (`qwen35_mtp_r134.md`) |')
rline('README.md', '| Muse-Glimmer-1.5-30B |',
      '| Muse-Glimmer-1.5-30B | `S:\\qwen4\\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), **GPU verify default ON since r134** (auto gate + near-tie fallback), GPU prefill opt-in; **r133 packed Q4_K DFlash draft (2.5 GiB RAM)** | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r134 verify default: p2 DFlash n16 gen 1960→1749 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), 19/19 sweep exact**; short prompts (<32 ctx) stay CPU baseline; packed draft draft −22 %/16-gen −8.2 %; prefill gate m≤16 |')

rbetween('README.md', '`response_format: {"type":"json_object"}` constrained JSON-object decoding and', 'sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,',
'''`response_format: {"type":"json_object"}` constrained JSON-object decoding and
`response_format: {"type":"json_schema"}` schema-constrained decoding for a
documented subset (r129/132/133/134; **r134 adds object/array `anyOf`/`oneOf`/
`allOf`** (union machine; oneOf only when branches provably disjoint; object/
array merge of required/additionalProperties/min-max properties/items),
**regex `\\p{...}`/`\\P{...}`** (general categories, scripts, binary props,
Unicode 16 via cached regex-syntax), **`\\b`/`\\B`**, and fixes `not` on object/
array + sibling allOf+anyOf/oneOf to clear 400; `pattern`, `format`,
`multipleOf`, scalar `uniqueItems`, `not` literal exclusion, leading-whitespace
cap 32 bytes; lookaround/backrefs stay 400 with documented blockers; byte/NFA
grammar + token mask; streaming; order-preserving; schema-constrained, no
general JSON Schema; live 54/54 + 16/16 checks),
''')

rw('README.md', [
    ('`stop_token_ids`, `echo` on completions), `n` choices 1..=8',
     '`stop_token_ids`, `echo` on completions incl. **prompt-position logprobs (r134)**: `echo:true`+`logprobs`/`top_logprobs` now 200 with prompt entries — first prompt token null, prompt j≥1 exact log-softmax from a token-by-token replay pass; generated logprobs self-consistent with that pass (greedy tokens/top-1 equal to normal prefill; max Δ 0.036 Qwen3 / 0.002 Qwen4; cost ~10× batched prefill)), `n` choices 1..=8'),
    ('(answers/calls identical ON/OFF; tool sanitize overrides 1/2); think turns\nexcluded as unsafe (Qwen3 strips/relocates think scaffold; Qwen4 high-effort\nreasoning not returned). Qwen3 non-think\'s think scaffold is not part of\nhistory rendering. Full details and',
     '(answers/calls identical ON/OFF; tool sanitize overrides 1/2). **Round-134\nthink turns:** Qwen3/Qwen3-MoE thinking turns now record/replay full raw turn\nids incl. hidden reasoning (runtime-gated by `think_template_compatible`;\nQwen3 live ON cached 168 vs OFF 22; edited/unmatched → canonical fallback);\nQwen4 high-effort and Qwen3.5 remain excluded with template evidence\n(`serve_r134.md`). Full details and'),
])

rbetween('README.md', '- **Muse GPU verify/prefill + packed draft (rounds 131–133):**', '- **Defaults:**',
'''- **Muse GPU verify/prefill + packed draft (rounds 131–134):**
  **Round-134 verify is default ON** (`INF_MUSE_GPU_VERIFY` unset → on;
  `0/off/false/no/empty` → CPU baseline, allocation-free). Auto gate: GPU
  verify only for chunks `start >= 32` by default; explicit `=1` forces all
  chunks; `INF_MUSE_GPU_VERIFY_MIN_CTX` overrides. Near-tie fallback: margin
  threshold **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`, 0 disables) with a
  rollback-journal replay on the CPU-baseline path (plain same-chunk replay
  was measured insufficient). r134: 19/19 sweep exact incl. r131 short-DFlash
  case (`…11698…`); p2 DFlash n16 off 1960.4/1413 ms → default **1748.5/1206
  ms (−10.8 % gen, −14.7 % verify)**, ids identical; forced `=1` exact (1
  fallback, verify2 CPU==GPU maxdiff 0.0); short prompts stay CPU baseline.
  `INF_MUSE_GPU_PREFILL=1` prompt chunks **m≤16 by default**
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64); back-to-back r132 p2 verify
  1916→1351 ms, 16-gen 2729→2163 ms, 14/14 ids identical; prompt-lookup
  2927→2391 ms; short prefill −17.4 %; p2 55-tok stays CPU. **Packed Q4_K
  DFlash draft (r133, automatic):** 2.5 GiB RAM vs ~11; draft 778.6→604.7 ms
  (−22 %), 16-gen 2168→1990 ms (−8.2 %); root A/B base 2177.4 → new
  1789.2/1765.8 ms, 14/14 ids identical. GEMM variants aligned/n32/m8/LDS
  parity-clean but slower/noise → r131 kernel kept. Draft-on-GPU blocked by
  VRAM (1.75 GB > free ~1.2 GB); chunk attention ~30 ms. Reports
  `muse_verify_r134.md`, `muse_gpu_r133.md`.
''')
rw('README.md', [
    ('Pool 4096 not made default (<1 GiB\n  at ctx4096; c3072 already 0 evictions for Hello16).',
     '**r134 64-gen/pool validation:** 64-gen @3072 5771–5905 ms, 217 evictions, ids identical 3×; @3584 (2157 slots) 0 evictions, 5960 ms, same ids (no speed gain); 3840/4096 alloc-fail (`vkAllocateMemory 800232 type=3`); keep 3072, 4096 unsafe (`femto_gpu_r134.md`).'),
])

# perf rows
rline('README.md', '| Qwen35-MoE 35B-A3B IQ3_XXS |',
      '| Qwen35-MoE 35B-A3B IQ3_XXS | 39.0 ms/step (25.7 tok/s) | prompt ~304 ms short; MTP wired (r134 batched-MTP opt-in negative: aggregate +7.6 % slower; default sequential); p2 16-gen ~2.63 s vs llama 4.71 s |')
rline('README.md', '| Muse-Glimmer-1.5-30B IQ3_XXS |',
      '| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14; **r134 verify default: p2 n16 gen 1960→1749 ms, verify 1413→1206 ms (−14.7 %), 19/19 exact; r133 packed draft 2.5 GiB RAM (−22 % draft, −8.2 % 16-gen)**; prefill gate m≤16 |')

# ================================================================== OPERATIONS
rbetween('docs/OPERATIONS.md', '- **Schema-constrained JSON (round 129; r132/r133 extensions):**', '- **Assistant token-id history',
'''- **Schema-constrained JSON (round 129; r132/r133/r134 extensions):**
  `response_format: {"type":"json_schema","json_schema":{"name":str?,"schema":{...},
  "strict":bool?}}` compiles the schema to an order-preserving byte NFA + token
  mask (streaming chat+completions). Supported: root/nested `object`
  (declaration-order emission, `required`, boolean `additionalProperties`),
  `array` (single `items`, `minItems`/`maxItems`), scalar
  `string`/`number`/`integer`/`boolean`/`null`; scalar `enum`/`const`;
  Unicode `minLength`/`maxLength`; exact-decimal numeric bounds (draft-07 +
  draft-04 boolean); `minProperties`/`maxProperties`; **`pattern`** (regex
  subset: literals incl. non-ASCII, `.`, `* + ? {m,n}` ≤64, classes/negated,
  `|`, groups, `^`/`$`, `\\d \\w \\s \\D \\W \\S`, `\\n \\r \\t \\f \\v \\0
  \\xHH \\uHHHH`, escaped metas, **`\\p{...}`/`\\P{...}`** general categories/
  scripts/binary props Unicode 16, **`\\b`/`\\B`**; lookaround/backrefs/flags/
  named groups/`\\p` invalid names/lazy/stacked/`[]` → 400; ≤1024 chars/≤4096
  states); **`format`** date-time/date/time/email/uuid/ipv4/ipv6/hostname;
  **`multipleOf`** exact decimal (0/negative 400; ≤12 sig digits/exp ±12);
  **`uniqueItems`** scalar arrays (objects/arrays 400); **`anyOf`/`oneOf`**:
  scalar literals **or object/array branches** (union machine; `oneOf` only
  when branches provably disjoint, else 400 `may overlap`; mixed literal+
  object+array unions allowed; unconstrained scalar branch 400); **`allOf`**:
  scalar merge or object/array merge (object: property union in first-
  appearance order, recursive property intersection, `required` union,
  `additionalProperties` AND, min/maxProperties tighten; array: items
  intersection, min/maxItems; `anyOf`/`oneOf` branches distributed; closed-
  branch forbidden required property / incompatible property intersection →
  400; no schema-valued `additionalProperties`/`patternProperties`); **`not`**:
  scalar literal exclusion only (object/array/non-literal → 400); **leading
  whitespace cap 32 bytes** in both json_object/json_schema. `title`/
  `description` ignored. Unsupported keywords (400): `$ref`, `$defs`/
  `definitions`, `nullable`, `default`, `examples`, `$schema`, `prefixItems`,
  `contains`, `propertyNames`, `if`/`then`/`else`, `dependent*`, tuple items,
  schema-valued `additionalProperties`, unknown keywords; `const`/`enum`+
  constraints; unsatisfiable bounds/counts; missing `type`; array without
  `items`; nesting >32; invalid wrapper; `anyOf`+`oneOf`; `allOf`+`anyOf`/
  `oneOf`; `not` on object/array; lookaround/backrefs. Also 400: `tools`+
  json_schema, `logprobs`+json_schema, `stop`/`stop_token_ids`+json_schema;
  greedy `--spec`+schema 500 `--spec off`. No trailing whitespace after root.
  **Tests:** json_grammar **58** (46+12), serve **116**; **live r134:**
  `r133_schema_live.py` **54/54** (`r134_schema_live_run.log`) + new
  `r134_schema_live2.py` **16/16** (`r134_schema_live2_run2.log`: object
  anyOf/oneOf/allOf, array anyOf/allOf, `^\\p{L}+$`, `^\\bcat\\b$`, 400
  matrix). Reports `json_schema_r134.md`, `json_schema_r133.md`.
''')

rw('docs/OPERATIONS.md', [
    ('where clearing tool_calls would reorder tool results. Think turns remain\n  excluded (Qwen3 strips/relocates the think scaffold; Qwen4 high-effort\n  reasoning is not returned → raw-id splice would corrupt).',
     'where clearing tool_calls would reorder tool results. **Round-134 think\n  turns:** Qwen3/Qwen3-MoE thinking turns record/replay full raw turn ids\n  incl. hidden reasoning (runtime-gated by `think_template_compatible`;\n  replay at assistant content when current request thinks and content\n  matches exactly; unmatched/edited → canonical fallback; fixes pre-existing\n  Qwen3 plain-template split render error). Qwen3 live: turn1 146 gen,\n  turn2 prompt 188 cached **168** ON vs 22 OFF; edited → cached 22 fallback.\n  **Qwen4 effort-high and Qwen3.5 remain excluded** with template evidence\n  (Qwen4 history emits `assistant\\n thinking` + fixed ` réponse` while\n  generation has reasoning then ` resposta`; Qwen3.5 history strips think\n  scaffold) — `serve_r134.md`.'),
    ('- **`echo` (round 133, completions):** `echo:true` prepends the prompt text\n  (string / first string / decoded token-ids) to each choice\'s `text`, and as\n  the first per-choice chunk in streaming; works with n>1 and stop strings;\n  `usage` counts generated tokens only. `echo:true` + `logprobs`/`top_logprobs`\n  → **400** `echo is not supported together with logprobs (prompt-position\n  logits are not available; omit echo or omit logprobs)`; `echo+logprobs:0`\n  allowed; `echo:false` unchanged. Prompt-position logprobs are **not**\n  implemented (not faked). Live r133: non-stream, stream n=1/n=2, echo+stop\n  (`stop:["Paris"]`), 400 matrix pass.',
     '- **`echo` + prompt-position logprobs (round 134, completions):** `echo:true`\n  prepends prompt text (string / first string / decoded token-ids) to each\n  choice\'s `text`, and as the first per-choice chunk in streaming; works with\n  n>1 and stop strings; `usage` counts generated tokens only. **`echo:true` +\n  `logprobs`/`top_logprobs` is now 200** (was 400): prompt entries + generated\n  entries in `tokens`/`token_logprobs`/`top_logprobs`; first prompt token\n  `null` (token text present); prompt token j≥1 = `log_softmax(logits after\n  prompt[j-1])[prompt[j]]`; `top_logprobs` maps aligned. Implemented by\n  forcing a token-by-token prompt replay (`reuse=0`, `logprobs`-like replay\n  path; batched prefill not used) and then normal generation from the final\n  prompt logits. Generated logprobs are self-consistent with that replay and\n  greedy tokens/top-1 equal normal prefill; numeric drift first 0.003858 /\n  max 0.036059 (Qwen3-0.6B), Qwen4 short 0 / long 0.001982; replay repeat\n  byte-identical; prompt logprobs identical across max_tokens. Cost: 44-tok\n  prompt 28 ms batched vs 278 ms replay (~10×; wall 53→303 ms). `echo+logprobs:0`\n  off; `echo:false` + logprobs generated-only unchanged; `echo` text-only\n  unchanged; chat unaffected; constrained+logprobs and tools+stream+logprobs\n  remain 400. Live r134: A1–A9 + streaming n=1/n=2 echo chunks + kept 400s\n  (`r134_serve_live_root.log`).'),
])

rbetween('docs/OPERATIONS.md', '- **Not implemented / closed:**', 'Typical timings on the dev box',
'''- **Not implemented / closed (round 134):** general JSON Schema beyond the
  subsets above (lookaround/backrefs, schema-valued `additionalProperties`/
  `patternProperties`, tuple items, `not` on objects/arrays, `uniqueItems`
  objects/arrays); arbitrary grammar / tool-call grammar; Qwen4 effort-high
  and Qwen3.5 think-turn history (template scaffold evidence); multi-user
  auth/rate limiting; Qwen4 MTP/DFlash2 (blk.40 464 MiB 41st layer + batched
  verify; no local oracle — research backlog), Qwen4 grouped/async MoE and
  multi-row mHC-down kernel, cache slots >90 (hard u32 4 GiB cap); Muse
  draft-on-GPU (VRAM 1.75 GB > free ~1.2 GB), faster IQ3_XXS GEMM variants
  (all tested parity-clean but slower/noise); Qwen35-MoE batched MTP
  (r134 retry with k adaptation/resident/catch-up still net slower: P1 +3.7 %,
  P2 +22.7 %, P3 −7.1 %, aggregate +7.6 %; patch saved in
  `qwen35_mtp_r134.md`); multi-track donor snapshot sharing (measured:
  restore 14.8 ms / 4.4 % wall → not worth it); prompt-logprob replay cost
  (token-by-token; no batched prompt scoring). Supported now: `json_object`
  (123), `json_schema` subset (129/132/133/134 incl. object/array unions,
  `\\p{...}`, `\\b`), `tools`/`tool_calls` non-stream + incremental stream
  (126/127/131), `tool_choice` enforcement (133), `logit_bias` (127), `n`
  choices non-stream (130) and stream (133), streaming logprobs (132),
  `echo` + prompt-position logprobs (133/134), token history content
  (131/132), Qwen4 tool-call turns (133), Qwen3 think turns (134).
''')

rbetween('docs/OPERATIONS.md', '**Muse**\n', '**Muse vision**',
'''**Muse**
- `INF_MUSE_THREADS` (default all logical CPUs, max 16), `INF_MUSE_BATCH`
  (16), `INF_MUSE_PROF=1`, `INF_MUSE_TILED=0`, `INF_MUSE_TILE_R`,
  `INF_MUSE_ECOQOS=1`, `INF_MUSE_Q8K=0`, `INF_MUSE_GPU_ATTN=0`,
  `INF_MUSE_GPU_ATTN_MIN` (64), `INF_MUSE_GPU_HEAD=0`, `INF_MUSE_ATTN_PAR=0`,
  `INF_MUSE_SILU_PAR=0`. **GPU verify is default ON since r134:**
  `INF_MUSE_GPU_VERIFY` unset/empty → on; `0/off/false/no/empty` → CPU
  baseline (allocation-free). Auto gate: GPU verify only for chunks
  `start >= 32` by default (`INF_MUSE_GPU_VERIFY_MIN_CTX` overrides; explicit
  `=1/on/...` forces all chunks `min_ctx=0`). Near-tie fallback: GPU row
  top1−top2 margin threshold **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`; 0
  disables) triggers a rollback-journal replay on the CPU-baseline path (full
  original token lists + `forward_one` decodes + normal prefill) so CPU-greedy
  is preserved (r131 case: verify2 CPU==GPU maxdiff 0.0, top1 11698 margin
  0.001802; fallback log `[muse-gpu-verify] near-tie fallback: ...`). r134
  19/19 sweep exact; p2 DFlash n16 gen 1960.4→1748.5 ms (−10.8 %), verify
  1413→1206 ms (−14.7 %), ids identical; short prompts (<32 ctx) run CPU
  baseline (near-tie prone, DFlash net loss); forced `=1` exact but slower on
  short near-tie prompts. `INF_MUSE_GPU_VERIFY_DEBUG=1` logs per-chunk
  margins. `INF_MUSE_GPU_PREFILL=1` prompt chunks **m≤16 by default**
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64); `INF_MUSE_GPU_CHUNK_PROF=1` stage
  timers. Packed Q4_K DFlash draft (r133, automatic): 2.5 GiB RAM vs ~11,
  draft −22 %, 16-gen −8.2 %; GEMM variants aligned/n32/m8/LDS parity-clean
  but slower/noise → r131 kernel kept. Draft-on-GPU blocked by VRAM (1.75 GB
  > free ~1.2 GB); chunk attention ~30 ms. Reports `muse_verify_r134.md`,
  `muse_gpu_r133.md`.
- DFlash2: `INF_DFLASH_THREADS`, `INF_DFLASH_PROGRESS=1`,
  `INF_DFLASH_DEBUG=1`.

''')

rw('docs/OPERATIONS.md', [
    ('  Pool 4096 not default (leaves <1 GiB at ctx4096; c3072 already 0 evictions\n  on Hello16/prompt1). CPU reference remains 4.04 s/tok CLI.',
     '  **r134 64-gen/pool validation:** 64-gen ctx128 @3072 gen 5771–5905 ms,\n  217 evictions, 3.43 GB upload, ids identical 3×; @3584 (2157 slots) **0\n  evictions**, 5960 ms, same 64 ids (no speed gain); 3840/4096 pools\n  **alloc-fail** (`vkAllocateMemory size=800232 type=3`) at token 4/load;\n  ctx4096+3072 failed at load in this window (r133 earlier succeeded;\n  co-tenant-sensitive). Keep default 3072; 4096 unsafe. CPU reference remains\n  4.04 s/tok CLI. Report `femto_gpu_r134.md`.'),
    ('  `INF_Q35MOE_GROUP=0` (disable grouped routed MoE).',
     '  `INF_Q35MOE_GROUP=0` (disable grouped routed MoE). **Batched MTP\n  (r134):** not landed — opt-in `INF_Q35MOE_MTP_BATCH=1` patch tested net\n  slower (P1 +3.7 %, P2 +22.7 %, P3 −7.1 %; aggregate +7.6 %; batched verify\n  only wins at block m≥6, batched rollback replay flat 99–128 ms vs 35–40\n  ms/token; default-cache 86 slots cannot fit resident slab + rollback\n  backups → silently degraded); default sequential MTP unchanged; patch\n  saved at `r134_q35mtp/r134_qwen35_mtp_batch.patch`.'),
])

# ================================================================== ARCH
rw('docs/ARCHITECTURE.md', [
    ('- **CLI (`inferdna2-cli`, implemented):**',
     '''- **Round-134 additions (Tier 1):** Muse **GPU verify default-on** with
  auto gate (`start>=32`) + near-tie fallback (margin 0.5) and rollback-journal
  CPU replay (p2 DFlash n16 gen −10.8 %/verify −14.7 %, 19/19 exact; short
  prompts CPU baseline); completions **`echo`+`logprobs` prompt-position
  logprobs** via token-by-token replay (first prompt token null; generated
  logprobs self-consistent, greedy/top-1 equal; max Δ 0.036 Qwen3 / 0.002
  Qwen4); **Qwen3/Qwen3-MoE think-turn raw full-turn history** (ON cached 168
  vs OFF 22; Qwen4 effort-high/Qwen3.5 excluded by template evidence); JSON
  Schema **object/array `anyOf`/`oneOf`/`allOf`**, regex **`\\p{...}`/`\\b`**
  (Unicode 16 via regex-syntax), UTF-8 pending-range fix, `not` object/array
  + sibling combinator soundness 400s; donor snapshot sharing measured not
  worth it (restore 14.8 ms / 4.4 % wall); femto 64-gen/pool 4096 validation
  (4096 unsafe; 3584 0 evictions no gain; keep 3072); Qwen35-MoE batched MTP
  retry negative (+7.6 % aggregate; patch saved, default sequential).
- **CLI (`inferdna2-cli`, implemented):**'''),
])

# ================================================================== models
rw('docs/MODELS/muse.md', [
    ('- **Where the time goes:**',
     '''- **Round-134 GPU verify default-on + near-tie fallback:** `INF_MUSE_GPU_VERIFY`
  is now default ON; `0/off/false/no/empty` = CPU baseline (allocation-free).
  Auto gate: GPU verify only for chunks `start >= 32` by default; explicit
  `=1` forces all chunks (`INF_MUSE_GPU_VERIFY_MIN_CTX` overrides). Fallback:
  GPU row top1−top2 margin < **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`, 0
  disables) triggers a rollback-journal replay on the CPU-baseline path
  (plain same-chunk replay measured insufficient: GPU-perturbed verify1 rows
  or reduced batch width still flipped `26049` vs CPU `11698`); r131 case now
  bit-identical verify2 (CPU==GPU maxdiff 0.0, margin 0.001802). **19/19
  sweep ids exact**; p2 DFlash n16 off 1960.4/1413 ms → default
  **1748.5/1206 ms (−10.8 % gen, −14.7 % verify)**, ids identical; short
  prompts (<32 ctx) stay CPU baseline (near-tie prone; DFlash net loss there);
  forced `=1` exact with 14 fallbacks/35 chunks (40 %, all short prompts) and
  slower short cases; opt-out `=0/off/false/no/empty/OFF` == CPU ids. Warm
  2-rep A/B: p2 DFlash n16 gen 1897→1679 ms (−11.5 %), verify 1321→1148
  (−13.1 %); prompt-lookup k8 gen 2071→1964 (−5.2 %). Caveats: threshold
  empirical; auto gate heuristic (ctx 20–54 untested); end snapshots while
  state dirty hold GPU-derived KV rows and `restore_state` clears the journal
  (rollback exactness not proven across reused dirty snapshots; p2 margins
  ≥2.4); draft taps from non-fallback chunks could change a draft list in
  principle. Report `muse_verify_r134.md`.
- **Where the time goes:**'''),
])

rw('docs/MODELS/qwen35.md', [
    ('**Prompt-lookup and draft models.**',
     '''**Round-134 batched-MTP retry (negative; not landed).** In a worktree based on
9936388, r133's batched target verify was retried with `INF_Q35MOE_MTP_BATCH=1`
(opt-in), k adaptation (`adapt_spec_k`: grow +1 on full acceptance, shrink to
`max(1, accepted)` on rejection), per-prompt `spec_k_cur` reset, cheap catch-up
(skip redundant j=0 MTP forward → keep−1 forwards, 0 at keep=1), and resident
MTP Q3_K experts (330 MiB). Same-window ABBA (3 prompts, 32-gen,
`INF_Q35MOE_CACHE_MB=3072`/74 slots): off 34.0/32.6/37.8 ms/tok; sequential MTP
47.5/68.3/57.3; batched 49.2/83.8/53.2 → **batch vs seq +3.7 % P1, +22.7 % P2,
−7.1 % P3; aggregate 5960 vs 5538 ms = +7.6 % slower**. Batched verify wins
only at block m≥6; batched rollback replay is flat 99–128 ms (keep 1–5) vs
token replay 35–40 ms/token, and P2 has 8 rollbacks keep 1–4. k adaptation
worked (P2 drafted 32 vs r133 76, acceptance 68.8 % vs 28.9 %; P3 30 vs 45,
90.0 % vs 62.2 %); resident experts help sequential MTP too (−7–11 %), but MTP
(both modes) remains slower than `--spec off` on all 3 prompts. Default-cache
caveat: at 86 slots the 330 MiB resident slab + 84 MiB rollback backups don't
fit → batched runs silently degraded to sequential. Parity exact across all
14 runs + r133 off ids (rollback keep 1–5 + full accepts); ignored rollback
test passed (97.7 s, max|dlogit| ≤1e-5). **Default stays sequential MTP; no
main-tree change**; patch `tools/ref/scan_work/r134_q35mtp/r134_qwen35_mtp_batch.patch`
(44 KB, qwen35moe.rs + session.rs) and report `qwen35_mtp_r134.md`.

**Prompt-lookup and draft models.**'''),
])

rw('docs/MODELS/femto.md', [
    ('- **Arcan / Maya confirm semantics, not formats:**',
     '''- **Round-134 64-gen / pool validation (no code change):** 64-gen ctx128 @3072 gen 5771–5905 ms, 217 evictions (max 28/tok), 3.43 GB upload, 64 ids identical across 3 runs + ctx2048; @3584 (2157 slots) **0 evictions**, 5960 ms, same 64 ids (no speed gain); @3840/@4096 **alloc fail** (`vkAllocateMemory size=800232 type=3`) at token 4/load; ctx4096 + 3072 pool failed at load in this window (r133 earlier succeeded; co-tenant-sensitive). Default stays 3072 MiB / 1849 slots; 4096 unsafe. Report `femto_gpu_r134.md`.
- **Arcan / Maya confirm semantics, not formats:**'''),
])

print('README/OPERATIONS/ARCH/models round134 updated')
