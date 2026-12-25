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
      '| Qwen3-30B-A3B | `models\\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB, profile auto-load) | Vulkan MoE streaming | Mature; ~33 ms/step; 26–28 tok/s 64-gen; **default `--expert-cache-mib 6144` since r132** (r133 128-gen validated: IQ3 31.3 ms/step, misses −18.2 %, upload −17.4 %, ids identical; Q4_K_M 41.1 ms, misses −12.8 %, ids identical; Q4 64-gen flips at 41 slots → use 5632 if exact old long output needed) |')
rline('README.md', '| Muse-Glimmer-1.5-30B |',
      '| Muse-Glimmer-1.5-30B | `S:\\qwen4\\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), GPU verify/prefill opt-in; **r133 packed Q4_K DFlash draft (2.5 GiB RAM)** | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r133 packed draft: draft 778→605 ms (−22 %), 16-gen 2168→1990 ms (−8.2 %)**; `INF_MUSE_GPU_VERIFY=1` opt-in (verify 1916→1351 ms, 16-gen 2729→2163; short-DFlash near-tie caveat); prefill gate m≤16 |')
rline('README.md', '| Qwen4-35B-A3B (`qwen4exp`) |',
      '| Qwen4-35B-A3B (`qwen4exp`) | `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse; **r132 batch default ON ≥24 tokens; r133 QSA fast path: 2058 45.0→41.5 s (−7.8 %), 4096 96.9→86.9 s (−10.3 %), snapshots PASS, identical greedy** (cache slots max 90/u32; grouped MoE/MTP not implemented) |')
rline('README.md', '| femto-mini-1.0_26B (`inkling2_loop`) |',
      '| femto-mini-1.0_26B (`inkling2_loop`) | `S:\\qwen4\\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + **GPU engine default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` = CPU reference; Vulkan/alloc fallback); upload-overlap pipeline | Oracle ids; **GPU Hello16 120.9 ms/tok** (vs 144.8 r132; −16.3 %), prompt1 129.5, default-ctx Hello4 141.2; 1849 slots/3072 MiB; Hello 16/16 + prompt1 8/8 exact; snapshots replay (cached 0) |')

rbetween('README.md', '- **Qwen4:**', '- **Qwen3-30B cache:**',
''' - **Qwen4:** `INF_QWEN4_QSA_KV=f16` (near-lossless K/V history) vs default q8;
  `INF_QWEN4_CACHE_SLOTS`, `INF_QWEN4_HOST_QSA=1` / `INF_QWEN4_HOST_MOE=1`
  fallbacks; `INF_QWEN4_BATCH` layer-major B=16 prefill (round 130; **round
  132 default ON for prompt chunks ≥24 tokens**, `=0` off, `=1` forces;
  `INF_QWEN4_BATCH_DEBUG=1` logs policy; short <24 stays token path; 2058
  50.6→46.3 s quiet −7.8 %, 4096 104.0→96.6 s −7.1 % r130; 4096 default-on
  r133 96.95 s; snapshot/default serve PASS). **Round-133 QSA fast path**
  (automatic inside batch prefill; log `[qwen4-batch] QSA fast path: ...`):
  device-local per-row `qsa_in` block (5 O slots) + per-row prep/attention-
  output descriptor sets, attention writes `batch_x` rows for batched `wo`,
  per-row BF16 GEMV projections, batched `wq`→`batch_o`→`qsa_in` copy burst,
  per-row combine reading `batch_o`; old loop fallback. Clean A/B: 2058
  45.04→41.54 s / 45.18→41.63 s (**−7.8 %**, identical `The capital`), 4096
  96.95→86.90 s (**−10.3 %**, `is Paris`), 32 ids `[11751,13]` same; snapshots
  PASS (cached 62/62 etc). Not implemented/closed: cache slots >90 blocked by
  hard u32 4 GiB−1 MiB offset cap (clamp 90; needs u64/segmented offsets);
  grouped/async MoE per-row (≈660k dispatches at 2058; needs multi-row router/
  union cache plan/grouped GEMMs); mHC multi-row down kernel; Qwen4 MTP/DFlash2
  (blk.40 464 MiB 41st layer + batched verify, no local oracle → research
  backlog); `INF_SNAP_DEBUG=1` for prefix snapshots.
- **Qwen3-30B cache:** **default `--expert-cache-mib 6144` since round 132**
  (CLI + serve; r133 128-gen validated): IQ3_XXS 69 slots 31.3 ms/step,
  misses 18.90→15.46 (−18.2 %), upload 5245→4332 MB (−17.4 %), 128/128 ids
  identical to r130 baseline; Q4_K_M 42 slots 41.1 ms/step (AI 43.3→41.1,
  −5.1 %), misses 43.24→37.72 (−12.8 %), upload 18.8→16.7 GB (−11.3 %),
  128/128 identical; clean Q4 decode 42–46 ms/step (r132 142–813 ms was
  IO/co-tenant confounded). **Near-tie verdict:** 24-gen 11/11 identical; Q4
  64-gen at 41 slots flips at tokens 61–63 for 5/5 runs (`due to Rayleigh
  scattering` → `due to the scattering of`); 128-gen IQ3 p2 67/68-slot
  layouts flip at 124/36; layout-deterministic and coherent, not corruption.
  If long greedy output must match old 5632, pass `--expert-cache-mib 5632`
  (65/40 slots matched every prompt/length). `INF_MOE_CACHE_FIT=1` stays
  opt-in (6144 reaches same slots with fewer failed allocs; fit only adds
  1–3 failed allocs); `=0/off/false/no` disables. Reports
  `qwen3_cache_r133.md`, `qwen3_cache_r132.md`.
- **femto GPU (rounds 131–133):** since round 133 **GPU is the default** for
  `run`/`chat`/serve (`FemtoCpu::open_default_gpu`); `--femto-cpu` or
  `INF_FEMTO_GPU=0` selects the CPU reference; Vulkan/alloc failure logs and
  falls back to CPU. LRU expert-slice cache `INF_FEMTO_GPU_EXPERT_MB` (default
  min(free−384 MiB, 3072 MiB) → **1849 slots/3071 MiB** here; 0 ⇒ min 8; alloc
  failure halves+retries, exercised live). **Round-133 upload overlap:**
  double-buffered HOST_CACHED staging (2 persistent mapped buffers, chunked
  4 MiB, split >3 MiB), transfer-queue async chunk k while host copies k+1,
  parallel host memcpy (default 4 threads; `INF_FEMTO_GPU_UPLOAD_THREADS`,
  `_CHUNK_KB`, `_SPLIT_MIN_KB`, `_PIPE=0`, `_TRACE=1`). Clean sequential A/B
  (Hello16, ctx64, exact ids): gen **144.8/144.5 → 120.9/121.0 ms/tok
  (−16.3 %)**; prompt1 148.0 ms/tok gen (exact 8/8); default ctx4096 Hello4
  141.2 ms/tok (exact). **GPU serve replay fix:** inkling2 without state
  snapshots forces full replay (`cached_tokens=0`); repeated identical
  requests deterministic (raw Inkling tokens, no parser). 7/7 ignored GPU
  tests pass serialized (`--test-threads=1`; parallel opens OOM). Trace
  `INF_FEMTO_GPU_TRACE=1`; snapshots disabled on GPU (replay); token-stage
  trace: emb 0.24, layers 137.5 (sub1 54.5 incl merged phase2+phase1, upload
  72.7), out+head 5.24, read 0.99 ms/fwd (warm ~100–104 ms/fwd high-hit);
  cold 758 ms/fwd (upload 678 = S: disk). Pool 4096 not made default (<1 GiB
  at ctx4096; c3072 already 0 evictions for Hello16).
- **Muse GPU verify/prefill + packed draft (rounds 131–133):**
  `INF_MUSE_GPU_VERIFY=1` (opt-in; verify m≤16 + head on GPU) and
  `INF_MUSE_GPU_PREFILL=1` (prompt chunks **m≤16 by default**,
  `INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131 all chunks). Back-to-back on
  the 55-tok p2 (r132): verify 1916.0→1350.9 ms, 16-gen 2729.0→2163.4 ms,
  14/14 ids identical; prompt-lookup 2927→2391 ms; short prefill 1401.7→
  1157.1 ms; p2 55-tok stays CPU. **Round-133 packed Q4_K DFlash draft**
  (automatic; `muse_dflash.rs` + `muse_cpu.rs`): Q4_K weights stay packed
  (1.44 GiB), RG8 tiled dequant + AVX2 dot; BF16 selector tables raw; RAM
  ~2.5 GiB vs ~11 GiB; draft **778.6→604.7 ms (−22 %)**, 16-gen
  **2168→1990 ms (−8.2 %)**; root A/B base 2177.4 → new 1789.2/1765.8 ms
  (ids identical `[589,…,290]`, 14/14). **GEMM variants negative/reverted:**
  aligned/n32/m8 bit-exact but slower e2e (n32 ffn +10–18 %, gen 2260 vs
  2292); LDS variant parity-clean but noise-level → reverted to r131 kernel.
  Verify stays opt-in: exact failing short-DFlash case (CPU
  `[13796,26,589,7963,323,11698,373,13796]` vs GPU `[13796,26,589,7963,323,
  26049,373,30827]`, GPU == base greedy; token 5 near-tie 0.0018 vs 0.0765).
  Draft-on-GPU blocked by VRAM (1.75 GB doesn't fit free ~1.2 GB); chunk
  attention only ~30 ms; CPU 21 layers ~560 ms. Reports `muse_gpu_r133.md`.
''')

rw('README.md', [
    ('`response_format: {"type":"json_object"}` constrained JSON-object decoding and\n`response_format: {"type":"json_schema"}` schema-constrained decoding for a\ndocumented subset (round 129; **round 132 adds `const`, `minLength`/`maxLength`\n(Unicode code points), exact-decimal `minimum`/`maximum`/`exclusiveMinimum`/\n`exclusiveMaximum` (draft-07 + boolean draft-04), `minProperties`/`maxProperties`**;\nbyte/NFA grammar + token mask; streaming; order-preserving properties;\nschema-constrained, no general JSON Schema),',
     '`response_format: {"type":"json_object"}` constrained JSON-object decoding and\n`response_format: {"type":"json_schema"}` schema-constrained decoding for a\ndocumented subset (round 129; r132 **`const`, `minLength`/`maxLength` in Unicode\ncode points, exact-decimal `minimum`/`maximum`/`exclusiveMinimum`/\n`exclusiveMaximum` incl. draft-04 boolean, `minProperties`/`maxProperties`**;\nr133 **`pattern` (regex subset), `format` (date-time/date/time/email/uuid/\nipv4/ipv6/hostname), `multipleOf` exact decimal, `uniqueItems` scalar arrays,\n`anyOf`/`oneOf`/`allOf`/`not` literal/scalar subsets, leading-whitespace cap 32\nbytes**; byte/NFA grammar + token mask; streaming; order-preserving properties;\nschema-constrained, no general JSON Schema; live 53/53 checks),'),
    ('sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,\n`stop_token_ids`), `n` choices (round 130; non-streaming chat/completions), `logit_bias` (round 127), `usage` with `cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), OpenAI `tools` /',
     'sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,\n`stop_token_ids`, `echo` on completions), `n` choices 1..=8\n(**streaming since round 133**: per-choice indexed chunks, each own finish,\nfinal `choices:[]` usage chunk + `[DONE]`; n=1 path unchanged; invalid n 400),\n`logit_bias` (round 127), `usage` with `cached_tokens`, GGUF Jinja chat\ntemplates (`enable_thinking`), OpenAI `tools` /'),
    ('`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`\n+ tool-result round-trips (non-streaming; **round-131 incremental streaming\ntools**: prose deltas as generated, JSON name/start chunk + argument fragments\nat argument/top-level close, XML calls at block close; round-129 prose around\n`<tool_call>` kept as `content`), and Muse vision',
     '`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`\n+ tool-result round-trips (**round-131 incremental streaming tools**: prose\ndeltas as generated, JSON name/start chunk + argument fragments at\nargument/top-level close, XML calls at block close; round-129 prose around\n`<tool_call>` kept as `content`; **round-133 `tool_choice` enforcement**:\n`required`/named enforced via up to 3 attempts with a directive + validation\n(Qwen3 JSON + Qwen4 XML, non-stream + stream; failure 500 or SSE error +\n`[DONE]`; `auto`/`none` unchanged)), and Muse vision'),
    ('Assistant\ntoken-id history (round 131; `INF_TOKEN_HISTORY=0` disables) splices exact\ngenerated content ids when the template renders assistant history verbatim;\ncanonical generations show delta 0 (Qwen4 43→43, Qwen3 21→21), but a forced\nnon-canonical Qwen4 turn (`logit_bias` `"is"`×24 → 24 ids vs 12 re-encoded)\ngave **cached 36→59 (+23), new 33→22, identical output** (round 132 demo);\nQwen3 non-think\'s think scaffold is not part of history rendering. Full details and',
     'Assistant\ntoken-id history (round 131; `INF_TOKEN_HISTORY=0` disables) splices exact\ngenerated content ids when the template renders assistant history verbatim;\ncanonical generations show delta 0 (Qwen4 43→43, Qwen3 21→21; r133 tool turns\nON==OFF cached 245/308), but a forced non-canonical Qwen4 turn (`logit_bias`\n`"is"`×24 → 24 ids vs 12 re-encoded) gave **cached 36→59 (+23), new 33→22,\nidentical output** (round 132 demo). **Round-133 tool-call history:** Qwen4\neffort-off tool-call turns (prose+XML) recorded/replayed via PUA sentinel\n(answers/calls identical ON/OFF; tool sanitize overrides 1/2); think turns\nexcluded as unsafe (Qwen3 strips/relocates think scaffold; Qwen4 high-effort\nreasoning not returned). Qwen3 non-think\'s think scaffold is not part of\nhistory rendering. Full details and'),
])
rline('README.md', '| Qwen3-30B-A3B IQ3_XXS |',
      '| Qwen3-30B-A3B IQ3_XXS | ~33 ms/step; **128-gen: 31.3 ms/step, misses 18.90→15.46 (−18.2 %), upload −17.4 %, 128/128 ids identical** at 6144/69 slots; Q4_K_M 41.1 ms, misses −12.8 %, ids identical 128/128 (Q4 64-gen flips at 41 slots) | p2 70–160 tok/s prefill with profile; expert misses ≈ PCIe-bound |')
rline('README.md', '| Muse-Glimmer-1.5-30B IQ3_XXS |',
      '| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14 accepted; **r133 packed draft: draft 778→605 ms, 16-gen 2168→1990 ms (−8.2 %), RAM 2.5 GiB**; `INF_MUSE_GPU_VERIFY=1` opt-in: verify 1916→1351 ms, 16-gen 2729→2163 ms |')
rline('README.md', '| Qwen4-35B-A3B IQ3_XXS |',
      '| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 52.6 s prefill / 32.7 ms/step (r122 split-K); **r130 batch: 46.6 s; r133 default batch + QSA fast path: 45.0→41.5 s (−7.8 %)**, 4096 96.9→**86.9 s (−10.3 %)**, snapshots PASS, identical greedy; 8000 213.3 s / 32.2 ms; 16000 451.8 s / 34.5 ms; 32000 1026.5 s / 41.2 ms |')
rline('README.md', '| femto-mini-1.0_26B PTQ1_0 |',
      '| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads; in-run 1.44 s/token); **GPU default since r133: Hello16 120.9 ms/token** (vs 144.8 r132; −16.3 %), prompt1 129.5, default ctx4096 Hello4 141.2; `--femto-cpu` CPU ref; 1849 slots/3072 MiB; Hello 16/16 + prompt1 8/8 exact | prompt1 5 tok ~14.5 s CPU / GPU prompt ~0.18–0.4 s; upload overlap: 135 MB/tok, host copy ∥ PCIe |')
rw('README.md', [
    ('- **Defaults:** `--kv q8`; `--ctx 16384` (MoE/Qwen4) / `4096` (dense/Muse);\n  greedy for `run`/`bench`/`calibrate`, temperature 0.7 / top-p 0.8 for\n  `chat`/`serve`; YaRN auto-enabled only when `--ctx` exceeds native context.',
     '- **Defaults:** `--kv q8`; `--ctx 16384` (MoE/Qwen4) / `4096` (dense/Muse);\n  greedy for `run`/`bench`/`calibrate`, temperature 0.7 / top-p 0.8 for\n  `chat`/`serve`; YaRN auto-enabled only when `--ctx` exceeds native context;\n  femto GPU default (`--femto-cpu` / `INF_FEMTO_GPU=0` = CPU reference);\n  Qwen4 batch default ON for prompts ≥24 tokens (`INF_QWEN4_BATCH=0` off);\n  Qwen3 author cache 6144 MiB.'),
])

print('README round133 updated')
