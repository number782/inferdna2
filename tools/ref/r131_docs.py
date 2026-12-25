def read(p):
    return open(p, encoding='utf-8').read()


def write(p, s):
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rw(p, pairs):
    s = read(p)
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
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


# ------------------------------------------------------------------ README
rw('README.md', [
    ('optimization rounds 1–130 done', 'optimization rounds 1–131 done'),
])
rline('README.md', '| Muse-Glimmer-1.5-30B |',
      '| Muse-Glimmer-1.5-30B | `S:\\qwen4\\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), GPU verify/prefill opt-in | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r131 `INF_MUSE_GPU_VERIFY=1`: p2 verify −27 %, 16-gen −17 %** |')
rline('README.md', '| femto-mini-1.0_26B (`inkling2_loop`) |',
      '| femto-mini-1.0_26B (`inkling2_loop`) | `S:\\qwen4\\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + GPU engine (`FemtoGpuForward` + expert cache; `--femto-gpu`/`INF_FEMTO_GPU=1`, opt-in) | Oracle ids; CPU ~4.25 s/tok; **GPU `--femto-gpu` ~143–145 ms/tok** (79.7 % cache hit; Hello 16/16, prompt1 8/8 exact; r131); no GPU snapshots |')
rw('README.md', [
    ('in OPERATIONS.\n- **Defaults:**',
     '''in OPERATIONS.
- **femto GPU (round 131):** `--femto-gpu` on `run`/`chat` or
  `INF_FEMTO_GPU=1` (serve via env; default off, falls back to CPU if GPU
  init/alloc fails); LRU expert-slice cache `INF_FEMTO_GPU_EXPERT_MB` (default
  min(free−384 MiB, 2048 MiB) → 1232 slots/2046 MiB here; 3072 MiB tested).
  Hello 16/16 and prompt1 8/8 exact; 143–145 ms/tok vs 287 ms r130 and
  4.04 s/tok CPU CLI; 79.7 % cache hits, upload 129.6 MB/tok (−80.6 %);
  snapshots replay; `INF_FEMTO_GPU_TRACE`/`INF_FEMTO_GPU_CACHE_TRACE`.
- **Muse GPU verify/prefill (round 131):** `INF_MUSE_GPU_VERIFY=1` runs
  offloaded layers' verify matmuls (+ head) on GPU (DFlash/prompt-lookup
  chunks m≤16); `INF_MUSE_GPU_PREFILL=1` for prompt chunks m≤64 (short prompts
  win, p2 neutral/slower); opt-in, default off. p2 DFlash k14: verify
  1883→1368 ms (−27 %), 16-gen 2651→2196 ms (−17 %); greedy ids identical on p2
  n16/n24/n32 + prompt-lookup; short-prompt prefill −22 %; near-tie caveat —
  keep opt-in (docs/MODELS/muse.md).
- **Defaults:**'''),
    ('+ tool-result round-trips (non-streaming; round-127 streaming tools buffered\ninto SSE `delta.tool_calls` chunks; round-129 prose around `<tool_call>` kept as\n`content`), and Muse vision',
     '+ tool-result round-trips (non-streaming; **round-131 incremental streaming\ntools**: prose deltas as generated, JSON name/start chunk + argument fragments\nat argument/top-level close, XML calls at block close; round-129 prose around\n`<tool_call>` kept as `content`), and Muse vision'),
    ('general JSON Schema beyond the documented subset/incremental tool-call deltas\n(streaming tools are buffered) and no batching; one model per process. Qwen3/30B/Qwen35/Muse reuse prompt prefixes\nautomatically; Qwen4 does so via full-state snapshots since round 111 and a\nmulti-track self-keyed snapshot pool since round 118 (identical prompts get\n100% reuse; switching between conversation tracks restores each; multi-turn\nreuse stops at the assistant-header boundary when the re-tokenized assistant\ntext differs).',
     'general JSON Schema beyond the documented subset (streaming tool calls are\nincremental since round 131: JSON args at argument/top-level close, XML at\nblock close) and no batching; one model per process. Qwen3/30B/Qwen35/Muse\nreuse prompt prefixes automatically; Qwen4 does so via full-state snapshots\nsince round 111 and a multi-track self-keyed snapshot pool since round 118\n(identical prompts get 100% reuse; switching tracks restores each). Assistant\ntoken-id history (round 131; `INF_TOKEN_HISTORY=0` disables) splices exact\ngenerated content ids when the template renders assistant history verbatim;\nmeasured `cached_tokens` delta was 0 on canonical generations (Qwen4 43→43,\nQwen3 21→21) — it only helps non-canonical tokenizations; Qwen3 non-think\'s\nthink scaffold is not part of history rendering.'),
])
rline('README.md', '| Muse-Glimmer-1.5-30B IQ3_XXS |',
      '| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14 accepted; **r131 `INF_MUSE_GPU_VERIFY=1`: p2 verify 1883→1368 ms, 16-gen 2651→2196 ms** |')
rline('README.md', '| femto-mini-1.0_26B PTQ1_0 |',
      '| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads; in-run 1.44 s/token); **GPU `--femto-gpu` ~143–145 ms/token** (ctx 64–2048, 79.7 % expert-cache hit, Hello 16/16 + prompt1 8/8 exact; r131, opt-in) | prompt1 5 tok ~14.5 s warm, ~125 s cold (5.76 GiB read); GPU cache hit 79.7 %/upload 129.6 MB/tok |')

# ------------------------------------------------------------------ OPERATIONS
rw('docs/OPERATIONS.md', [
    ('- **`n` choices (round 130):**',
     '''- **Assistant token-id history (round 131):** chat requests remember exact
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
  recorded ids spliced contiguously. Qwen3 non-think's think scaffold is not
  part of history rendering (no extension there).
- **`n` choices (round 130):**'''),
])
rbetween('docs/OPERATIONS.md',
         '**Streaming with tools (round 127):**',
         '\n- SSE (`stream: true`):',
         '''**Streaming with tools (round 131, true incremental):** `stream:true` +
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
  falling back.''')
rw('docs/OPERATIONS.md', [
    ('  `INF_MUSE_SILU_PAR=0`.\n- DFlash2: `INF_DFLASH_THREADS`, `INF_DFLASH_PROGRESS=1`,',
     '  `INF_MUSE_SILU_PAR=0`. **Round-131 GPU chunk paths (opt-in, default off):**\n  `INF_MUSE_GPU_VERIFY=1` (DFlash/prompt-lookup verify chunks m≤16: offloaded\n  layers\' 8 matmuls + head on GPU), `INF_MUSE_GPU_PREFILL=1` (prompt chunks\n  m≤64), `INF_MUSE_GPU_CHUNK_PROF=1` stage timers. Default/off allocates no\n  new buffers.\n- DFlash2: `INF_DFLASH_THREADS`, `INF_DFLASH_PROGRESS=1`,'),
    ('  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes\n  (experts/hit/resident; round 126; default off, behavior unchanged).\n  `INF_MOE_CACHE_FIT=1` auto-fits the expert cache to the device budget\n  (round 130; opt-in, default off; `0/off/false/no` disables).',
     '  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes\n  (experts/hit/resident; round 126; default off, behavior unchanged).\n  `INF_MOE_CACHE_FIT=1` auto-fits the expert cache to the device budget\n  (round 130; opt-in, default off; `0/off/false/no` disables).\n  `INF_TOKEN_HISTORY=<cap>` (serve; default 64; `0` disables) and\n  `INF_TOKEN_HISTORY_DEBUG=1` control assistant token-id history (round 131;\n  see Serving above).'),
    ('**femto-mini**\n- `INF_FEMTO_THREADS` (default available logical CPUs, cap 16),\n  `INF_FEMTO_TRACE=1` (per-layer timings), `INF_LOGITS_OUT` as above.',
     '''**femto-mini**
- `INF_FEMTO_THREADS` (default available logical CPUs, cap 16),
  `INF_FEMTO_TRACE=1` (per-layer timings), `INF_LOGITS_OUT` as above.
- **GPU (round 131):** `--femto-gpu` on `run`/`chat` or `INF_FEMTO_GPU=1`
  (serve via env; default off; GPU init/alloc failure logs and falls back to
  CPU). LRU expert-slice cache: `INF_FEMTO_GPU_EXPERT_MB` (default
  `min(free−384 MiB, 2048 MiB)` → 1232 slots/2046 MiB here; 0 ⇒ min 8 slots;
  3072 MiB tested = 1849 slots; alloc failure halves+retries);
  `INF_FEMTO_GPU_TRACE=1` per-layer timings, `INF_FEMTO_GPU_CACHE_TRACE=1`
  per-token hits/upload/evictions. GPU snapshots unsupported (session replays;
  `supports_state_snapshot()==false`); `--femto-gpu` is not a `serve` CLI flag
  (use `INF_FEMTO_GPU=1`).'''),
])

# ------------------------------------------------------------------ femto.md
rline('docs/MODELS/femto.md', '# femto-mini-1.0_26B',
      '# femto-mini-1.0_26B (`inkling2_loop`) — Inkling-2 looped MoE: CPU reference + GPU engine (opt-in)')
rline('docs/MODELS/femto.md', '| Backend |',
      '| Backend | **CPU reference** (`FemtoCpu` f32 token-by-token, threaded matvecs; `Runner::FemtoCpu`); **GPU engine** `FemtoGpuForward` + LRU expert-slice cache (round 131; `--femto-gpu` on `run`/`chat` or `INF_FEMTO_GPU=1`, default off with CPU fallback; ~143–145 ms/tok, 79.7 % cache hit, Hello 16/16 + prompt1 8/8 exact); GPU snapshots unsupported (session replays) |')
rline('docs/MODELS/femto.md', '| Status |',
      '| Status | Phase-1 reference, validated against a locally patched llama.cpp oracle: greedy ids exact prompt1 **8/8**, "Hello" **16/16**, chat start exact; first-step logits r=0.99997. **Round-131 GPU engine (opt-in):** LRU expert-slice cache + Runner/CLI wiring; Hello 16/16 and prompt1 8/8 exact on GPU, ~143–145 ms/tok (79.7 % cache hit; upload −80.6 %); default CPU path unchanged. Snapshots CPU-only; no serve default, vision, or Inkling parser |')
rw('docs/MODELS/femto.md', [
    ('- **Arcan / Maya confirm semantics, not formats:**',
     '''- **Round-131 GPU engine: LRU expert-slice cache + Runner/CLI wiring (opt-in):** `ExpertCache` caches per-slot gate_up (1,161,216 B) + down (580,608 B) slices = 1.74 MB/slot; default pool = `min(free−384 MiB, 2048 MiB)` → **1232 slots/2046 MiB** here (`INF_FEMTO_GPU_EXPERT_MB`; 3072 MiB tested = 1849 slots; alloc failure halves+retries), keys `(phys,expert)`, loop passes/tokens hit, `reset()` keeps cache. **Hello 16/16 exact** (`[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`), **prompt1 8/8 exact** (`[152717,13,68014,371,151451,149879,151194,149884]`), default ctx4096 Hello 4 exact. Cache: Hello 16 overall **79.7 % hits** (37→91.7 %), 78.0 slice misses/tok, upload **129.6 MB/tok vs 667 MB/tok (−80.6 %)**; **143–145 ms/tok** vs 287 ms r130 (~2.0×) and CPU 4.04 s/tok CLI (28×) / 1.44 s in-run (10×); prompt1 181.6 ms/tok (decode_step 207.5). Trace after cache: 8/8-hit visit 1.7 ms (sub1 0.5 + meta 0.5 + phase2 0.6), 6/8 3.5 ms, 4/8 5.5 ms, 2/8 6.9 ms; upload ~19 ms/tok; **fixed per-visit ~1.7 ms × 48 ≈ 82 ms/tok floor** is why 40–60 ms is not reached. `FemtoCpu.gpu` dispatch + `INF_FEMTO_GPU=1` with CPU fallback on open/alloc failure; CLI `--femto-gpu` on `run`/`chat`; serve via env only (not live-tested); `chat --femto-gpu` 1 turn OK. 7 ignored GPU tests pass incl. forward parity (worst max_abs 4.864e-5, r=1.0), `forward_bench` mean 239.8 ms; new non-ignored `expert_cache_lru_policy`. Logs `r131_femto_all.log`, `r131_gpu_hello*.log`, `r131_gpu_prompt1.log`, `r131_default*.log`.
- **Arcan / Maya confirm semantics, not formats:**'''),
])
rline('docs/MODELS/femto.md', '- **GPU forward prototype not wired**:',
      '- **GPU engine is opt-in and has no snapshots/batched visits yet:** `--femto-gpu`/`INF_FEMTO_GPU=1` (default CPU reference) runs ~143–145 ms/tok; ~80 % cache hits but per-visit fixed cost ~1.7 ms × 48 ≈ 82 ms/tok plus ~19 ms/tok upload; next is merging phase2(i)+phase1(i+1) submits or batched visits, wider cache (>3072/4096 MiB single-alloc untested), auto m≤16 gating, and GPU snapshots (currently replay). GPU init-failure fallback is implemented but not forced live; serve-env path not live-tested. CPU reference remains ~4.04 s/tok CLI (16 threads) / 1.44 s/tok in-run; no batched prefill.')

# ------------------------------------------------------------------ muse.md
rline('docs/MODELS/muse.md', '| Backend |',
      '| Backend | **CPU AVX2** (mmap weights; Q8_K + IQ3_XXS/Q4_K/Q5_K; default 16 threads) + **Vulkan layer offload** (`--ngl`, default 31 layers + GPU Q5_K head) + GPU attention/VRAM KV for offloaded layers at `ctx ≥ 64`; `--ngl 0` = CPU-only; **round-131 opt-in GPU verify/prefill chunk paths** (`INF_MUSE_GPU_VERIFY=1`/`INF_MUSE_GPU_PREFILL=1`, default off) |')
rw('docs/MODELS/muse.md', [
    ('- *Not on GPU:* prompt prefill, DFlash verify, snapshots/rollback, vision and host norms stay on the CPU. The whole file remains in RAM/page cache behind mmap.',
     '''- *Not on GPU by default:* prompt prefill, DFlash verify, snapshots/rollback, vision and host norms stay on the CPU; round-131 opt-in paths move verify/prefill matmuls for offloaded layers to GPU (below).
- ***Round-131 opt-in GPU verify/prefill (default off, env-only):** `INF_MUSE_GPU_VERIFY=1` runs offloaded layers' 8 matmuls (+ head) for verify chunks m≤16 (DFlash `[anchor]+drafts`, prompt-lookup) on packed VRAM weights via new `shaders/muse_gemm_iq3_soa.comp` (16-tok×64-out IQ3_XXS SoA batched GEMM, bit-identical to `gemm_iq3x_n64` on 4 shapes) + existing `gemm_q4k_n64` (wk/wv) + `gemm_q5k_n64` head; CPU keeps norms/qk/RoPE/attention/gate/SwiGLU/KV, so state/taps/snapshots are unchanged. `INF_MUSE_GPU_PREFILL=1` uses the same layer path for prompt chunks m≤64. `INF_MUSE_GPU_CHUNK_PROF=1` stage timers; no extra buffers allocated when off. Bench p2 DFlash k14 ctx2048 warm: **verify 1883→1368 ms (−27 %), 16-gen 2651→2196 ms (−17 %; 6.0→7.3 tok/s)**; n24 5093→4367, n32 5506→4692; prompt-lookup k8 n16 gen 2784→2153 ms (−23 %). Short 6-tok prefill 1313.6/1319.6→1022.5/1038.3 ms (−22 %); p2 55-tok prefill +2–5 % (neutral/slower) → prefill only pays for short chunks. Greedy ids identical on p2 n16/n24/n32 (14/14, 20/20, 28/28 accepted) and prompt-lookup n16 (15/15). **Parity caveat:** short-prompt DFlash has one near-tie flip vs CPU verify (row1 CPU `11698` @16.557304 margin 0.001802 vs GPU `26049` @16.557804 margin 0.076536; GPU matches base non-spec greedy; max scaled-logit diff 1.62/0.62, and `ngl=1` gives 1.506 already); keep opt-in until a broader near-tie sweep. Perf: GPU 31 layers+head 648.5 ms (qkv 76.5, attn 30.1, wo 41.9, ffn 457.6, head 42.4) + CPU 21 layers 684.1 ms for m=15 verify; IQ3_XXS GEMM ~0.8 TFLOPS is the lever. Default/off unchanged (verify 1869.2 old baseline vs 1867.9/1897.8 off).'''),
    ('- **Where the time goes:**',
     '''- **Round-131 GPU chunk paths (opt-in):** p2 DFlash k14 verify 1883→1368 ms, 16-gen 2651→2196 ms; prompt-lookup k8 n16 gen 2784→2153 ms; short-prompt prefill −22 %; p2 prefill neutral/slower. Default/off unchanged; see above for parity caveat.
- **Where the time goes:**'''),
])
rline('docs/MODELS/muse.md', '3. **DFlash verify and prompt prefill are CPU:**',
      '3. **DFlash verify and prompt prefill are CPU by default:** round-131 opt-in GPU paths (`INF_MUSE_GPU_VERIFY=1`/`INF_MUSE_GPU_PREFILL=1`) cut p2 16-gen 2651→2196 ms and short-prompt prefill 22 % with identical ids on p2 n16/n24/n32 + prompt-lookup, but short-prompt DFlash has a near-tie flip vs CPU verify (GPU matches base greedy) → opt-in; fixed k, f32 draft weights (~11 GiB RAM, ~2.7 s load), no draft-prefix reuse, snapshots remain CPU-only; GPU IQ3_XXS GEMM ~0.8 TFLOPS (ffn 458 ms of 648 ms GPU stage) is the next lever; chunk attention/KV stays CPU.')
print('round 131 docs part 1 updated')
