def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ STATUS
rw('docs/STATUS.md', [
    ('`json_schema` subset (round 129), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls` (prose around calls kept as `content` since round 129) + tool round-trips + buffered streaming `delta.tool_calls` (rounds 126/127), `logit_bias` (round 127), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no `json_schema`/incremental tool-call deltas, one model per process |',
     '`json_schema` subset (round 129), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls` (prose around calls kept as `content` since round 129) + tool round-trips + buffered streaming `delta.tool_calls` (rounds 126/127), `logit_bias` (round 127), `n` choices 1..=8 non-streaming chat/completions (round 130), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no general JSON Schema beyond subset/incremental tool-call deltas, one model per process |'),
    ('| MoE | Expert streaming from host arena, per-layer LRU VRAM cache, calibration hot-expert profile, CPU-share of missed experts (`--cpu-share`), grouped/chunked prefill, Qwen4 GPU-decided top-8/LRU/cache-fill + deferred GDN/QSA/ffn ring. |',
     '| MoE | Expert streaming from host arena, per-layer LRU VRAM cache, calibration hot-expert profile, CPU-share of missed experts (`--cpu-share`), grouped/chunked prefill, Qwen4 GPU-decided top-8/LRU/cache-fill + deferred GDN/QSA/ffn ring. Round 130: Qwen3-30B cache capacity tuning (`--expert-cache-mib 6144`/`INF_MOE_CACHE_FIT=1`; 69–70 slots: −3–4 % step with identical ids); hot-set/protect/preload tweaks no gain. |'),
    ('`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |',
     '`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. **Round-130 batched prefill** (`INF_QWEN4_BATCH=1`, default off): layer-major B=16, GDN qkv_gate+ssm_out batched, QSA/PLE/MoE per row; greedy identical, 2058 −7.8 %, 4096 −7.1 %. |'),
    ('| femto-mini | Phase 1 CPU reference: PTQ1_0 (type 143) loader/dequant, Inkling2/Prism config, tokenizer `inkling2`+`ignore_merges`, Hadamard folding, full f32 forward, snapshots ≤256 positions. No Vulkan/serve/bench/vision/--spec. |',
     '| femto-mini | Phase 1 CPU reference: PTQ1_0 (type 143) loader/dequant, Inkling2/Prism config, tokenizer `inkling2`+`ignore_merges`, Hadamard folding, full f32 forward, snapshots ≤256 positions. **Round-130 GPU forward prototype** (`FemtoGpuForward`, 12 new shaders): full token forward on gfx1032 matches CPU logits/argmax/greedy (max_abs 4.86e-5, r=1.0), ~287 ms/tok vs 1.44 s/tok in-run CPU (5.0×); expert-slice upload dominant; **not wired** to Runner/serve/snapshots; no batched/vision/--spec. |'),
    ('''  - Tests: engine **61+20 ignored** (new ignored `batch_gemm_bench`), gguf 10,
    model 3, **serve 54**, tokenizer 7 → **135 passed / 20 ignored**.

Full round index:''',
     '''  - Tests: engine **61+20 ignored** (new ignored `batch_gemm_bench`), gguf 10,
    model 3, **serve 54**, tokenizer 7 → **135 passed / 20 ignored**.
- **130 — batched Qwen4 prefill e2e, Qwen3 cache tuning, `n` choices, femto GPU forward:**
  - **Batched Qwen4 prefill e2e (`INF_QWEN4_BATCH=1`, default off):**
    layer-major B=16 path in `qwen4_cpu/gpu`; GDN `attn_qkv_gate` + `ssm_out`
    batched over rows (`record_batch_proj`), per-row mHC/beta/conv/delta/
    router/routed-MoE/combine inside one cmd per layer; QSA layers + PLE per
    row; snapshots clamp chunks to boundaries; final row mirrors token path.
    Greedy A/B (identical outputs): 32 ids 1,127.7→1,062.7 ms (−5.8 %);
    **2058 50,600.1→46,631.7 ms (−7.8 %; wall 62.15→58.02 s)**; **4096 ctx8192
    103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged.
    Batched mHC tried/correct but +15.7 % (32 KB row copies/barriers + 5-WG
    down GEMM) → reverted. Remaining: mHC, QSA projections, router, shared
    expert, `beta_alpha` per-row; routed MoE/QSA attention per row; PLE host
    syncs; grouped MoE next. Report `qwen4_batch_e2e_r130.md`.
  - **Qwen3-30B cache tuning:** `--expert-cache-mib 6144` (69–70 slots/layer;
    65 at 5632) → 24-gen 36.20→34.75 ms/step (40.87→36.00 misses/tok) and
    128-gen 31.30→30.4 ms/step (18.90→14.64); identical greedy ids on all
    recommended runs; upload 5245→4112 MB. Protect/preload/prefill-scoring
    changes no gain (protect slots/8 optimal; full preload best). `INF_MOE_CACHE_FIT=1`
    auto-fits to budget (opt-in, default off; leaves little VRAM/overshoots
    load); 6144 in load ~+0.4–0.9 s, so short one-shot wall can be slower
    while sustained decode wins; 5/43 non-recommended 128-gen runs flipped a
    near-tie id. Report `qwen3_cache_tune_r130.md`; code only `moe.rs` (+29/−4).
  - **OpenAI `n` choices:** chat/completions non-streaming `n` 1..=8; choices
    indices 0..n-1 with own message/text/logprobs/finish; sequential from
    same prompt; temp>0 seeds `seed+i`; prompt counted once, completion summed;
    `stream:true`+`n>1` 400; invalid n 400; n=1 unchanged. Live Qwen3-0.6B
    (chat n=2, logprobs, completions n=2, errors); serve 55 tests.
  - **femto GPU forward prototype (`FemtoGpuForward`):** full token forward on
    gfx1032 (embedding+inverse FWHT → prelude → loop core ×3 incl. attention/
    shortconv/depth mix/router → MoE 8 experts PTQ1_0+SiTU+FWHT → head Q3_K+
    softcap); 48 slot visits on GPU, K/V+shortconv state on device, only
    16-word router readback, expert slices streamed from mmap. Matches CPU
    logits worst max_abs 4.86e-5 / r=1.0, argmax equal every step, greedy
    `[152717,13,68014]`, reset bit-exact; **CPU 1442 vs GPU 287 ms/tok (5.0×)**;
    expert-slice upload 4.5–6.5 ms/layer dominant. 7 ignored femto tests pass;
    12 new shaders; not wired to Runner/serve/snapshots; K/V fixed at open
    (25 MB@ctx64), full-attn pos+1≤4096; no "Hello" 16/16 run yet.
  - Tests: engine **61 passed + 23 ignored** (3 new ignored femto GPU tests),
    gguf 10, model 3, **serve 55**, tokenizer 7 → **136 passed / 23 ignored**.

Full round index:'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round129_handoff.md`; details for\n114–129: `tools/ref/round114_handoff.md` … `round129_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round130_handoff.md`; details for\n114–130: `tools/ref/round114_handoff.md` … `round130_handoff.md`; research:'),
    ('1. **femto-mini phase 2:** PTQ1_0 GEMV + 32-wide FWHT **done round 126** as\n   standalone validated Vulkan kernels (`femto_gpu.rs`; real-weight GEMV\n   max_abs 3.1e-6; FWHT bit-exact; batched gate_up 0.0335 ms/expert). Next:\n   wire engine forward (norms/attention/shortconv/loop MLPs/router/SiTU/head;\n   dense Q3_K/F32/BF16 via existing kernels), expert cache/pool, batched visit\n   scheduling, GPU vs CPU oracle gate (`flow femto` gaps).',
     '1. **femto-mini phase 2:** PTQ1_0 GEMV + FWHT round 126; **round-130 full GPU\n   forward prototype** (`FemtoGpuForward`, 12 shaders) matches CPU logits/\n   argmax/greedy (max_abs 4.86e-5, r=1.0) and runs ~287 ms/tok vs 1.44 s/tok\n   in-run CPU (5.0×), but **not wired** to Runner/serve/snapshots. Expert-slice\n   upload 4.5–6.5 ms/layer dominates. Next: expert-slice cache/pool (projected\n   ~40–60 ms/tok), batched visit scheduling, Runner/serve wiring, "Hello"\n   16/16 oracle gate.'),
    ('   **Batched prefill B=16 is the top perf item** (assessment target 12–20 s\n   for 2058); r129 landed the dense projection primitive (`batch_project`\n   1.36× fair m=16 hybrid, validated) but **no e2e path**: next is grouped MoE\n   + batched mHC/QSA (or async per-row MoE with per-row buffers); `qsa_attend_rows`\n   **default on r128** (−2.4/−4.0/−4.8 % prefill at 2058/4096/8000, identical);',
     '   **Batched prefill B=16 is the top perf item** (assessment target 12–20 s\n   for 2058); r129 dense primitive (`batch_project` 1.36×), **r130 e2e partial\n   path** (`INF_QWEN4_BATCH=1`, default off): GDN qkv/ssm_out batched → 2058\n   **46.6 s** (token 50.6, −7.8 %), 4096 **96.6 s** (−7.1 %), identical outputs;\n   batched mHC was slower and reverted. Next: QSA 5+wo batching, true batched\n   mHC kernel, router/shared expert, grouped MoE; `qsa_attend_rows` **default\n   on r128** (−2.4/−4.0/−4.8 % prefill at 2058/4096/8000, identical);'),
    ('3. **Qwen4 serving usability:** tools **done r126**, buffered streaming deltas\n   + `logit_bias` r127, **json_schema subset + Qwen4 live tool calls + prose\n   around `<tool_call>` done r129**; JSON-object/FSM fuzz r123/126; remaining:\n   general JSON Schema features (order/format/pattern/etc.), incremental\n   (non-buffered) tool deltas, `tool_choice` enforcement, token-id history,\n   GDN snapshot cost.',
     '3. **Qwen4 serving usability:** tools r126, buffered streaming deltas +\n   `logit_bias` r127, json_schema subset + live tool calls/prose r129,\n   **`n` choices (1..=8, non-streaming chat/completions) r130**; remaining:\n   general JSON Schema features (order/format/pattern/etc.), incremental\n   (non-buffered) tool deltas, `tool_choice` enforcement, token-id history,\n   `n>1` streaming, echo/prompt logprobs, GDN snapshot cost.'),
    ('   Qwen4 prefill: headless/split-K/rows(default on)/4k–32k e2e done, r129 dense\n   batch primitive (1.36× fair, not wired), next grouped MoE/QSA/mHC batching +\n   MTP verify; Magnitude prefetch **held-out round 129 disproves r127 positive\n   (xlayer_all −0.245 ms/tok within-trace, LOPO admits 0; token/bigram +0.19/\n   +0.14 but eviction negative) → TUNE / do not wire**; hot-set/cache tuning\n   first;\n   femto phase 2 first slice done (PTQ1_0 GEMV + FWHT), engine wiring next;\n   multi-track prefix donor sharing/small serving wins remain.',
     '   Qwen4 prefill: headless/split-K/rows(default on)/4k–32k e2e done, r129\n   dense primitive, **r130 e2e GDN-batch path (2058 −7.8 %, 4096 −7.1 %,\n   `INF_QWEN4_BATCH=1`)**, next QSA/mHC/router/shared + grouped MoE + MTP\n   verify; Magnitude prefetch held-out r129 disproves r127 positive → TUNE/do\n   not wire; **r130 cache tuning is the cheap lever: `--expert-cache-mib 6144`\n   / 69–70 slots −3–4 % step, identical ids; `INF_MOE_CACHE_FIT=1` opt-in**;\n   femto full GPU forward prototype r130 (5× CPU, not wired), expert cache/\n   Runner wiring next; multi-track prefix donor sharing/small serving wins\n   remain.'),
])

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  verified); remaining: general JSON Schema features (order/format/pattern/\n  numeric/length/etc.), incremental tool-call deltas, `tool_choice`\n  enforcement, token-id history; keep single-flight contract documented.',
     '  verified); **`n` choices 1..=8 (non-streaming chat/completions) done round\n  130** (per-choice logprobs/tools; prompt counted once, completion summed;\n  `stream:true`+`n>1` 400; live Qwen3); remaining: general JSON Schema\n  features (order/format/pattern/numeric/length/etc.), incremental tool-call\n  deltas, `tool_choice` enforcement, token-id history, `n>1` streaming;\n  keep single-flight contract documented.'),
    ('   Next: batched prefill B=8..32: **round-129 dense `batch_project` primitive**\n   (hybrid 1.36× fair m=16, validated; not wired) — layer-major still blocked by\n   per-token `record_moe_gpu` syncs + per-row QSA + unbatched mHC/PLE; next\n   grouped MoE + batched QSA/mHC or async per-row MoE; row kernel default on\n   r128; estimate ~12–20 s for 2058 once wired; MTP verify next.',
     '   **Round-130 batch e2e (`INF_QWEN4_BATCH=1`, default off):** layer-major\n   B=16; GDN qkv_gate+ssm_out batched; QSA/PLE/MoE per row; 2058 50.6→46.6 s\n   (−7.8 %), 4096 104.0→96.6 s (−7.1 %), identical greedy; batched mHC\n   slower (+15.7 %) reverted. Next: QSA 5+wo, true batched mHC, router/\n   shared expert, grouped/async MoE; estimate 12–20 s needs grouped MoE;\n   row kernel default on r128; MTP verify next.'),
    ('   +0.19/+0.14 but eviction negative; TUNE / do not wire stands (§12).\n   Original notes: verified economic gate',
     '   +0.19/+0.14 but eviction negative; TUNE / do not wire stands (§12).\n   **Round-130 cache tuning (cheap lever, done):** `--expert-cache-mib 6144`\n   (69–70 slots/layer vs 65) gives −3–4 % step (24-gen 36.2→34.75 ms; 128-gen\n   31.3→30.4 ms), misses 40.9→36.0 / 18.9→14.6, identical ids; protect/\n   preload/prefill-scoring no gain; `INF_MOE_CACHE_FIT=1` opt-in auto-fit\n   (default off; load cost/VRAM pressure); short-run wall tradeoff. Report\n   `tools/ref/qwen3_cache_tune_r130.md`.\n   Original notes: verified economic gate'),
    ('5. **femto phase 2** (P1): PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +',
     '5. **femto phase 2** (P1): **round-130 full GPU forward prototype**\n   (`FemtoGpuForward`, 12 shaders) matches CPU logits/argmax/greedy (max_abs\n   4.86e-5, r=1.0), ~287 ms/tok vs 1.44 s/tok in-run CPU (5.0×), expert-slice\n   upload dominant (4.5–6.5 ms/layer); 7 ignored femto tests; **not wired** to\n   Runner/serve/snapshots. Next: expert-slice cache/pool (~40–60 ms/tok\n   projected), batched visits, Runner wiring, "Hello" 16/16 oracle gate.\n   PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +'),
])

# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('batch B=16 target 12–20 s; r129 dense `batch_project` primitive 1.36× fair\n   m=16, e2e blocked on MoE/QSA/mHC batching; MTP blk.40 30 tensors/464 MiB;',
     'batch B=16 target 12–20 s; r129 dense `batch_project` primitive; r130 e2e\n   GDN-batch path 2058 46.6 s / 4096 96.6 s (−7.8/−7.1 %, identical), remaining\n   mHC/QSA/router/shared + grouped MoE; MTP blk.40 30 tensors/464 MiB;'),
    ('FSM fuzz. *Round 128:* rows default on + quiet 4k/8k/16k/32k e2e. *Round 129:*\n   `batch_project` dense primitive (1.36× fair m=16, not wired; MoE/QSA syncs\n   block e2e); `json_schema` subset + Qwen4 live tools/prose; prefetch held-out\n   kills r127 positive (xlayer_all −0.245 ms/tok, LOPO 0; token/bigram +0.19/\n   +0.14, eviction negative) → TUNE. *Next:* grouped MoE + batched QSA/mHC\n   (or async per-row MoE) for `INF_QWEN4_BATCH`; MTP verify; incremental tool\n   deltas + general schema features.',
     'FSM fuzz. *Round 128:* rows default on + quiet 4k/8k/16k/32k e2e. *Round 129:*\n   `batch_project` dense primitive; `json_schema` subset + Qwen4 live tools/\n   prose; prefetch held-out kills r127 positive (xlayer_all −0.245 ms/tok,\n   LOPO 0; token/bigram +0.19/+0.14, eviction negative) → TUNE. *Round 130:*\n   Qwen4 batch e2e GDN path (`INF_QWEN4_BATCH=1`, 2058 −7.8 %, 4096 −7.1 %,\n   batched mHC slower/reverted); Qwen3 cache tuning (`--expert-cache-mib\n   6144`/auto-fit, 69–70 slots, −3–4 %, identical ids; policy tweaks no gain);\n   `n` choices; femto full GPU forward prototype (5× CPU, not wired). *Next:*\n   QSA/mHC/router/shared batching + grouped MoE; femto expert cache + Runner\n   wiring; incremental tool deltas + general schema features; MTP verify.'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–129 | `round113_handoff.md` … `round129_handoff.md` |',
     '| 113–130 | `round113_handoff.md` … `round130_handoff.md` |'),
    ('batch_project primitive, json_schema subset, Qwen4 live tools/prose, held-out prefetch replay |',
     'batch_project primitive, json_schema subset, Qwen4 live tools/prose, held-out prefetch replay, Qwen4 batch e2e (`INF_QWEN4_BATCH`), Qwen3 cache tuning (`--expert-cache-mib 6144`/`INF_MOE_CACHE_FIT`), OpenAI `n` choices, femto GPU forward prototype |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 130' not in s:
    s = s.rstrip() + '''

## Round 130 — Qwen4 batched prefill e2e, cache tuning, `n` choices, femto GPU forward

- **Qwen4 batched prefill e2e (`INF_QWEN4_BATCH=1`, default off):** layer-major
  B=16 path in `qwen4_cpu/gpu`; GDN `attn_qkv_gate` + `ssm_out` batched over
  rows (`record_batch_proj`), per-row mHC/beta/conv/delta/router/routed-MoE/
  combine inside one ring command buffer per layer; QSA layers + PLE per row;
  snapshots clamp chunks to boundaries; final row mirrors token path. Greedy
  A/B (identical outputs): 32 ids 1,127.7→1,062.7 ms (−5.8 %); **2058
  50,600.1→46,631.7 ms (−7.8 %; wall 62.15→58.02 s)**; **4096 ctx8192
  103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged.
  Batched mHC correct but +15.7 % (32 KB row copies/barriers, 5-WG down GEMM)
  → reverted. Remaining: mHC, QSA 5+wo, router, shared expert, `beta_alpha`
  per row; routed MoE/QSA attention per row; PLE host syncs. Report
  `tools/ref/qwen4_batch_e2e_r130.md`.
- **Qwen3-30B cache tuning:** `--expert-cache-mib 6144` (69–70 slots/layer vs
  65) → 24-gen 36.20→34.75 ms/step (40.87→36.00 misses/tok), 128-gen
  31.30→30.4 ms/step (18.90→14.64), identical greedy ids on all recommended
  runs; upload 5245→4112 MB. Protect/preload/prefill-scoring changes no gain;
  `INF_MOE_CACHE_FIT=1` opt-in auto-fit (default off; load cost/VRAM pressure);
  6144 load ~+0.4–0.9 s so one-shot wall can be slower while sustained decode
  wins; 5/43 non-recommended 128-gen runs flipped a near-tie id. Code only
  `moe.rs` (+29/−4); report `tools/ref/qwen3_cache_tune_r130.md`.
- **OpenAI `n` choices (`server.rs`):** chat/completions non-streaming `n`
  1..=8; choices 0..n-1 with own message/text/logprobs/finish; sequential from
  same prompt; temp>0 seeds `seed+i`; prompt counted once, completion summed;
  `stream:true`+`n>1` 400; invalid n 400; n=1 unchanged. Live Qwen3-0.6B
  (chat n=2, logprobs, completions n=2, errors); serve 55 tests.
- **femto GPU forward prototype (`FemtoGpuForward`):** full token forward on
  gfx1032 (embedding+inverse FWHT → prelude → loop core ×3 incl. attention/
  shortconv/depth mix/router → MoE 8 experts PTQ1_0+SiTU+FWHT → head Q3_K+
  softcap); 48 slot visits on GPU, K/V+shortconv state device-resident, only
  16-word router readback, expert slices streamed from mmap. Matches CPU
  logits worst max_abs 4.86e-5 / r=1.0, argmax equal every step, greedy
  `[152717,13,68014]`, reset bit-exact; **CPU 1442 vs GPU 287 ms/tok (5.0×)**;
  expert-slice upload 4.5–6.5 ms/layer dominant. 12 new shaders; 7 ignored
  femto tests pass; **not wired** to Runner/serve/snapshots; K/V fixed at open
  (25 MB@ctx64), full-attn pos+1≤4096; no "Hello" 16/16 run yet.
- **Tests/build:** `cargo test --release --workspace` green — engine **61
  passed + 23 ignored**, gguf 10, model 3, **serve 55**, tokenizer 7 (**136
  passed / 23 ignored**); release rebuilt. Logs `scan_work/r130_tests.log`,
  `r130_build.log`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen3, qwen4, femto,
  STATUS, PLAN, PRIOR_ART, ROUNDS, tools README, `round130_handoff.md`,
  `qwen4_batch_e2e_r130.md`, `qwen3_cache_tune_r130.md`.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–129',
                  '# Round index — rounds 1–112 + follow-ups 113–130', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 130 docs part 2 updated')
