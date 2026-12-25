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


def rtail(p, start, new):
    s = read(p)
    i = s.index(start)
    write(p, s[:i] + new)


# ------------------------------------------------------------------ README (Qwen4 r131 note + perf row fix)
rline('README.md', '| Qwen4-35B-A3B (`qwen4exp`) |',
      '| Qwen4-35B-A3B (`qwen4exp`) | `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse; `INF_QWEN4_BATCH=1` prefill −7–8 % (r130; r131 QSA/mHC attempts slower → r130 retained) |')
rline('README.md', '| Qwen4-35B-A3B IQ3_XXS |',
      '| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 52.6 s prefill / 32.7 ms/step; 4096-tok ctx8192: 104.8 s / 30.2 ms/step (r128 rows on; 109.2 s / 31.4 rows-off); 8000: 213.3 s / 32.2 ms; 16000: 451.8 s / 34.5 ms; 32000: 1026.5 s / 41.2 ms; **r130 `INF_QWEN4_BATCH=1`: 2058 46.6 s, 4096 96.6 s (−7.8/−7.1 %); r131 QSA/mHC batch attempts slower (+2.2–2.7 s) → r130 retained** |')
rw('README.md', [
    ('`INF_QWEN4_BATCH=1` layer-major B=16 prefill (round 130,\n  default off; GDN qkv/ssm_out batched; 2058 −7.8 %, 4096 −7.1 %);',
     '`INF_QWEN4_BATCH=1` layer-major B=16 prefill (round 130,\n  default off; GDN qkv/ssm_out batched; 2058 −7.8 %, 4096 −7.1 %; r131\n  QSA-projection/mHC batch attempts were +2.2–2.7 s slower → reverted);'),
])

# ------------------------------------------------------------------ qwen4.md
rbetween('docs/MODELS/qwen4.md',
         '- **Batched prefill (round 130 e2e, default off):**',
         '- **QSA GPU limit**:',
         '''- **Batched prefill (round 130 e2e, default off; r131 attempts negative):** `INF_QWEN4_BATCH=1` enables a layer-major B=16 path (`Qwen4Cpu::prefill`/`prefill_with_snapshots`; `=0`/unset = token path; eligibility needs GPU MoE+QSA+PLE, single PLE layer, `!trace`, fits ctx; else silently token path). Per chunk: initial residuals staged in `batch_res[16]`, one ring command buffer per layer; **GDN layers** batch `attn_qkv_gate` (hidden→12288) and `ssm_out` (4096→hidden) over rows via `record_batch_proj`, with per-row mHC/`beta_alpha`/`q35_conv`/`q4_delta_gnorm`/router/routed-MoE/combine; **QSA layers** and the **PLE layer** stay per row; final row of the final chunk skips its MoE combine so `finish_head` matches the token path; snapshots clamp chunks to `snap_after` boundaries; remainder `m<16` same path. Greedy A/B (identical outputs): 32 ids 1,127.7→1,062.7 ms (−5.8 %); **2058 50,600.1→46,631.7 ms (−7.8 %; 40.7→44.1 tok/s; wall 62.15→58.02 s)**; **4096 ctx8192 103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged; repeat r131 2058 token 51,023.0→47,351.0 ms (−7.2 %). **Round-131 attempts (reverted; files byte-identical to r130):** QSA-projection batching only (2058 off 51,057.0→on 50,018.0 ms, −2.0 %, **+2.67 s worse than r130 batch**; 32 ids 1,076.7 vs 1,144.6); QSA + true batched mHC (4 new `mhc_*_batch.comp` shaders, flat residual, batched down/up/combine; 2058 off 50,767.4→on 49,582.8 ms, **+2.23 s worse than r130 batch**; 32 ids 1,106.8 vs 1,132.6); both exact `" The capital"`. Why: QSA `idx_q/idx_k/wk/wv` are BF16 on all 10 layers → cannot batch-GEMM (PackedGemv host sync); only `wq` (2048→8192) + `wo` (4096→2048) batch, needing host-visible `batch_o` staging + 5×16 row copies into device-local O slots + per-row mixed/qsa_attn copies/barriers; batched mHC recovered only ~0.4 s over QSA-only (down `[8192→260]` Q8_0 has 9 WGs low occupancy; per-row mixed→`mhc_mix_dev` 8 KB, qkv→`gdn_qkvz` 48 KB, gn→`batch_x` 16 KB, moe_out→`batch_moe` 8 KB copies + combine remain). Short default-on prototype: 8 ids 436.2 vs 384.9 ms (+13.3 % slower), 16 ids 628.1 vs 643.8 (−2.4 %), 5 ids ineligible → any future default-on needs ≥16–24-token threshold. Next ideas: device-local staging, dedicated multi-row mHC-down kernel, row-strided shader offsets, grouped/async MoE. Reports [qwen4_batch_r131.md](../../tools/ref/qwen4_batch_r131.md), [qwen4_batch_e2e_r130.md](../../tools/ref/qwen4_batch_e2e_r130.md), [qwen4_batch_prefill_r129.md](../../tools/ref/qwen4_batch_prefill_r129.md).
- **QSA GPU limit**:''')

# ------------------------------------------------------------------ STATUS
rline('docs/STATUS.md', '| OpenAI-compatible serve:',
      '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, non-streaming `logprobs`/`top_logprobs` (round 121), `response_format: json_object` constrained decoding (round 123), `json_schema` subset (round 129), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls` (prose around calls kept as `content` since round 129) + tool round-trips + **incremental streaming tool deltas (round 131: prose as generated, JSON name/start + argument fragments at close, XML calls at block close)**, `logit_bias` (round 127), `n` choices 1..=8 non-streaming chat/completions (round 130), assistant token-id history (round 131; `INF_TOKEN_HISTORY=0` off), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no general JSON Schema beyond subset; token history only helps non-canonical tokenizations; one model per process |')
rline('docs/STATUS.md', '| Qwen4 |',
      '| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 attention round 122; tiled scorer + radix top-k select round 124; row-oriented 8-heads/KV attention default on round 128, `INF_QWEN4_QSA_ROWS=0` off), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. **Round-130 batched prefill** (`INF_QWEN4_BATCH=1`, default off): layer-major B=16, GDN qkv_gate+ssm_out batched, QSA/PLE/MoE per row; greedy identical, 2058 −7.8 %, 4096 −7.1 %. Round-131 QSA-projection + batched-mHC experiments were slower (+2.2–2.7 s at 2058) → reverted; r130 path retained (repeat −7.2 %). |')
rline('docs/STATUS.md', '| femto-mini |',
      '''| Muse | GPU layer offload + GPU attention/KV (`--ngl`); DFlash2/prompt-lookup; vision; **round-131 opt-in GPU verify/prefill chunks** (`INF_MUSE_GPU_VERIFY=1`: p2 verify −27 %, 16-gen −17 %; `INF_MUSE_GPU_PREFILL=1`: short prompt −22 %; ids identical on p2 n16/n24/n32 + prompt-lookup; near-tie caveat → opt-in) | 
| femto-mini | Phase 1 CPU reference: PTQ1_0 (type 143) loader/dequant, Inkling2/Prism config, tokenizer `inkling2`+`ignore_merges`, Hadamard folding, full f32 forward, snapshots ≤256 positions. **Round-130 GPU forward prototype** (`FemtoGpuForward`, 12 shaders) matched CPU logits/argmax/greedy (max_abs 4.86e-5, r=1.0). **Round-131 GPU engine** (`--femto-gpu` on run/chat or `INF_FEMTO_GPU=1`, default off + CPU fallback; serve via env only): LRU expert-slice cache 1232 slots/2046 MiB, 79.7 % hits, upload 129.6 MB/tok (−80.6 %), **143–145 ms/tok** (2.0× r130; ~10× in-run CPU/28× CLI CPU); Hello 16/16 + prompt1 8/8 exact; snapshots replay (`supports_state_snapshot()==false`); no batched/parallel visits yet (~82 ms/tok per-visit floor). |''')
rw('docs/STATUS.md', [
    ('''  - Tests: engine **61 passed + 23 ignored** (3 new ignored femto GPU tests),
    gguf 10, model 3, **serve 55**, tokenizer 7 → **136 passed / 23 ignored**.

Full round index:''',
     '''  - Tests: engine **61 passed + 23 ignored** (3 new ignored femto GPU tests),
    gguf 10, model 3, **serve 55**, tokenizer 7 → **136 passed / 23 ignored**.
- **131 — streaming tools, token history, femto GPU engine, Muse GPU verify, Qwen4 batch experiments:**
  - **Incremental tool-call streaming (serve-tools, server.rs only):** removed the
    buffered handler; `ToolStreamParser` emits prose `delta.content` as
    generated (holds only partial `<tool_call>`/think suffix), Qwen3 JSON
    start chunk when `"name"` parses + canonical argument fragments at
    argument/top-level close, Qwen4 XML each call at `</tool_call>` close;
    lazy role chunk, finish `tool_calls` iff any call, usage + `[DONE]`;
    malformed falls back to raw content (malformed-after-name keeps start +
    raw span); `n>1` stream 400; no-tools/`tool_choice:none` unchanged.
    Live: Qwen3 start/name +179 ms, args +244, finish +258 (old first delta ==
    finish); Qwen4 first content 1.25 s before finish, call 70 ms before;
    streamed content+args == non-stream for both; 2-call prompts emit both.
    13 new `tool_stream_*` tests replace 7 buffered; serve 65.
  - **Assistant token-id history (serve-history + wiring):**
    `Tokenizer::encode_with_overrides` (GPT-2/SPM state semantics; 11 tokenizer
    tests) + `history.rs` (`TokenHistory` LRU cap `INF_TOKEN_HISTORY`=64/0 off;
    `sanitize_messages` PUA sentinels before last user; `derive_content_ids`;
    6 tests) wired into `handle_chat` (sanitize → render → overrides; record
    plain chat only; `INF_TOKEN_HISTORY_DEBUG=1`). Live 2-turn Qwen4/Qwen3:
    record/sanitize debug confirms `ids == re-encode`, `overrides=1`, but
    `cached_tokens` delta **0** (Qwen4 43→43, Qwen3 21→21) — canonical
    generations already matched; 6/6 sampled outputs canonical. Mechanism
    verified with differing ids in unit test; only helps non-canonical
    tokenizations; Qwen3 non-think think scaffold not in history rendering.
  - **femto GPU engine (`--femto-gpu`/`INF_FEMTO_GPU=1`, default off):** LRU
    expert-slice cache (1.74 MB/slot; default pool min(free−384 MiB, 2048 MiB)
    = 1232 slots/2046 MiB; `INF_FEMTO_GPU_EXPERT_MB`; 3072 MiB tested),
    `FemtoCpu.gpu` dispatch + CPU fallback on GPU open/alloc failure, CLI flag
    on run/chat; GPU snapshots unsupported → replay. **Hello 16/16, prompt1
    8/8 exact**; 79.7 % hits, upload 129.6 MB/tok (−80.6 %), **143–145
    ms/tok** vs 287 ms r130 and 4.04 s/tok CPU CLI; 7 ignored GPU tests +
    `expert_cache_lru_policy`; serve-env not live-tested; fallback not forced.
  - **Muse GPU verify/prefill (`INF_MUSE_GPU_VERIFY=1`/`INF_MUSE_GPU_PREFILL=1`,
    opt-in):** offloaded layers' 8 matmuls + head for verify chunks m≤16
    (DFlash/prompt-lookup) via new `muse_gemm_iq3_soa.comp` (bit-identical to
    generic on 4 shapes) + existing Q4_K/Q5_K kernels; prompt chunks m≤64;
    CPU keeps norms/attention/gate/KV. p2 DFlash k14: verify 1883→1368 ms
    (−27 %), 16-gen 2651→2196 ms (−17 %; 6.0→7.3 tok/s); n24 5093→4367, n32
    5506→4692; prompt-lookup k8 n16 gen 2784→2153 ms (−23 %); short-prompt
    prefill −22 %; p2 prefill +2–5 % (neutral); ids identical p2 n16/n24/n32
    + prompt-lookup; near-tie flip on short-prompt DFlash vs CPU verify (GPU
    matches base greedy) → keep opt-in; 2 new ignored GPU tests.
  - **Qwen4 batch next slice (batch2): NEGATIVE — r130 path retained.** QSA
    projection batching only: 2058 51,057→50,018 ms (−2.0 %), +2.67 s worse
    than r130 batch; QSA + true batched mHC (4 shaders): 50,767→49,583 ms
    (−2.3 %), +2.23 s worse; both exact `" The capital"`; 4096 run
    asymmetric/ignored. r130 GDN-only repeat 51,023→47,351 ms (−7.2 %).
    QSA `idx_q/idx_k/wk/wv` are BF16 → only wq+wo batchable; staging/copies/
    barriers exceed GEMV savings; mHC down 9-WG/low occupancy. Short default-on
    prototype: 8 ids +13.3 % slower, 16 ids −2.4 % → default-on needs ≥16–24
    tokens. `qwen4_gpu/cpu` byte-identical to a7ab820; mHC shaders moved out.
    Report `qwen4_batch_r131.md`.
  - Tests: engine **62 passed + 25 ignored** (femto cache test; 2 new ignored
    Muse GPU tests), gguf 10, model 3, **serve 65**, tokenizer **11** →
    **151 passed / 25 ignored**; release build green.

Full round index:'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round130_handoff.md`; details for\n114–130: `tools/ref/round114_handoff.md` … `round130_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round131_handoff.md`; details for\n114–131: `tools/ref/round114_handoff.md` … `round131_handoff.md`; research:'),
])

rtail('docs/STATUS.md', '## Next steps (ranked; details in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md))',
'''## Next steps (ranked; details in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md))

1. **femto-mini GPU:** round-131 engine is opt-in usable (`--femto-gpu`,
   ~143–145 ms/tok, 79.7 % cache hits, Hello 16/16 + prompt1 8/8 exact).
   Remaining: merge phase2(i)+phase1(i+1) submits / batched visits to cut the
   ~82 ms/tok per-visit floor, wider cache/pool (>3072 MiB untested), GPU
   snapshot/replay docs, serve-env live test, fallback-force test, then
   maybe auto-enable for long generations.
2. **Qwen4 long-context/perf:** r130 batch e2e remains the baseline
   (`INF_QWEN4_BATCH=1`, 2058 46.6–47.4 s / 4096 96.6 s, −7–8 %); r131
   QSA-projection + batched-mHC attempts were slower (+2.2–2.7 s) and
   reverted. Next: device-local staging, dedicated multi-row mHC-down kernel
   / row-strided shader offsets, grouped/async MoE, then QSA wq+wo; MTP first
   (blk.40 30 tensors/464 MiB, est. 1.1–1.3×), DFlash2 second; 8k/16k/32k
   rows+radix numbers unchanged (`qwen4_batch_mtp_assessment.md`).
3. **Serving:** tools streaming now incremental (JSON args at close; XML at
   block close), token history wired (no gain on canonical generations — only
   non-canonical tokenizations; verify with adversarial/non-canonical outputs
   before relying on it). Remaining: `tool_choice` enforcement (`required`/
   named), `n>1` streaming, `echo`/prompt logprobs, streaming logprobs,
   general JSON Schema features (order/format/pattern/numeric/length),
   multi-turn history for tools/thinking shapes.
4. **Muse:** round-131 opt-in GPU verify/prefill (`INF_MUSE_GPU_VERIFY=1`,
   `INF_MUSE_GPU_PREFILL=1`) cut p2 16-gen −17 %, verify −27 %, short prompt
   −22 % with identical ids on tested shapes; near-tie caveat on short-prompt
   DFlash (GPU matches base greedy) → opt-in. Next: faster IQ3_XXS GEMM
   (~0.8 TFLOPS; ffn 458 ms of 648 ms GPU stage), chunk attention/KV on GPU,
   auto m≤16 prefill gate, near-tie sweep, draft on GPU.
5. **Docs/goal 6:** keep active docs current; archive round notes as they land.
6. **Prior-art follow-ups (round 116 scan, verified round 117; [PRIOR_ART §6](PRIOR_ART.md), PLAN P7):**
   Qwen4 prefill: r130 e2e GDN-batch path (2058 −7.8 %, 4096 −7.1 %); r131
   QSA/mHC batching negative → device-local staging/dedicated kernels next;
   Magnitude prefetch held-out r129 disproves r127 positive → TUNE/do not
   wire; r130 cache tuning `--expert-cache-mib 6144`/`INF_MOE_CACHE_FIT=1`
   −3–4 % step, identical ids; femto GPU engine r131 (~143–145 ms/tok,
   Hello 16/16) and Muse GPU verify/prefill r131 (opt-in); multi-track prefix
   donor sharing/small serving wins remain.
''')

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  `stream:true`+`n>1` 400; live Qwen3); remaining: general JSON Schema\n  features (order/format/pattern/numeric/length/etc.), incremental tool-call\n  deltas, `tool_choice` enforcement, token-id history, `n>1` streaming;\n  keep single-flight contract documented.',
     '  `stream:true`+`n>1` 400; live Qwen3); **round-131 incremental streaming\n  tools** (prose as generated; JSON name/start + canonical args at close; XML\n  calls at block close; malformed raw fallback; 13 tests; live Qwen3/Qwen4)\n  and **assistant token-id history** (`encode_with_overrides`, `history.rs`,\n  `INF_TOKEN_HISTORY`=64/0 off; live cached delta 0 on canonical generations —\n  helps only non-canonical tokenizations); remaining: general JSON Schema\n  features (order/format/pattern/numeric/length/etc.), `tool_choice`\n  enforcement, `n>1` streaming, `echo`/prompt logprobs, streaming logprobs,\n  tools/think history shapes; keep single-flight contract documented.'),
    ('   **Round-130 batch e2e (`INF_QWEN4_BATCH=1`, default off):** layer-major\n   B=16; GDN qkv_gate+ssm_out batched; QSA/PLE/MoE per row; 2058 50.6→46.6 s\n   (−7.8 %), 4096 104.0→96.6 s (−7.1 %), identical greedy; batched mHC\n   slower (+15.7 %) reverted. Next: QSA 5+wo, true batched mHC, router/\n   shared expert, grouped/async MoE; estimate 12–20 s needs grouped MoE;\n   row kernel default on r128; MTP verify next.',
     '   **Round-130 batch e2e (`INF_QWEN4_BATCH=1`, default off):** layer-major\n   B=16; GDN qkv_gate+ssm_out batched; QSA/PLE/MoE per row; 2058 50.6→46.6 s\n   (−7.8 %; r131 repeat 51.0→47.4, −7.2 %), 4096 104.0→96.6 s (−7.1 %),\n   identical greedy. **Round-131 attempts negative:** QSA-only (wq+wo; BF16\n   idx_q/idx_k/wk/wv not batchable) 50,018 ms and QSA+true batched mHC\n   49,583 ms at 2058 — +2.2–2.7 s worse than r130 batch; reverted, files\n   byte-identical to a7ab820. Next: device-local staging, dedicated multi-row\n   mHC-down kernel/row-strided offsets, grouped/async MoE, then QSA wq+wo;\n   estimate 12–20 s needs grouped MoE; row kernel default on r128; MTP verify\n   next.'),
    ('### P4 — Muse\n- **GPU prompt/DFlash verify** (1–2 weeks) so DFlash is clearly ahead of\n  CPU-only on short prompts; current verify is CPU and can lose to baseline.\n- Long-context q8 KV only if ≥16k Muse context matters (host KV currently f32).\n- Vision long-prompt/`--ngl` behavior documented; no HTTP image fetch.',
     '### P4 — Muse\n- **GPU prompt/DFlash verify:** round-131 opt-in paths done (`INF_MUSE_GPU_VERIFY=1`:\n  verify chunks m≤16, p2 verify 1883→1368 ms −27 %, 16-gen 2651→2196 ms\n  −17 %; `INF_MUSE_GPU_PREFILL=1`: prompt m≤64, short-prompt −22 %, p2\n  neutral/slower; ids identical on tested shapes; near-tie caveat → opt-in).\n  Next: faster IQ3_XXS GEMM (~0.8 TFLOPS; ffn 458 ms of 648 ms GPU stage),\n  chunk attention/KV on GPU, auto m≤16 prefill gate, near-tie sweep, CPU\n  verify still the reference.\n- Long-context q8 KV only if ≥16k Muse context matters (host KV currently f32).\n- Vision long-prompt/`--ngl` behavior documented; no HTTP image fetch.'),
    ('   Round-127 reduced-cache 160-decode traces gave +0.09–0.18 ms/tok at full\n   contention (sign flip vs r126 −0.15) but below the ≥2 correct/tok and\n   +0.5 ms/tok go/no-go; r129 held-out calibration (5 traces) removes the r127\n   positive: xlayer_all −0.245 ms/tok within-trace, LOPO admits 0; token/bigram\n   +0.19/+0.14 but eviction negative; TUNE / do not wire stands (§12).',
     '   Round-127 reduced-cache 160-decode traces gave +0.09–0.18 ms/tok at full\n   contention (sign flip vs r126 −0.15) but below the ≥2 correct/tok and\n   +0.5 ms/tok go/no-go; r129 held-out calibration (5 traces) removes the r127\n   positive: xlayer_all −0.245 ms/tok within-trace, LOPO admits 0; token/bigram\n   +0.19/+0.14 but eviction negative; TUNE / do not wire stands (§12).\n   **Round-130 cache tuning done (cheap lever):** `--expert-cache-mib 6144` /\n   69–70 slots −3–4 % step, identical ids; `INF_MOE_CACHE_FIT=1` opt-in;\n   protect/preload/prefill-scoring no gain; reports `qwen3_cache_tune_r130.md`,\n   `prefetch_replay.md` §12. No prefetch wiring.'),
    ('5. **femto phase 2** (P1): **round-130 full GPU forward prototype**\n   (`FemtoGpuForward`, 12 shaders) matches CPU logits/argmax/greedy (max_abs\n   4.86e-5, r=1.0), ~287 ms/tok vs 1.44 s/tok in-run CPU (5.0×), expert-slice\n   upload dominant (4.5–6.5 ms/layer); 7 ignored femto tests; **not wired** to\n   Runner/serve/snapshots. Next: expert-slice cache/pool (~40–60 ms/tok\n   projected), batched visits, Runner wiring, "Hello" 16/16 oracle gate.\n   PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +',
     '5. **femto phase 2** (P1): round-130 GPU forward prototype (`FemtoGpuForward`)\n   matched CPU logits/argmax/greedy; **round-131 GPU engine** adds LRU\n   expert-slice cache (1232 slots/2046 MiB default; 79.7 % hits, upload\n   129.6 MB/tok −80.6 %), `FemtoCpu.gpu` dispatch + CPU fallback, CLI\n   `--femto-gpu`/`INF_FEMTO_GPU=1`; **143–145 ms/tok** (2.0× r130), Hello\n   16/16 + prompt1 8/8 exact, 7 ignored + 1 new non-ignored test; GPU snapshots\n   unsupported (replay), serve-env untested. Remaining: merge phase2(i)+\n   phase1(i+1) submits / batched visits (~82 ms/tok per-visit floor), wider\n   pool, serve live test, fallback-force test. PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +'),
    ('   pool across tracks + LRU caps (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); live\n   serve: A/B switch-back restored 28/28 298 ms, B 16/28 704 ms, A turn-2 35/53\n   873 ms, B turn-2 35/52 715 ms. `/slots` + `/metrics` diagnostics landed round\n   119; snapshot persistence done round 120 (`INF_SNAP_DIR`). Still open:\n   token-id history, grammar/JSON, and (only if snapshot copy cost matters)',
     '   pool across tracks + LRU caps (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); live\n   serve: A/B switch-back restored 28/28 298 ms, B 16/28 704 ms, A turn-2 35/53\n   873 ms, B turn-2 35/52 715 ms. `/slots` + `/metrics` diagnostics landed round\n   119; snapshot persistence done round 120 (`INF_SNAP_DIR`); token-id history\n   wired round 131 (live cached delta 0 on canonical generations). Still open:\n   grammar/JSON general features, and (only if snapshot copy cost matters)'),
])

# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('   `n` choices; femto full GPU forward prototype (5× CPU, not wired). *Next:*\n   QSA/mHC/router/shared batching + grouped MoE; femto expert cache + Runner\n   wiring; incremental tool deltas + general schema features; MTP verify.',
     '   `n` choices; femto full GPU forward prototype (5× CPU, not wired). *Round\n   131:* Qwen4 QSA/mHC batch attempts negative (+2.2–2.7 s vs r130 batch) →\n   reverted; incremental tool-call streaming + token-id history; femto GPU\n   engine + cache (143–145 ms/tok, Hello 16/16, `--femto-gpu`); Muse opt-in GPU\n   verify/prefill (p2 verify −27 %, 16-gen −17 %). *Next:* Qwen4 device-local\n   staging/dedicated mHC-down + grouped MoE; femto batched visits; tool_choice\n   / n>1 streaming / general schema; MTP verify; Muse faster IQ3 GEMM.'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = read(p)
if '## Round 131' not in s:
    s = s.rstrip() + '''

## Round 131 — incremental tool streaming, token history, femto GPU engine, Muse GPU verify, Qwen4 batch experiments

- **Incremental tool-call streaming (`serve-tools`, `server.rs` only):**
  replaced buffered `handle_chat_tool_stream`/`chat_buffered_stream_chunks`
  with `ToolStreamParser` (Start/Think/ThinkAfter/Prose/Block/RawFallback) +
  incremental JSON scanners/fragment splitter; prose outside `<tool_call>`
  streams as `delta.content` as generated; Qwen3 JSON start chunk when `"name"`
  parses, canonical argument fragments (sorted keys/compact, concat ==
  non-stream `arguments_string()`) at argument/top-level close; Qwen4 XML each
  call at `</tool_call>` close; lazy role chunk, finish `tool_calls` iff any
  call, usage + `[DONE]`; malformed raw fallback (malformed-after-name keeps
  start + raw span); `n>1` stream 400; no-tools/`tool_choice:none` unchanged.
  Live: Qwen3 name +179 ms/args +244/finish +258 (name 79 ms, args 14 ms
  before finish; old first delta == finish); Qwen4 first content 1.25 s before
  finish, call 70 ms before (run2); streamed content+args == non-stream both;
  2-call prompts both calls in order. 13 new `tool_stream_*` tests replace 7
  buffered; serve 65 tests. Report `tools_stream_r131.md`.
- **Assistant token-id history (`serve-history` + lead wiring):**
  `Tokenizer::encode_with_overrides` (left-to-right sentinel scan; longer/earlier
  tie-break; GPT-2 single-BOS + text-derived double-BOS dedupe; SPM
  `prepend_space` state across segments; empty ids delete; 4 new tests,
  tokenizer 11) + new `history.rs` (`TokenHistory` LRU cap `INF_TOKEN_HISTORY`
  default 64/0 off; `for_arch` qwen3*/qwen35*/qwen4exp/ernie4_5-moe only;
  `sanitize_messages` PUA sentinel `U+E000 DSHTOK{nonce}_{k} U+E001` for plain
  assistant history before last user, collision-checked against all fields;
  `derive_content_ids` exact/EOS-tail rules; 6 tests) wired into `handle_chat`
  (sanitize→render→`encode_with_overrides`; record plain chat only when
  `!tools && !think && n==1 && no images && no stop strings`;
  `INF_TOKEN_HISTORY_DEBUG=1`). Live 2-turn Qwen4/Qwen3: debug confirms
  `record ids == re-encode` and `sanitize overrides=1`, but `cached_tokens`
  delta **0** (Qwen4 43→43, Qwen3 21→21): canonical generations already
  matched the previous KV; 6/6 sampled outputs canonical. Unit test with
  differing ids shows exact recorded ids spliced contiguously; only helps
  non-canonical tokenizations; Qwen3 non-think scaffold not in history
  rendering. Report `token_history_r131.md`.
- **femto GPU engine (`femto2`):** LRU expert-slice cache in `femto_gpu.rs`
  (per-slot gate_up 1,161,216 B + down 580,608 B = 1.74 MB; default pool
  min(free−384 MiB, 2048 MiB) = **1232 slots/2046 MiB**; `INF_FEMTO_GPU_EXPERT_MB`
  0..4096, 3072 tested = 1849 slots; alloc failure halves+retries; keys
  `(phys,expert)`; `reset()` keeps cache; `INF_FEMTO_GPU_TRACE/CACHE_TRACE`).
  `FemtoCpu.gpu` dispatch + `INF_FEMTO_GPU=1` with CPU fallback on open/alloc
  failure; CLI `--femto-gpu` on run/chat; serve via env only (not live-tested);
  GPU snapshots unsupported → session replays. **Hello 16/16 exact**
  (`[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`),
  **prompt1 8/8 exact**, default ctx4096 Hello 4 exact. Cache: 79.7 % hits
  (37→91.7 %), upload 129.6 MB/tok vs 667 (−80.6 %). Speed **143–145 ms/tok**
  vs 287 ms r130 (2.0×), ~10× in-run CPU / 28× CLI CPU; trace: 8/8-hit visit
  1.7 ms, 2/8 6.9 ms; per-visit ~82 ms/tok floor + ~19 ms upload. 7 ignored
  GPU tests pass + new non-ignored `expert_cache_lru_policy`. Report
  `femto_gpu_r131.md`.
- **Muse GPU verify/prefill (`muse-gpu`, opt-in):** `INF_MUSE_GPU_VERIFY=1`
  runs offloaded layers' 8 matmuls + head for verify chunks m≤16 (DFlash
  `[anchor]+drafts`, prompt-lookup) via new `shaders/muse_gemm_iq3_soa.comp`
  (16-tok×64-out IQ3_XXS SoA batched GEMM, bit-identical to generic on 4
  shapes) + existing `gemm_q4k_n64`/`gemm_q5k_n64`; `INF_MUSE_GPU_PREFILL=1`
  for prompt chunks m≤64; CPU keeps norms/qk/RoPE/attention/gate/SwiGLU/KV;
  `INF_MUSE_GPU_CHUNK_PROF=1` timers; no extra buffers when off. p2 DFlash
  k14 ctx2048: **verify 1883→1368 ms (−27 %), 16-gen 2651→2196 ms (−17 %;
  6.0→7.3 tok/s)**; n24 5093→4367, n32 5506→4692; prompt-lookup k8 n16 gen
  2784→2153 ms (−23 %); short 6-tok prefill 1313.6/1319.6→1022.5/1038.3 ms
  (−22 %); p2 55-tok prefill +2–5 % (neutral/slower). Ids identical p2
  n16/n24/n32 (14/14, 20/20, 28/28 accepted) + prompt-lookup n16 (15/15).
  **Parity caveat:** short-prompt DFlash near-tie flip vs CPU verify (row1 CPU
  `11698` @16.557304 margin 0.001802 vs GPU `26049` @16.557804 margin 0.076536;
  GPU matches base greedy; max scaled-logit diff 1.62/0.62, ngl=1 1.506) →
  opt-in until broader near-tie sweep. Default/off unchanged; 2 new ignored
  GPU tests. Report `muse_gpu_r131.md`.
- **Qwen4 batch next slice (`batch2`): NEGATIVE — r130 path retained.**
  QSA-projection batching only: 2058 off 51,057.0→on 50,018.0 ms (−2.0 %),
  **+2.67 s worse than r130 batch**; QSA + true batched mHC (4 new
  `mhc_*_batch.comp` shaders, flat residual, batched down/up/combine): 50,767.4
  →49,582.8 ms (−2.3 %), **+2.23 s worse**; both exact `" The capital"`; 4096
  ran in an asymmetric loaded window (ignored). r130 GDN-only repeat
  51,023.0→47,351.0 ms (−7.2 %), `" The capital"` equal. Why: QSA
  `idx_q/idx_k/wk/wv` are BF16 → cannot batch-GEMM (only wq+wo), staging +
  5×16 copies/barriers exceed savings; batched mHC recovers only ~0.4 s
  (down 9 WGs/low occupancy + per-row copies). Short default-on prototype:
  8 ids +13.3 % slower, 16 ids −2.4 %, 5 ids ineligible → threshold ≥16–24.
  `qwen4_gpu/cpu` byte-identical to a7ab820; mHC shaders moved out of
  `shaders/`. Report `qwen4_batch_r131.md`.
- **Tests/build:** `cargo test --release --workspace` green — engine **62
  passed + 25 ignored**, gguf 10, model 3, **serve 65**, tokenizer **11** →
  **151 passed / 25 ignored**; release rebuilt. Logs `r131_tests.log`,
  `r131_build_revert.log`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen4, femto, muse,
  STATUS, PLAN, PRIOR_ART, ROUNDS (mojibake repair + title 113–131), tools
  README, `round131_handoff.md`, `femto_gpu_r131.md`, `tools_stream_r131.md`,
  `token_history_r131.md`, `muse_gpu_r131.md`, `qwen4_batch_r131.md`.
'''
    write(p, s)
print('round 131 docs part 2 updated')
