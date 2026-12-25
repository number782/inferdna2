# Implementation plan

Current plan and roadmap. The original long-form plan with the full
round-by-round history is archived at [HISTORY/PLAN_OLD.md](HISTORY/PLAN_OLD.md);
current state: [STATUS.md](STATUS.md); round history:
[HISTORY/ROUNDS.md](HISTORY/ROUNDS.md); architecture:
[ARCHITECTURE.md](ARCHITECTURE.md).

## 1. Milestones

| Milestone | Scope | Status | Evidence |
|---|---|---|---|
| **M0** | Hardware/toolchain spike: Vulkan device, PCIe/ALU microbenchmarks, shader build | **Done** | [HISTORY/milestones/M0_RESULTS.md](HISTORY/milestones/M0_RESULTS.md), `m0_validation.txt` |
| **M1** | GGUF + tokenizer + dense Qwen3 bring-up (Q4_K/Q6_K/Q8_0, RoPE, attention, KV) | **Done** | [M1_RESULTS.md](HISTORY/milestones/M1_RESULTS.md) |
| **M2** | Attention/KV cache formats (q8/f16/q4), prefill scaffolding | **Done** (tuning moved to M4/M6) | [M2_RESULTS.md](HISTORY/milestones/M2_RESULTS.md) |
| **M3** | MoE expert streaming engine (Qwen3-30B-A3B, expert cache, calibration) | **Done** | [M3_RESULTS.md](HISTORY/milestones/M3_RESULTS.md) |
| **M4** | Prefill performance + long context (chunked prefill, YaRN, 128K q4 run) | **Functionally done** | [M4_RESULTS.md](HISTORY/milestones/M4_RESULTS.md) |
| **M5** | CLI, OpenAI-compatible server, chat, bench, calibrate | **Done** | [M5_RESULTS.md](HISTORY/milestones/M5_RESULTS.md) |
| **M6** | Optimisation rounds 1–112 + model-family extensions (ERNIE, Qwen35, Muse, Qwen4, femto-mini) + docs restructure (goal 6) | **Ongoing** | [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md), [M6_ROUNDS.md](HISTORY/M6_ROUNDS.md) |

Round highlights by era are in [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md); the
recent rounds (108–125) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108126).

## 2. Current roadmap (ranked)

### P1 — femto-mini phase 2 (biggest new capability)
Phase 1 landed a validated CPU reference (round 112). **Round 126 first slice:**
standalone Vulkan PTQ1_0 GEMV + 32-wide/generic FWHT (`femto_gpu.rs`, 3
shaders) validated on gfx1032 with real femto weights (GEMV max_abs 3.1e-6;
FWHT bit-exact; batched gate_up 0.0335 ms/expert, down 0.0264 ms/expert). Next:
1. **Vulkan PTQ1_0 GEMV/dequant kernels** + F32/BF16/Q3_K matvecs for
   embeddings/heads (MTV/ternary); the 48-slot K/V + shortconv state and
   per-slot loop must stay GPU-resident. Round-117 verified reference:
   PrismML fork's Vulkan PTQ1_0 shader pair (`mul_mat_vec_ptq1_0` f32/f16;
   `mul_mat_vecq_ptq1_0` q8_1 integer dot when `VK_KHR_shader_integer_dot_product`;
   on AMD `k<2048` stays f32 → gate_up 2304 eligible, down 1152 f32; gfx1032
   unmeasured) — implement our own, add **32-wide FWHT** (`ffn_down` block 32;
   no existing backend covers width 32), validate golden blocks vs `femto_cpu`;
   see [scan_femto_prior.md](../tools/ref/scan_femto_prior.md).
2. **MoE expert cache** (PTQ1_0 experts: 5.35 GB total; top-8 on-demand;
   reuse the existing LRU/arena infrastructure where possible) and a
   token/tuple cache for loop passes.
3. **Serve/bench/chat**: `Session::open_femto` currently has no snapshot
   reuse beyond ≤256 positions and no bench path; add proper snapshot
   serialisation + `bench`/`serve` support. Arcan/Maya confirm Inkling-2-Mini
   semantics but neither has PTQ1_0/prism (un-folded GGUFs only); borrow
   concepts only: 2-stage Q2→Q8 LM head (bit-exact in Arcan, 0.633→0.207 ms),
   40 sliding + 8 global visit KV layout, per-visit fusion; estimate ~1.8 GB/
   token uncached traffic (loop re-reads core 3×) → fusion/bandwidth first.
4. **Long-context SWA validation** (`dist ≥ 1024` zero-bias row, SWA 1024,
   full layers 5/11/17/23) against the captured oracle longctx reference.
5. **Inkling chat/tool parser** (`<|content_thinking|>` blocks, tool-call
   JSON, `reasoning_effort`), vision (`inkling2v` mmproj) later.
6. **Quantisation-aware prism kernels**: folded weights are dense F32/BF16/
   Q3_K; keep `H(D x)` on inputs / `D(H z)` on embeddings efficient.
Estimated: 4–8 weeks for GPU/serve parity (per investigation report), with
loader/config/oracle already done.

### P2 — Qwen4 long-context quality + speed
- **Long-context near-ties:** 2058-token runs show raw-logit spread
  0.1–0.5 across host f32/f16/q8/GQA while ids agree on the tested prompt.
  Decide: f16 default above ~1k tokens, or a hot f32/f16 ring for the first
  N cells + q8 tail; add near-tie prompts to the oracle validation set.
- **Attention speed:** **split-K q8 attention done round 122**
  (`qsa_attend_split`/`qsa_attend_merge`: 4 splits/head, 64 WGs, partials +
  merge; per-layer bench 2.40→0.89 ms at 2040 cells; 2058 prefill 56.9→52.6 s,
  decode 36.7→32.7 ms; maxdiff ≤3e-7). **Tiled scorer + radix top-k
  `qsa_select` done round 124** (`qsa_select_score` one thread/pool over a WG
  grid + `qsa_select_topk` 4-pass 8-bit MSD radix; default for sparse
  `n_pool >= 512`; bench old→new 0.64→0.33 ms/layer at 1024 pools, 1.58→0.62 at
  2048, 4.89→0.79 at 4096, 15.28→3.32 at 8192; host-visible bench pool, sets
  CPU-validated; round-125 4096-token A/B radix off→on: prefill 113.68→
  110.36 s (−2.9 %), decode 34.8→31.3 ms (−10.1 %), output identical; 2058:
  52.77→52.56 s). Row-oriented 8-heads/KV `qsa_attend_rows` is **default on** since round 128
  (e2e −2.4/−4.0/−4.8 % prefill at 2058/4096/8000, decode −2.3/−3.8/−2.4 %;
  `INF_QWEN4_QSA_ROWS=0` off); f16 path still 16-WG. GQA-shared 2-WG remains
  slower (opt-in only).
- **MTP (`blk.40`) + prompt batching:** assessed at ~2–4 weeks (needs batched
  k=3–4 verify + GDN/QSA state rollback; potential 1.2–1.35× decode). DLD
  stays opt-in diagnostic. Round 117: **headless prefill done** (non-final
  prompt tokens skip head/readback; 2058 tokens 62.36→57.20 s, 512 tokens
  14.79→13.54 s, ids identical). Round 122: **split-K q8 QSA attention done**
  (2058 prefill 56.94→52.56 s, decode 36.7→32.7 ms; bench 2.40→0.89 ms/layer
  at 2040 cells). Round 124: **tiled scorer + radix top-k `qsa_select` done**
  for sparse `n_pool >= 512` (bench 4.89→0.79 ms/layer at 4096 pools; r125
  4096-token A/B prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output).
  Next: batch
  B=8..32 on existing 16-token GEMMs (only BF16 GEMM missing) + grouped
  token-expert loads (estimate ~12–20 s); rows attention now default on for
  long/verify rows; remaining attention work is per-head verify rows + batched
  step. Speculation: DFlash2-for-Qwen4 is real (RadixArk 0.8 GB) but needs
  ~272 MiB drafter + 242.5 MiB selector tables resident → **MTP first unless
  ≥0.3 GiB VRAM free at ctx 4096; DFlash2 second**; deferred prefix-restore
  scheduling is a 1–3 d verifier trick.
- **Snapshot cost:** GDN delta (60 MiB) dominates save (~40 ms) and size
  (~270 MiB at 16k); consider compression or boundary-only snapshots, and
  keep prefill+end snapshots (already the largest win).

### P3 — Serving usability
- **Better multi-turn `cached_tokens`:** retain generated token ids/history so
  assistant text re-tokenisation does not stop LCP at the header boundary;
  validate against identical-prompt + canonical chat cases. (Qwen4 real
  template — round 114–115 — validated: identical 28/28, short turn-2 35/53,
  long-prefix 77/95 with 989 vs 3864 ms; old 17/17, 13/40, 64/90 were the
  ChatML-fallback prompt.)
- **Multi-track prefix cache (done round 118) + diagnostics (done round 119):**
  `Session` retains full-state snapshots self-keyed by token prefix in one LRU
  pool (`INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48), so several conversation
  tracks coexist and switching back restores them (A 28/28 298 ms, B 16/28
  704 ms, A turn-2 35/53 873 ms, B turn-2 35/52 715 ms). `GET /slots` reports
  the snapshot list/pool limits/counters and `GET /metrics` exports Prometheus
  counters/gauges. Snapshot persistence **done round 120** (`INF_SNAP_DIR`:
  prefill/end files reloaded after restart; boundary checkpoints RAM-only). Next:
  token-id history for assistant-boundary matches, grammar/JSON decoding;
  donor-slot sharing remains prior art only.
- **Optional OpenAI API surface:** **non-streaming `logprobs`/`top_logprobs`
  done round 121**; **`response_format: json_object` constrained decoding
  done round 123** (byte FSM + per-state allowed-token mask; streaming;
  syntax-only; round-126 differential fuzz: 9 tests/~4.4M cases, no FSM bug,
  3 documented value-layer gaps); **tools/function-calling pass-through done
  round 126** (non-streaming `tools`/`tool_choice`, Qwen3 JSON + Qwen4 XML
  `<tool_call>` parsing, tool-result round-trip; buffered `stream:true`+tools
  SSE `delta.tool_calls`, round 127; 400 json_object+tools); `logit_bias`
  added round 127; **`json_schema` subset done round 129** (order-preserving
  object/array/type/enum compiler+NFA; unsupported keywords 400; streaming;
  live Qwen3; prose around `<tool_call>` kept as content, Qwen4 live tool call
  verified); **`n` choices 1..=8 (non-streaming chat/completions) done round
  130** (per-choice logprobs/tools; prompt counted once, completion summed;
  `stream:true`+`n>1` 400; live Qwen3); **round-131 incremental streaming
  tools** (prose as generated; JSON name/start + canonical args at close; XML
  calls at block close; malformed raw fallback; 13 tests; live Qwen3/Qwen4)
  and **assistant token-id history** (`encode_with_overrides`, `history.rs`,
  `INF_TOKEN_HISTORY`=64/0 off; live cached delta 0 on canonical generations —
  helps only non-canonical tokenizations; round-132 Qwen4 non-canonical demo
  +23 cached); **round-132:** streaming `logprobs` chat+completions (one entry
  per generated token; tools+stream+logprobs, constrained+logprobs, n>1+
  stream, spec+logprobs still 400); JSON Schema `const`, Unicode
  `minLength`/`maxLength`, exact-decimal numeric bounds (draft-07 + draft-04
  boolean), `minProperties`/`maxProperties`, exact prefix pruning (still no
  pattern/format/multipleOf/uniqueItems/unions). **Round-133 done:** `n>1`
  streaming, `tool_choice` enforcement (required/named, 3 attempts, Qwen3+
  Qwen4, stream+non-stream), `echo` (completions; echo+logprobs 400), Qwen4
  tool-call history, schema pattern/format/multipleOf/uniqueItems/oneOf/
  anyOf/allOf/not subsets + 32-byte leading-whitespace cap; live 22+Qwen4+
  53/53 pass. Remaining by design: prompt-position logprobs (unavailable),
  think history (unsafe), object/array unions + lookaround/backrefs 400,
  multi-track donor sharing. Keep single-flight contract documented. **Round-134
  done:** completions `echo`+`logprobs` prompt-position logprobs (token-by-
  token replay; first prompt null; generated drift ≤0.036/≤0.002, greedy/top-1
  equal; ~10× prompt cost), Qwen3/Qwen3-MoE think-turn raw full-turn history
  (ON cached 168 vs OFF 22; Qwen4 effort-high/Qwen3.5 excluded by template
  evidence), schema object/array anyOf/oneOf/allOf + `\p{...}`/`\b` (live
  54/54 + 16/16), donor sharing measured not worth it (restore 14.8 ms/4.4 %
  wall). Still open by design: lookaround/backrefs, Qwen4/Qwen3.5 think,
  prompt-logprob replay cost.
- **One model per process** stays the design; document model routing absence.

### P4 — Muse
- **GPU prompt/DFlash verify:** round-131/132 opt-in paths: `INF_MUSE_GPU_VERIFY=1`
  (verify m≤16; r132 back-to-back p2 verify 1916→1351 ms −29.5 %, 16-gen
  2729→2163 ms −20.7 %, 14/14, ids identical; prompt-lookup 2927→2391 ms);
  `INF_MUSE_GPU_PREFILL=1` now **m≤16 gate default** (`INF_MUSE_GPU_PREFILL_MAX`
  1..64; short −17.4 %; p2 55-tok stays CPU); LDS/SoA GEMM variant
  parity-clean but not a reliable win → reverted; near-tie caveat → opt-in.
  **Round-133:** packed Q4_K DFlash draft landed (2.5 GiB RAM vs 11; draft
  −22 %, 16-gen −8.2 %, 14/14 exact); GEMM variants aligned/n32/m8/LDS
  parity-clean but slower/noise → r131 kernel kept; verify stays opt-in
  (short-DFlash near-tie CPU 11698 vs GPU 26049; GPU == base greedy);
  draft-on-GPU blocked VRAM; chunk attention ~30 ms; CPU 21 layers ~560 ms.
  **Round-134:** GPU verify **default ON** (auto gate start≥32 + margin-0.5
  rollback-journal fallback): 19/19 sweep exact, p2 DFlash n16 gen
  1960→1749 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), short prompts CPU
  baseline; forced `=1` exact; opt-out allocation-free. Parked: draft-on-GPU
  (VRAM), GEMM variants (all tested negative/noise), chunk attention (~30 ms);
  CPU verify still the reference.
- Long-context q8 KV only if ≥16k Muse context matters (host KV currently f32).
- Vision long-prompt/`--ngl` behavior documented; no HTTP image fetch.

### P5 — Qwen35 / Qwen3
- Qwen35-MoE MTP verify is exact but sequential: **round-133 batched
  verify implemented/parity-exact (3 prompts, 32/32 ids) and 15–27 % faster
  per block, but catch-up + high k made it net flat/worse vs sequential →
  reverted** (patch saved); rollback-position fix landed (`self.pos =
  vs.base` before replay). Revisit opt-in with k adaptation. Draft-model
  speculation for qwen35 targets is rejected for now. **Round-134 retry:**
  k adaptation + per-prompt reset + cheap catch-up + resident MTP experts
  (330 MiB) implemented in a saved opt-in patch; ABBA 3 prompts: batch vs
  seq +3.7 % P1, +22.7 % P2, −7.1 % P3 (aggregate +7.6 % slower); batched
  verify only wins at block m≥6; rollback replay flat 99–128 ms; at 86 slots
  resident+backups don't fit → degraded. Parity exact; default sequential
  MTP unchanged; patch `r134_q35mtp/r134_qwen35_mtp_batch.patch`.
- Qwen3-30B: decode is expert-miss/PCIe bound; calibration + cache-fit is the
  lever; Q4_K_M use is VRAM-tight on 8 GB. ERNIE model file absent locally;
  keep path documented.

### P6 — Docs / engineering hygiene (goal 6)
- Keep active docs current each round; archive round logs in HISTORY and
  `tools/ref/roundNN_handoff.md`; refresh [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md)
  when new rounds land; run `python tools/ref/check_links.py --all`.
- **Done round 113–115:** docs restructure (goal 6), `flow` now Qwen4/
  Qwen35-MoE/Muse/femto-aware, Qwen4 real chat template, tokenizer
  `reasoning_effort`/map-get regression tests, Muse template fix, Qwen4
  long-prefix real-template reuse validation (77/95), ignored Qwen4 oracle
  test path resolver, cross-model smoke script
  (`tools/ref/smoke_models.py`; `--gen` 32/32 PASS).
- Open: fix stale plain-text old paths inside archive prose (links are fixed;
  mapping in [INDEX.md](INDEX.md)); Qwen4/ERNIE template tool branches are
  unvalidated end-to-end (no server tools API; ERNIE model file absent).

### P7 — Prior-art follow-ups from the Dec-2026 engine-list scan (round 117 verified)

The three high-value clusters were deep-read against the repos (pins, file refs,
short quotes in [scan_qwen4_prefill_spec.md](../tools/ref/scan_qwen4_prefill_spec.md),
[scan_magnitude_llama.md](../tools/ref/scan_magnitude_llama.md),
[scan_femto_prior.md](../tools/ref/scan_femto_prior.md); summary in
[PRIOR_ART.md](PRIOR_ART.md) §6). No external code copied; nothing beyond
headless prefill started. Ranked status:

1. **Qwen4 prefill/attention** (P2): headless prefill **done round 117**
   (57.2 s for 2058 tokens; 13.54 s for 512); split-K q8 QSA attention **done
   round 122** (2058 prefill 52.6 s, decode 32.7 ms; bench 2.40→0.89 ms/layer
   at 2040 cells); tiled scorer + radix top-k `qsa_select` **done round 124**
   for sparse `n_pool >= 512` (bench 0.64→0.33 ms/layer at 1024 pools,
   4.89→0.79 at 4096, 15.28→3.32 at 8192; host-visible bench pool; r125
   4096-token A/B: prefill 113.7→110.4 s, decode 34.8→31.3 ms, same output).
   **Round-130 batch e2e (`INF_QWEN4_BATCH=1`, default off):** layer-major
   B=16; GDN qkv_gate+ssm_out batched; QSA/PLE/MoE per row; 2058 50.6→46.6 s
   (−7.8 %; r131 repeat 51.0→47.4, −7.2 %), 4096 104.0→96.6 s (−7.1 %),
   identical greedy. **Round-131 attempts negative:** QSA-only (wq+wo; BF16
   idx_q/idx_k/wk/wv not batchable) 50,018 ms and QSA+true batched mHC
   49,583 ms at 2058 — +2.2–2.7 s worse than r130 batch; reverted, files
   byte-identical to a7ab820. **Round-132:** `INF_QWEN4_BATCH` default ON
   for prompt chunks >=24 tokens (`=0` off, `=1` forces; debug
   `INF_QWEN4_BATCH_DEBUG=1`); device-local `batch_x`/`batch_o` (host staging
   only for public batch API); same-window 2058 off 56,021.2 → default
   46,284.9 ms (loaded off; quiet gain −7–8 %; batch ≈ r130; scratch
   neutral-to-small); short 8/16 token path, 24/32 batch; 4096/snapshot-
   restore/cache slots not re-run. Next: device-local QSA prep input + BF16
   batch GEMM for QSA wq+wo; dedicated multi-row mHC-down kernel/row-strided
   offsets; grouped/async MoE; 4096+snapshot re-verify; estimate 12–20 s needs
   grouped MoE; row kernel default on r128; MTP verify next. **Round-133
   QSA fast path landed:** device-local `qsa_in` rows + batched wq/wo +
   per-row BF16/attention-output sets; clean A/B 2058 45.0→41.5 s (−7.8 %),
   4096 96.9→86.9 s (−10.3 %), 32 ids/snapshot serve PASS. Closed: cache
   slots >90 (hard u32 cap), grouped/async MoE (needs multi-row router/union
   copy/grouped GEMM), mHC-down mini-row kernel; MTP/DFlash2 parked research
   (blk.40 + batched verify + no local oracle).
2. **Qwen4 speculation** (P2): DFlash2 assets verified (RadixArk 0.8 GB,
   Apache-2.0; Talus/Citri run it) but 8 GB fit is the blocker (272 MiB Q8
   drafter + 242.5 MiB host selector tables; streaming ≈42 ms/round not
   viable) vs `blk.40` MTP (~15 MB/draft host stream, VRAM≈0, 1.2–1.35× once
   verify batched). Decision: **MTP first unless ≥0.3 GiB VRAM free at ctx
   4096; DFlash2 second**; deferred-restore scheduling 1–3 d; MTP acceptance
   on the GSQ-RCO file still unmeasured.
3. **Magnitude prefetch/auto-tune/KV flex** (P2): **round 126 offline replay
   done** (`INF_MOE_ROUTE_TRACE`, Qwen3-30B 52-token trace, replay on resident
   filtering + LOO calibration + economic gate): verdict **TUNE / do not wire
   now** — cross-layer top-8 useful precision 41%, realized −0.15 ms/tok vs
   11.18 ms/tok oracle bound; precision on non-resident experts is the blocker
   (see [prefetch_replay.md](../tools/ref/prefetch_replay.md)). Next: longer
   multi-prompt traces, token/bigram/span predictors, cache/hot-set tuning.
   Round-127 reduced-cache 160-decode traces gave +0.09–0.18 ms/tok at full
   contention (sign flip vs r126 −0.15) but below the ≥2 correct/tok and
   +0.5 ms/tok go/no-go; r129 held-out calibration (5 traces) removes the r127
   positive: xlayer_all −0.245 ms/tok within-trace, LOPO admits 0; token/bigram
   +0.19/+0.14 but eviction negative; TUNE / do not wire stands (§12).
   **Round-130 cache tuning done (cheap lever):** `--expert-cache-mib 6144` /
   69–70 slots −3–4 % step, identical ids; `INF_MOE_CACHE_FIT=1` opt-in;
   protect/preload/prefill-scoring no gain; reports `qwen3_cache_tune_r130.md`,
   `prefetch_replay.md` §12. No prefetch wiring.
   **Round-130 cache tuning (cheap lever, done):** `--expert-cache-mib 6144`
   (69–70 slots/layer vs 65) gives −3–4 % step (24-gen 36.2→34.75 ms; 128-gen
   31.3→30.4 ms), misses 40.9→36.0 / 18.9→14.6, identical ids; protect/
   preload/prefill-scoring no gain; `INF_MOE_CACHE_FIT=1` opt-in auto-fit
   (default off; load cost/VRAM pressure); short-run wall tradeoff. Report
   `tools/ref/qwen3_cache_tune_r130.md`.
   Original notes: verified economic gate
   `saving = p·s_demand − w_net` (admit iff `p ≥ w_net/s_demand`; `None` rejects
   even p=1.0), interest-ledger predictors (front-ring ahead rows, token/
   bigram/span history, cross-layer co-activation), 60 s pre-load auto-tune,
   elastic KV + shared-granule prefix cache. Next: offline replay on Qwen3-30B/
   Qwen4 route traces → precision/recall + economic gate (2–4 d), then wire
   next-layer prefetch (1–2 wk); read auto-fit formula; Vulkan real but not
   gfx1032-tested.
4. **Multi-track prefix cache** (P3): **done round 118** — self-keyed snapshot
   pool across tracks + LRU caps (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); live
   serve: A/B switch-back restored 28/28 298 ms, B 16/28 704 ms, A turn-2 35/53
   873 ms, B turn-2 35/52 715 ms. `/slots` + `/metrics` diagnostics landed round
   119; snapshot persistence done round 120 (`INF_SNAP_DIR`); token-id history
   wired round 131 (live cached delta 0 on canonical generations; r132
   non-canonical Qwen4 demo +23 cached; r133 Qwen4 tool-call turns); schema
   general features r132/r133 (const/length/exact numeric bounds/property
   counts/pattern/format/multipleOf/uniqueItems/scalar unions/not/whitespace
   guard); remaining by design: prompt-position logprobs, think history,
   object/array unions. Not attempted: (only if snapshot copy cost matters)
   donor slot sharing as in llama.cpp PR #32358 / Magnitude worth formula.
   Watch Qwen4
   QSA checkpoint/cell-order drift and the logits-change warning on shared cell
   frees if sharing lands.
5. **femto phase 2** (P1): round-130 GPU forward prototype; **round-131 GPU
   engine** (LRU expert-slice cache 1232/2046 MiB, `FemtoCpu.gpu` dispatch +
   CPU fallback, `--femto-gpu`/`INF_FEMTO_GPU=1`; 143–145 ms/tok; Hello 16/16 +
   prompt1 8/8); **round-132 speed round:** merged phase2(i)+phase1(i+1)
   submit, direct-mapped host router meta, default pool **3072 MiB/1849
   slots** (0 evictions), **Hello16 121.2–123.5 ms/tok**, prompt1 97.4–100.0,
   default-ctx Hello4 119.1, 8/8-hit visit 1.31 ms; 7/7 ignored tests, alloc
   fallback exercised (1849→924 slots). **Round-133:** GPU default for
   run/chat/serve (`--femto-cpu`/`INF_FEMTO_GPU=0` CPU ref); upload-overlap
   double buffer (Hello16 **144.8→120.9 ms/tok, −16.3 %**, exact); serve replay
   fix (cached 0, deterministic; stale looped state bug fixed); 7/7 ignored
   serialized; trace warm floor ~60 ms compute/head + upload ~73 ms, cold
   758 ms/fwd disk-bound; pool 4096/GPU router-gather/batched visits parked
   (blocked/negative evidence in `femto_gpu_r133.md`). **Round-134 64-gen/
   pool validation:** @3072 5771–5905 ms, 217 evictions, ids identical 3×;
   @3584 0 evictions, 5960 ms, same ids; 3840/4096 alloc-fail → keep 3072,
   4096 unsafe (`femto_gpu_r134.md`).
   PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +
   q8_1 integer-dot variant; q8_1 only for k≥2048 on AMD; gfx1032 unmeasured)
   but fork has no Inkling/no weight blocks/no 32-wide FWHT → port format/
   shader design into our own Vulkan kernels + add 32-wide FWHT; Arcan 2-stage
   LM head + 40/8 KV layout + per-visit fusion; Maya/Arcan semantics cross-check;
   bitnet LUT low relevance.
6. **Small tuning/serving wins:** `/metrics` + `/slots` + prefix introspection
   **done round 119**; wave32 retile/LDS pad/`--ple-io direct` A/Bs
   (1–3 d each; gfx1032 unproven; Radiance `libr2d` confirms gfx1032 constraints:
   no bf16, 64 KiB LDS (ours 32 KiB), no async global→LDS); grammar/JSON
   decoding (1–2 wk).

*Skip / clean-room only:* list-derived NVIDIA datacenter, Apple, Intel/NPU,
desktop wrappers, archived projects; Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura
(no licence), Halogen/LM Studio (proprietary). No source copied.

## 3. Risk register

| Risk | Impact | Mitigation / state |
|---|---|---|
| VRAM pressure on loaded desktop (8 GB, ~6.6 GiB usable) | OOM, cache slots collapse, Qwen4 host fallback | Auto-fit expert cache + QSA reserve; `INF_QWEN4_CACHE_SLOTS`; `--ctx` sizing; host fallbacks; test at both ctx 4096/16384 |
| Qwen4 long-context numeric drift (q8 K/V, recurrent amplification, MoE near-ties) | wrong answer on near-tie long prompts despite exact ids on validation | f16 K/V option (near-lossless), host fallback reference, add near-tie validation; document spread |
| Qwen4 MTP/prompt batching complexity (GDN/QSA state rollback, batched verify) | schedule slip, regressions | Assessed (round 94/103); treat as separate opt-in path; keep current exactness tests; snapshot infrastructure helps rollback |
| Muse CPU decode floor + slow DFlash verify | DFlash loses on short prompts; UX | Prompt-lookup for repeats; GPU verify is P4; report both base/DFlash numbers |
| Qwen35-MoE MTP sequential verify | no speedup from MTP | Exact path kept; batched verify in P5 |
| femto-mini complexity (looped core, 48 slots, prism folding, PTQ1_0, loop control) | long phase 2; subtle parity regressions | CPU reference + oracle + 378-tensor probe already captured; validate per stage (ids → logits → probe tensors) |
| Upstream llama.cpp lacks femto prism fields | no official oracle for regressions | Local patch (`oracle_patch.diff`) + captured outputs under `tools/ref/femto_upstream/`; keep in sync if upstream adds support |
| Docs drift / duplication | wrong expectations, duplicated effort | Goal 6 restructure (round 113): active docs vs HISTORY, single status page, model pages, INDEX source-of-truth rules |
| Model files/arch not present (ERNIE, unsupported archs) | untested paths | Document supported list and missing files; `gguf`/`flow` explain gaps |

## 4. Validation methodology

- **Correctness first:** each path has a reference: host CPU/f32 (Qwen4 host
  QSA/MoE, Qwen35 ref, Muse CPU, femto f32), llama.cpp (Qwen3/ERNIE/Qwen35/
  Muse) or a patched llama.cpp oracle (femto). Report greedy ids on validation
  prompts (≥2 prompts, wide margins), first-step logits, and drift.
- **Performance:** same-window or interleaved A/B; report median/range, prompt
  and decode separately, and desktop/VRAM state. Never compare across
  different windows without saying so.
- **Tests:** `cargo test --release --workspace` green; engine unit tests for
  kernels/prism/MoE math; ignored GPU/microbench tests run explicitly when
  touching those areas (`--ignored`); round handoffs record commands/results.
- **Regression checks:** short Qwen4 logits (`17.572979/16.172733/16.088610`,
  48 ids `[11751,13,561,6511,314,9338,369,11751]`), Qwen3-0.6B ids, Qwen35/Muse
  greedy ids, femto prompt1 8/8 + Hello 16/16.
- **Honesty:** negative results recorded, limits listed per model; no claim of
  parity beyond what was measured.

## 5. Definition of done for v1 / this goal

- M0–M5 done; M6 optimization/model extensions delivered and documented.
- Goal 6: one canonical status page, per-model reference pages, concise
  README/operations/architecture/decisions/flow/requirements/plan, an archive
  with a round index and old→new path map, and links checked; build/tests
  green.
- Remaining P1–P6 items are tracked above and in [STATUS.md](STATUS.md).
