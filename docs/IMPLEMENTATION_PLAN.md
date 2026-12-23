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
last five rounds (108–112) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108116).

## 2. Current roadmap (ranked)

### P1 — femto-mini phase 2 (biggest new capability)
Phase 1 landed a validated CPU reference (round 112). Next:
1. **Vulkan PTQ1_0 GEMV/dequant kernels** + F32/BF16/Q3_K matvecs for
   embeddings/heads (MTV/ternary); the 48-slot K/V + shortconv state and
   per-slot loop must stay GPU-resident.
2. **MoE expert cache** (PTQ1_0 experts: 5.35 GB total; top-8 on-demand;
   reuse the existing LRU/arena infrastructure where possible) and a
   token/tuple cache for loop passes.
3. **Serve/bench/chat**: `Session::open_femto` currently has no snapshot
   reuse beyond ≤256 positions and no bench path; add proper snapshot
   serialisation + `bench`/`serve` support.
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
- **Attention speed:** GQA-shared 2-WG kernel is slower on RX 6600M (2 CUs,
  barriers; 16-WG q8 K/V is cache-served). Explore 4-WG / more heads per KV
  or a wave64 variant only if a clear win appears; keep 16-WG default
  otherwise.
- **MTP (`blk.40`) + prompt batching:** assessed at ~2–4 weeks (needs batched
  k=3–4 verify + GDN/QSA state rollback; potential 1.2–1.35× decode). DLD
  stays opt-in diagnostic.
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
- **Optional OpenAI API surface:** tools/function-calling messages pass-through,
  JSON mode, logprobs; keep single-flight serving contract documented.
- **One model per process** stays the design; document model routing absence.

### P4 — Muse
- **GPU prompt/DFlash verify** (1–2 weeks) so DFlash is clearly ahead of
  CPU-only on short prompts; current verify is CPU and can lose to baseline.
- Long-context q8 KV only if ≥16k Muse context matters (host KV currently f32).
- Vision long-prompt/`--ngl` behavior documented; no HTTP image fetch.

### P5 — Qwen35 / Qwen3
- Qwen35-MoE MTP verify is exact but sequential (no speedup yet): batched
  verify is the follow-up. Draft-model speculation for qwen35 targets is
  rejected for now.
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

### P7 — Prior-art follow-ups from the Dec-2026 engine-list scan (round 116)

List-only findings (no repo fetches, nothing started yet); citations and
caveats in [PRIOR_ART.md](PRIOR_ART.md) §6 and
[tools/ref/engine_list_scan.md](../tools/ref/engine_list_scan.md). Ranked:

1. **Qwen4 QSA prefill / batching** (60.5 s for 2058 tokens; also unblocks
   MTP/DFlash verify): read PolyStrata "QSA prefill optimizations", Strix "QSA
   FP32 strip budgets", Talus "Prompt-Split", Citron Vulkan Qwen4; then batched
   QSA prefill. Read 0.5–1 d; implement 1–2 wk.
2. **Qwen4 speculation alternatives to `blk.40` MTP:** inspect Aether/Talus
   Qwen4+DFlash2 draft assets, Radiance DFlash2 kernels, Citron deferred-commit
   drafting, atomic-engine `--spec-auto`; compare with r94 MTP estimate
   (1.2–1.35×). Read 0.5–1 d; experiment 1–2 wk.
3. **Prefetch + auto-tune + flexing KV (Magnitude):** read its per-token expert
   predictor, per-chip auto-tune and KV-flex; prototype confidence-gated
   next-layer prefetch (already designed in ARCHITECTURE §6.2) and a kernel-config
   sweep. Read 0.5–1 d; experiment 1–2 wk.
4. **Multi-slot / radix prefix cache:** compare llama.cpp shared-prefix slots,
   SGLang RadixAttention and our single LCP track + Q4SN snapshots; multi-track
   prefix for coding-agent use, optional RAM/NVMe persistence (LMCache idea).
   3–5 d.
5. **femto-mini phase-2 pre-study:** PrismML-Eng fork (`PTQ1_0`/`PQ2_0`/`dspark`;
   backend coverage unverified), Arcan Inkling-2-Mini kernels, Maya `maya-ik2`,
   bitnet TL1/TL2 ternary LUTs, AMD Loom; read 1–2 d before writing Vulkan
   PTQ1_0/MoE kernels.
6. **Small tuning/serving wins:** wave32 retile/LDS pad/`--ple-io direct` A/Bs
   (1–3 d each, gfx1032 caveat); `/metrics` + `/slots` cache introspection (~1 d);
   grammar/JSON-constrained decoding (1–2 wk).

*Skip / clean-room only:* list-derived NVIDIA datacenter, Apple, Intel/NPU,
desktop wrappers, archived projects; Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura
(no licence), Halogen/LM Studio (proprietary). No code fetched or copied.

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
