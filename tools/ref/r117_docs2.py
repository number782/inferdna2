def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend), GDN/mHC/PLE/head on GPU, one host wait per token, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). |',
     '| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |'),
    ('- **Qwen4:** 48-gen `run` (prompt "The capital of France is"): q8 K/V\n  32.5–33.2 ms/step, prompt 284–289 ms; f16 K/V 32.8–32.9 ms; host-QSA\n  reference 34.2–34.5 ms. 2058-token prompt (ctx 4096): GPU q8 prefill 60.5 s\n  / 35.5 ms/step; f16 62.6 s / 37.4 ms; host f32 QSA 127.3 s / 96.5 ms. Cold\n  serve request (17-token chat + 8 gen) ≈ 1.0 s; repeat identical prompt\n  (snapshot reuse) ≈ 0.32 s.',
     '- **Qwen4:** 48-gen `run` (prompt "The capital of France is"): q8 K/V\n  32.5–33.2 ms/step, prompt 284–289 ms; f16 K/V 32.8–32.9 ms; host-QSA\n  reference 34.2–34.5 ms. 2058-token prompt (ctx 4096): GPU q8 prefill **57.2 s**\n  (round-117 headless non-final tokens; 60.5 s before) / 35.5 ms/step; 512-token\n  prompt 13.54 s (14.79 s before); f16 62.6 s / 37.4 ms; host f32 QSA 127.3 s /\n  96.5 ms. Cold serve request (17-token chat + 8 gen) ≈ 1.0 s; repeat identical\n  prompt (snapshot reuse) ≈ 0.3 s.'),
    ('see [PRIOR_ART.md](PRIOR_ART.md) §6.',
     'see [PRIOR_ART.md](PRIOR_ART.md) §6 + round-117 `tools/ref/scan_*.md`.'),
    ('Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round116_handoff.md`; details for\n114–116: `tools/ref/round114_handoff.md` … `round116_handoff.md`; research:\n[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md`.',
     'Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round117_handoff.md`; details for\n114–117: `tools/ref/round114_handoff.md` … `round117_handoff.md`; research:\n[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md` + round-117\nverified deep reads `tools/ref/scan_{qwen4_prefill_spec,magnitude_llama,femto_prior}.md`.'),
    ('2. **Qwen4 long-context quality/perf:** decide f16 default for >1k contexts or\n   hot f32/f16 ring; sparse-path near-tie validation; MTP + batched verify\n   (assessed, ~2–4 weeks) and/or prompt batching.',
     '2. **Qwen4 long-context quality/perf:** decide f16 default for >1k contexts or\n   hot f32/f16 ring; sparse-path near-tie validation; **batched Qwen4 prefill**\n   (B=8..32 on existing 16-token GEMMs + grouped expert loads; headless prefill\n   landed round 117: 57.2 s), row-oriented QSA attention; then MTP/DFlash2\n   batched verify (MTP first unless ≥0.3 GiB VRAM free; DFlash2 needs ~272+\n   242.5 MiB resident).'),
    ('6. **Prior-art follow-ups (round 116 scan; [PRIOR_ART §6](PRIOR_ART.md), PLAN P7):**\n   read Qwen4 QSA-prefill work (PolyStrata/Strix/Talus/Citron) for the 60.5 s\n   prefill; evaluate Qwen4 DFlash2/deferred-commit alternatives to MTP; prototype\n   Magnitude-style confidence-gated expert prefetch + auto-tune; multi-track\n   prefix cache; femto phase-2 pre-study (PrismML fork/Arcan/Maya/bitnet).',
     '6. **Prior-art follow-ups (round 116 scan, verified round 117; [PRIOR_ART §6](PRIOR_ART.md), PLAN P7):**\n   Qwen4 prefill: headless done (57.2 s), next batched prefill + row-oriented QSA\n   attention / tiled-radix select; Qwen4 speculation: DFlash2 assets real but\n   8 GB fit is the blocker → MTP first; Magnitude economic prefetch gate → offline\n   replay then wire; multi-track prefix (llama #32358 donor sharing); femto\n   phase 2: PrismML Vulkan PTQ1_0 shader pair + 32-wide FWHT; small serving wins.'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '- **116:** prior-art scan of the attached 104-item engine list (`list_of_llm_\n  inference_engines.md`; list claims, no repo fetches): C 8 / P 15 / N 81;\n  ~25 new adjacent items, integrated into [PRIOR_ART.md](PRIOR_ART.md) §2/§6 and\n  [engine_list_scan.md](../tools/ref/engine_list_scan.md). Key leads: Magnitude\n  (Vulkan MoE engine with predictive per-token expert prefetch, per-chip\n  auto-tune, flexing KV), Citron (only Vulkan Qwen4 in list: deferred-commit\n  drafting, `--looped`), Qwen4 QSA prefill cluster (PolyStrata/Strix/Talus),\n  Qwen4 DFlash2 alternatives (Aether/Talus/Radiance/BrackWhale), PrismML\n  `PTQ1_0` llama.cpp fork + Arcan Inkling-2-Mini + bitnet ternary LUTs for\n  femto phase 2, llama.cpp `--moe-cache-fit`/shared-prefix slots, `/metrics` +\n  grammar/JSON serving ideas. No experiments run; follow-ups in PLAN P7.\n  Stale wording fixed (ExLlamaV3 RDNA/ROCm, Strata/PolyStrata stacks, Basalt\n  Blackwell-only, seppia CUDA + HIP fork, PTQ1_0 upstream-only wording).'
new = old + '''
- **117:** (1) **Qwen4 headless prefill** — non-final prompt tokens skip the
  248,320-logit mHC/head + readback + per-token wait; deferred queue drained
  before next host upload. A/B: 512 tokens **14.79→13.54 s**; 2058 tokens
  **62.36→57.20 s** (−8.3 %); 8-gen continuation identical; decode unchanged;
  serve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).
  (2) **P7 prior art verified by deep reads** (`scan_qwen4_prefill_spec.md`,
  `scan_magnitude_llama.md`, `scan_femto_prior.md`): Citron is now Citri with
  DFlash2 default-on (deferred-commit = verifier prefix-restore fold, not
  draftless; Q8 drafter 272 MiB + 242.5 MiB selector tables → 8 GB fit risk,
  MTP first unless ≥0.3 GiB free); PolyStrata tiled FP32 QSA scorer + radix
  top-k verified (+27.4 % prompt on RDNA1 at 157k; gfx103x tiling +15 % at 128K
  on RX 6900 XT); Looped Qwen4/Prompt-Split/Strix reframed; Magnitude prefetch
  is a measured interest ledger with economic gate `p ≥ w_net/s_demand`, 60 s
  pre-load auto-tune and elastic KV/prefix cache (Vulkan real; not gfx1032-
  tested); llama.cpp delta only 20 commits/0 behind — list features already in
  pinned `70138320` (HRX default off, `--moe-cache-fit` CUDA-internal, shared-
  prefix slots PR #32358); PrismML fork has Vulkan PTQ1_0 shaders but no
  Inkling/weight blocks/32-wide FWHT; Arcan/Maya confirm Inkling-2-Mini
  semantics but no PTQ1_0/prism. Docs: PRIOR_ART §6 + qwen4/femto/STATUS/PLAN
  P7; tests unchanged/green (60+13, 10, 3, 6, 4).'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–116)', '## Recent milestones (rounds 108–117)', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('989 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-111 fallback-prompt\nequivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token turn-2 with 64 cached\n≈ 1.06 s vs 3.40 s fresh.',
     '989 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-117 headless Qwen4\nprefill (non-final tokens skip head/readback): 2058 prompt tokens 57.2 s (62.36 s\nbefore; decode 35.5 ms/step), 512 tokens 13.54 s (14.79 s), 8-gen output identical;\nserve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).\nRound-111 fallback-prompt equivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token\nturn-2 with 64 cached ≈ 1.06 s vs 3.40 s fresh.'),
])

# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–116 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–117 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ PLAN
p = 'docs/IMPLEMENTATION_PLAN.md'
s = open(p, encoding='utf-8').read()
s = s.replace('last five rounds (108–112) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108116).',
              'recent rounds (108–117) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108117).', 1)
old = '''1. **Vulkan PTQ1_0 GEMV/dequant kernels** + F32/BF16/Q3_K matvecs for
   embeddings/heads (MTV/ternary); the 48-slot K/V + shortconv state and
   per-slot loop must stay GPU-resident.'''
new = '''1. **Vulkan PTQ1_0 GEMV/dequant kernels** + F32/BF16/Q3_K matvecs for
   embeddings/heads (MTV/ternary); the 48-slot K/V + shortconv state and
   per-slot loop must stay GPU-resident. Round-117 verified reference:
   PrismML fork's Vulkan PTQ1_0 shader pair (`mul_mat_vec_ptq1_0` f32/f16;
   `mul_mat_vecq_ptq1_0` q8_1 integer dot when `VK_KHR_shader_integer_dot_product`;
   on AMD `k<2048` stays f32 → gate_up 2304 eligible, down 1152 f32; gfx1032
   unmeasured) — implement our own, add **32-wide FWHT** (`ffn_down` block 32;
   no existing backend covers width 32), validate golden blocks vs `femto_cpu`;
   see [scan_femto_prior.md](../tools/ref/scan_femto_prior.md).'''
assert old in s
s = s.replace(old, new, 1)
old = '''3. **Serve/bench/chat**: `Session::open_femto` currently has no snapshot
   reuse beyond ≤256 positions and no bench path; add proper snapshot
   serialisation + `bench`/`serve` support.'''
new = '''3. **Serve/bench/chat**: `Session::open_femto` currently has no snapshot
   reuse beyond ≤256 positions and no bench path; add proper snapshot
   serialisation + `bench`/`serve` support. Arcan/Maya confirm Inkling-2-Mini
   semantics but neither has PTQ1_0/prism (un-folded GGUFs only); borrow
   concepts only: 2-stage Q2→Q8 LM head (bit-exact in Arcan, 0.633→0.207 ms),
   40 sliding + 8 global visit KV layout, per-visit fusion; estimate ~1.8 GB/
   token uncached traffic (loop re-reads core 3×) → fusion/bandwidth first.'''
assert old in s
s = s.replace(old, new, 1)
old = '''- **MTP (`blk.40`) + prompt batching:** assessed at ~2–4 weeks (needs batched
  k=3–4 verify + GDN/QSA state rollback; potential 1.2–1.35× decode). DLD
  stays opt-in diagnostic.'''
new = '''- **MTP (`blk.40`) + prompt batching:** assessed at ~2–4 weeks (needs batched
  k=3–4 verify + GDN/QSA state rollback; potential 1.2–1.35× decode). DLD
  stays opt-in diagnostic. Round 117: **headless prefill done** (non-final
  prompt tokens skip head/readback; 2058 tokens 62.36→57.20 s, 512 tokens
  14.79→13.54 s, ids identical). Next: batch B=8..32 on existing 16-token GEMMs
  (only BF16 GEMM missing) + grouped token-expert loads (estimate ~12–20 s);
  row-oriented QSA attention (8 query heads/KV head, 16 cells × 16 residues,
  ~8 KiB LDS, split-K) to attack decode 35.5 ms and verify; tiled FP32 +
  radix top-k `qsa_select` for ≥4k (PolyStrata: +27.4 % prompt on RDNA1 8 GB at
  157k). Speculation: DFlash2-for-Qwen4 is real (RadixArk 0.8 GB) but needs
  ~272 MiB drafter + 242.5 MiB selector tables resident → **MTP first unless
  ≥0.3 GiB VRAM free at ctx 4096; DFlash2 second**; deferred prefix-restore
  scheduling is a 1–3 d verifier trick.'''
assert old in s
s = s.replace(old, new, 1)
start = s.index('### P7 — Prior-art follow-ups from the Dec-2026 engine-list scan (round 116)')
end = s.index('## 3. Risk register')
p7 = '''### P7 — Prior-art follow-ups from the Dec-2026 engine-list scan (round 117 verified)

The three high-value clusters were deep-read against the repos (pins, file refs,
short quotes in [scan_qwen4_prefill_spec.md](../tools/ref/scan_qwen4_prefill_spec.md),
[scan_magnitude_llama.md](../tools/ref/scan_magnitude_llama.md),
[scan_femto_prior.md](../tools/ref/scan_femto_prior.md); summary in
[PRIOR_ART.md](PRIOR_ART.md) §6). No external code copied; nothing beyond
headless prefill started. Ranked status:

1. **Qwen4 prefill/attention** (P2): headless prefill **done round 117**
   (57.2 s for 2058 tokens; 13.54 s for 512). Next: batched prefill B=8..32 on
   existing 16-token GEMMs (only BF16 GEMM missing) + grouped expert loads
   (estimate ~12–20 s); row-oriented QSA attention (Citron non-matrix geometry,
   8 query heads/KV head, 8 KiB LDS, split-K; attack decode 35.5 ms + verify
   rows); tiled FP32 scorer + radix top-k `qsa_select` for ≥4k (PolyStrata
   +27.4 % on RDNA1 at 157k; gfx103x tiling +15 % at 128K on RX 6900 XT).
2. **Qwen4 speculation** (P2): DFlash2 assets verified (RadixArk 0.8 GB,
   Apache-2.0; Talus/Citri run it) but 8 GB fit is the blocker (272 MiB Q8
   drafter + 242.5 MiB host selector tables; streaming ≈42 ms/round not
   viable) vs `blk.40` MTP (~15 MB/draft host stream, VRAM≈0, 1.2–1.35× once
   verify batched). Decision: **MTP first unless ≥0.3 GiB VRAM free at ctx
   4096; DFlash2 second**; deferred-restore scheduling 1–3 d; MTP acceptance
   on the GSQ-RCO file still unmeasured.
3. **Magnitude prefetch/auto-tune/KV flex** (P2): verified economic gate
   `saving = p·s_demand − w_net` (admit iff `p ≥ w_net/s_demand`; `None` rejects
   even p=1.0), interest-ledger predictors (front-ring ahead rows, token/
   bigram/span history, cross-layer co-activation), 60 s pre-load auto-tune,
   elastic KV + shared-granule prefix cache. Next: offline replay on Qwen3-30B/
   Qwen4 route traces → precision/recall + economic gate (2–4 d), then wire
   next-layer prefetch (1–2 wk); read auto-fit formula; Vulkan real but not
   gfx1032-tested.
4. **Multi-track prefix cache** (P3): llama.cpp PR #32358 shared-prefix slots
   (`copy_prefix_to`, donor sharing, wait only if ≥256 tokens saved) + global
   `server_prompt_cache`; Magnitude path-keyed tree with shared rows,
   2048-token checkpoints, worth `saved_tokens·(hits+1)/(lookups+2)`; Q4SN
   snapshots stay. 3–5 d experiment; watch Qwen4 QSA checkpoint/cell-order
   drift and logits-change warning on shared cell frees.
5. **femto phase 2** (P1): PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +
   q8_1 integer-dot variant; q8_1 only for k≥2048 on AMD; gfx1032 unmeasured)
   but fork has no Inkling/no weight blocks/no 32-wide FWHT → port format/
   shader design into our own Vulkan kernels + add 32-wide FWHT; Arcan 2-stage
   LM head + 40/8 KV layout + per-visit fusion; Maya/Arcan semantics cross-check;
   bitnet LUT low relevance.
6. **Small tuning/serving wins:** wave32 retile/LDS pad/`--ple-io direct` A/Bs
   (1–3 d each; gfx1032 unproven; Radiance `libr2d` confirms gfx1032 constraints:
   no bf16, 64 KiB LDS (ours 32 KiB), no async global→LDS); `/metrics` +
   `/slots` + prefix introspection (~1 d); grammar/JSON decoding (1–2 wk).

*Skip / clean-room only:* list-derived NVIDIA datacenter, Apple, Intel/NPU,
desktop wrappers, archived projects; Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura
(no licence), Halogen/LM Studio (proprietary). No source copied.

'''
s = s[:start] + p7 + s[end:]
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ tools/ref/README.md
rw('tools/ref/README.md', [
    ('| 113–116 | `round113_handoff.md` … `round116_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan |',
     '| 113–117 | `round113_handoff.md` … `round117_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads + Qwen4 headless prefill |'),
    ('- `engine_list_scan.md` + `engine_list_source.md` — round-116 scan of the\n  104-item `list_of_llm_inference_engines.md` attachment: coverage table,\n  ~25 new adjacent engines, actionable follow-ups, doc-gap fixes. List claims\n  only (no repo fetches); integrated into `docs/PRIOR_ART.md` §6.',
     '- `engine_list_scan.md` + `engine_list_source.md` — round-116 scan of the\n  104-item `list_of_llm_inference_engines.md` attachment: coverage table,\n  ~25 new adjacent engines, actionable follow-ups, doc-gap fixes. List claims\n  only (no repo fetches); integrated into `docs/PRIOR_ART.md` §6.\n- `scan_qwen4_prefill_spec.md`, `scan_magnitude_llama.md`, `scan_femto_prior.md`\n  — round-117 verified deep reads of the top P7 clusters (pinned commits, file\n  refs, quote-level evidence; reframes the list claims; clones in local\n  `scan_work/`). Read together with `PRIOR_ART.md` §6.'),
])
print('status/ops/readme/plan/tools-ref updated')
