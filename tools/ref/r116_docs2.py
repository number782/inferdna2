def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/STATUS.md', [
    ('- **KV cache compression research:** see `tools/ref/investigate_kv_compression.md`\n  (SealKV/`seal2` is CUDA/HIP-only upstream; for Qwen4 the practical win is\n  q8/f16 QSA history, already done; Muse/Qwen35 q8 KV only pays at ≥16k).',
     '- **KV cache compression research:** see `tools/ref/investigate_kv_compression.md`\n  (SealKV/`seal2` upstream is seppia C++20/**CUDA**; an experimental RDNA 3 HIP\n  fork exists separately; no Vulkan path. For Qwen4 the practical win is q8/f16\n  QSA history, already done; Muse/Qwen35 q8 KV only pays at ≥16k). Round-116\n  engine-list scan adds KV tiering/Flex options (Magnitude, buun VBR KV,\n  llamAmpere tiered KV, LMCache persistence) — see [PRIOR_ART.md](PRIOR_ART.md) §6.'),
    ('- **115:** Qwen4 long-prefix reuse with the real template: 72-token user1 /\n  95-token turn-2 → `cached_tokens=77/95`, **989 ms vs fresh 3864 ms**, same\n  `"The capital of Italy is **Rome"`; restore 15.2 ms, saves 40.0/38.9 ms\n  (67.1 MB snapshots); exercises QSA cells 0..77 + ~19 pooled blocks + GDN/PLE.\n  Ignored Qwen4 oracle tests now resolve `INF_QWEN4_MODEL` → current shard\n  path → old path. New `tools/ref/smoke_models.py` cross-model smoke\n  (tokenizer ids/chat counts, `flow` wiring, raw8 ids);\n  `--gen` 32/32 PASS and `--heavy` PASS (Qwen3-30B, Muse, femto raw8 exact).\n  Tests unchanged and green.',
     '- **115:** Qwen4 long-prefix reuse with the real template: 72-token user1 /\n  95-token turn-2 → `cached_tokens=77/95`, **989 vs fresh 3864 ms**, same\n  `"The capital of Italy is **Rome"`; restore 15.2 ms, saves 40.0/38.9 ms\n  (67.1 MB snapshots); exercises QSA cells 0..77 + ~19 pooled blocks + GDN/PLE.\n  Ignored Qwen4 oracle tests now resolve `INF_QWEN4_MODEL` → current shard\n  path → old path. New `tools/ref/smoke_models.py` cross-model smoke\n  (tokenizer ids/chat counts, `flow` wiring, raw8 ids);\n  `--gen` 32/32 PASS and `--heavy` PASS (Qwen3-30B, Muse, femto raw8 exact).\n  Tests unchanged and green.\n- **116:** prior-art scan of the attached 104-item engine list (`list_of_llm_\n  inference_engines.md`; list claims, no repo fetches): C 8 / P 15 / N 81;\n  ~25 new adjacent items, integrated into [PRIOR_ART.md](PRIOR_ART.md) §2/§6 and\n  [engine_list_scan.md](../tools/ref/engine_list_scan.md). Key leads: Magnitude\n  (Vulkan MoE engine with predictive per-token expert prefetch, per-chip\n  auto-tune, flexing KV), Citron (only Vulkan Qwen4 in list: deferred-commit\n  drafting, `--looped`), Qwen4 QSA prefill cluster (PolyStrata/Strix/Talus),\n  Qwen4 DFlash2 alternatives (Aether/Talus/Radiance/BrackWhale), PrismML\n  `PTQ1_0` llama.cpp fork + Arcan Inkling-2-Mini + bitnet ternary LUTs for\n  femto phase 2, llama.cpp `--moe-cache-fit`/shared-prefix slots, `/metrics` +\n  grammar/JSON serving ideas. No experiments run; follow-ups in PLAN P7.\n  Stale wording fixed (ExLlamaV3 RDNA/ROCm, Strata/PolyStrata stacks, Basalt\n  Blackwell-only, seppia CUDA + HIP fork, PTQ1_0 upstream-only wording).'),
    ('Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round114_handoff.md`; details for\n114: `tools/ref/round114_handoff.md`.',
     'Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round116_handoff.md`; details for\n114–116: `tools/ref/round114_handoff.md` … `round116_handoff.md`; research:\n[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md`.'),
    ('5. **Docs/goal 6:** keep active docs current; archive round notes as they land.',
     '5. **Docs/goal 6:** keep active docs current; archive round notes as they land.\n6. **Prior-art follow-ups (round 116 scan; [PRIOR_ART §6](PRIOR_ART.md), PLAN P7):**\n   read Qwen4 QSA-prefill work (PolyStrata/Strix/Talus/Citron) for the 60.5 s\n   prefill; evaluate Qwen4 DFlash2/deferred-commit alternatives to MTP; prototype\n   Magnitude-style confidence-gated expert prefetch + auto-tune; multi-track\n   prefix cache; femto phase-2 pre-study (PrismML fork/Arcan/Maya/bitnet).'),
])
# header 108-115 -> 108-116 (block already updated above; fix heading).
rw('docs/STATUS.md', [
    ('## Recent milestones (rounds 108–115)', '## Recent milestones (rounds 108–116)'),
])

rw('docs/MODELS/qwen3.md', [
    ('SealKV/`seal2` remains research ([investigate_kv_compression.md](../../tools/ref/investigate_kv_compression.md) — upstream is CUDA/HIP-only).',
     'SealKV/`seal2` remains research ([investigate_kv_compression.md](../../tools/ref/investigate_kv_compression.md) — upstream seppia is C++20/CUDA; an experimental RDNA 3 HIP fork exists separately; no Vulkan path).'),
])

rw('tools/ref/femto_oracle.md', [
    ('4. **PTQ1_0 has no GPU/Vulkan/CUDA kernel upstream** (CPU + SYCL only). The',
     '4. **PTQ1_0 has no GPU/Vulkan/CUDA kernel in upstream llama.cpp** (CPU + SYCL\n   only; a round-116 engine-list scan notes a maintained `PrismML-Eng/llama.cpp`\n   fork for `PTQ1_0`/`PQ2_0`/`dspark` Bonsai models — backend coverage unverified). The'),
    ('blocks along input. No Vulkan/CUDA PTQ1_0 kernel upstream.',
     'blocks along input. No Vulkan/CUDA PTQ1_0 kernel in upstream llama.cpp (the\nmaintained PrismML fork exists; backends unverified — round 116 scan).'),
])

rw('docs/MODELS/femto.md', [
    ('- **CPU reference only**: no Vulkan PTQ1_0/MoE kernels, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work. `flow` (round 114) shows these as phase-2 gaps.',
     '- **CPU reference only**: no Vulkan PTQ1_0/MoE kernels, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work. `flow` (round 114) shows these as phase-2 gaps. Prior-art pre-study (round 116): `PrismML-Eng/llama.cpp` fork (`PTQ1_0`/`PQ2_0`/`dspark`; backend coverage unverified), **Arcan** RDNA 3 Inkling-2-Mini (wave32 WMMA, fused tails, 2-stage LM head, DFlash2+UBTree), Project Maya `maya-ik2`, `bitnet.cpp` TL1/TL2 ternary LUTs, AMD Loom — see [PRIOR_ART.md](../PRIOR_ART.md) §6 and [engine_list_scan.md](../../tools/ref/engine_list_scan.md).'),
    ('[round112_handoff.md](../../tools/ref/round112_handoff.md) (result + limits); [round112_femto.md](../../tools/ref/round112_femto.md) (commands, validation, file table); [femto_oracle.md](../../tools/ref/femto_oracle.md) (exact semantics, oracle, caveats);',
     '[round112_handoff.md](../../tools/ref/round112_handoff.md) (result + limits); [round112_femto.md](../../tools/ref/round112_femto.md) (commands, validation, file table); [femto_oracle.md](../../tools/ref/femto_oracle.md) (exact semantics, oracle, caveats); [PRIOR_ART.md](../PRIOR_ART.md) §6 + [engine_list_scan.md](../../tools/ref/engine_list_scan.md) (round-116 prior-art pointers for phase 2);'),
])

rw('docs/MODELS/qwen4.md', [
    ('- **Spec / MTP off**: `--spec` other than off/auto rejected; `blk.40` (29-tensor MTP QSA+MoE layer) unwired. Draft step ~3.2–3.7 ms/token but needs a batched verifier + 41st-layer engine (r94); deferred.',
     '- **Spec / MTP off**: `--spec` other than off/auto rejected; `blk.40` (29-tensor MTP QSA+MoE layer) unwired. Draft step ~3.2–3.7 ms/token but needs a batched verifier + 41st-layer engine (r94); deferred. Round-116 prior-art scan lists alternatives: Citron Vulkan Qwen4 **deferred-commit drafting**, Hadrian Aether/Talus Qwen4+**DFlash2**, Radiance QSA/GDN/DFlash2 kernels, BrackWhale Lite DFlash 2 + Rank-256 selector, atomic-engine `--spec-auto`; and QSA-prefill work (PolyStrata, Strix FP32 strip budgets, Talus Prompt-Split). See [PRIOR_ART.md](../PRIOR_ART.md) §6 / [engine_list_scan.md](../../tools/ref/engine_list_scan.md).'),
    ('[111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md), [114](../../tools/ref/round114_handoff.md), [115](../../tools/ref/round115_handoff.md); [ADR_LOG.md](../HISTORY/ADR_LOG.md), [README_OLD.md](../HISTORY/README_OLD.md).',
     '[111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md), [114](../../tools/ref/round114_handoff.md), [115](../../tools/ref/round115_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6 (round-116 engine-list scan: Citron Vulkan Qwen4, QSA prefill, DFlash2 alternatives); [ADR_LOG.md](../HISTORY/ADR_LOG.md), [README_OLD.md](../HISTORY/README_OLD.md).'),
])

# PLAN: add P7 before risk register.
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('## 3. Risk register',
     '''### P7 — Prior-art follow-ups from the Dec-2026 engine-list scan (round 116)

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

## 3. Risk register'''),
])

rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–115 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–116 done; docs restructured (goal 6).**'),
])

rw('tools/ref/README.md', [
    ('- `investigate_femto_mini.md` — initial femto-mini audit',
     '- `engine_list_scan.md` + `engine_list_source.md` — round-116 scan of the\n  104-item `list_of_llm_inference_engines.md` attachment: coverage table,\n  ~25 new adjacent engines, actionable follow-ups, doc-gap fixes. List claims\n  only (no repo fetches); integrated into `docs/PRIOR_ART.md` §6.\n- `investigate_femto_mini.md` — initial femto-mini audit'),
    ('| 113–115 | `round113_handoff.md` … `round115_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke |',
     '| 113–116 | `round113_handoff.md` … `round116_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan |'),
])
print('round 116 docs (part 2) updated')
