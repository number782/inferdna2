def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:80]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/IMPLEMENTATION_PLAN.md', [
    ('STATUS.md#recent-milestones-rounds-108115', 'STATUS.md#recent-milestones-rounds-108116'),
])

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 116' not in s:
    s = s.rstrip() + '''

## Round 116 — engine-list prior-art scan (no code changes)

- **Input:** attached `list_of_llm_inference_engines.md` (104 items, AI-generated,
  veracity audit 2026-12-23); local copy `tools/ref/engine_list_source.md`.
  Subagent scan (`engine-scout`) compared all 104 items against active docs,
  HISTORY and r99/research notes: **C 8 · P 15 · N 81**; full table +
  citations in `tools/ref/engine_list_scan.md` (193 lines). No repos fetched;
  list claims unverified.
- **New leads (~25 adjacent items):** Magnitude (Vulkan MoE engine; predictive
  per-token expert prefetch, per-chip auto-tune, flexing KV); Citron (only
  Vulkan Qwen4 in list: deferred-commit drafting, `--looped`, `--langfix`);
  Qwen4 QSA-prefill cluster (PolyStrata QSA prefill, Strix FP32 strip budgets,
  Talus Prompt-Split); Qwen4 DFlash2/deferred-commit speculation alternatives
  (Aether, Talus, Radiance, BrackWhale, atomic-engine `--spec-auto`); PrismML
  `PTQ1_0`/`PQ2_0`/`dspark` llama.cpp fork + Arcan Inkling-2-Mini + Project
  Maya `maya-ik2` + bitnet TL1/TL2 for femto phase 2; llama.cpp
  `--moe-cache-fit`/shared-prefix slots/`ggml-hrx`; wave32/LDS/`--ple-io direct`
  tuning signals; KV tiering; `/slots`/`/metrics`/grammar serving; Flash-MoE
  caution.
- **Docs integrated:** `PRIOR_ART.md` §2 fixes (ExLlamaV3 ROCm/RDNA, Strata/
  PolyStrata stacks, Basalt Blackwell, seppia CUDA + HIP fork, Flash-MoE
  caveat), new rows for new engines, new **§6 engine-list scan** (10 ranked
  findings + claims re-checked + attribution/clean-room), §4 borrow map, §5
  gap note; `STATUS.md` KV wording + milestone 116 + next step 6;
  `IMPLEMENTATION_PLAN.md` new **P7** prior-art follow-ups; `qwen3.md` SealKV
  wording; `femto_oracle.md` PTQ1_0 wording; `femto.md`/`qwen4.md` prior-art
  pointers; `tools/ref/README.md`; handoff `round116_handoff.md`.
- No code/tests changed; links 0 issues.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–115',
                  '# Round index — rounds 1–112 + follow-ups 113–116', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 116 patched')
