def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:80]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/MODELS/qwen35.md', [
    ('4. **Flow reporting (updated round 114):** `flow qwen35moe` now lists grouped routed MoE as fast (GrpBatch, all IQ2_S/IQ3_XXS/IQ4_XS formats) and only reports `schedule.spec` as generic — matching limitation 2 (MTP is wired/exact but sequential, no speedup yet). See [ENGINE_FLOW.md](../ENGINE_FLOW.md).',
     '4. **Flow reporting (updated round 114):** `flow qwen35` is fast apart from `schedule.spec` generic (MTP only wins on p2, so it stays a non-fast path); `flow qwen35moe` lists grouped routed MoE as fast (`GrpBatch`, IQ2_S/IQ3_XXS/IQ4_XS) and only generic rows for the wired per-token fallback (`moe.fallback`) and MTP (sequential, exact, no speedup yet). No missing/partial capability remains. See [ENGINE_FLOW.md](../ENGINE_FLOW.md).'),
])

# Extend round114 handoff with the Qwen35 GDN-card fix.
rw('tools/ref/round114_handoff.md', [
    ('  - **Muse:** unchanged (all fast; `offload.layer` card present, DFlash2/\n    prompt-lookup/vision fast).',
     '  - **Qwen35 dense:** GDN card gained `Q8_0` (dense `attn_qkv_gate`/`ssm_out` etc)\n    so `flow qwen35` is now fast except `schedule.spec` generic (MTP only wins\n    on p2).\n  - **Muse:** unchanged (all fast; `offload.layer` card present, DFlash2/\n    prompt-lookup/vision fast).'),
    ('- Raw path unchanged (not touched): prompt1 raw ids\n  `[11751,13,561,6511,314,9338,369,11751]`, logits same as round 109.',
     '- Raw path unchanged (verified after changes): prompt1 raw ids\n  `[11751,13,561,6511,314,9338,369,11751]`, top logit `11751 17.572979`,\n  same as round 109.'),
])

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
old = '  current output: Qwen4 = engine/QSA/indexer/GDN/PLE/MoE/router/cache/'
new = '  (also added Q8_0 to the Qwen35 dense GDN card, so `flow qwen35` is fast\n  except MTP-generic). Current output: Qwen4 = engine/QSA/indexer/GDN/PLE/MoE/router/cache/'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('patched qwen35/handoff/rounds')
