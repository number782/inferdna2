p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
old = '''  Current output: Qwen4 = engine/QSA/indexer/GDN/PLE/MoE/router/cache/
  snapshots `fast`; gaps `moe.grouped` (partial, not on token path),
  `schedule.read` (generic, token-by-token prefill), `schedule.spec`
  (missing, MTP). Qwen35-MoE = grouped routed MoE `fast` (GrpBatch, all
  IQ2_S/IQ3_XXS/IQ4_XS); only MTP `generic` (sequential, no speedup).'''
new = '''  Current output: Qwen4 = engine/QSA/indexer/GDN/PLE/MoE/router/cache/
  snapshots `fast`; gaps `moe.grouped` (partial, not on token path),
  `schedule.read` (generic, token-by-token prefill), `schedule.spec`
  (missing, MTP). Qwen35 dense = all fast except `schedule.spec` generic
  (added Q8_0 to the GDN card). Qwen35-MoE = grouped routed MoE `fast`
  (GrpBatch, all IQ2_S/IQ3_XXS/IQ4_XS); generic rows for the wired per-token
  fallback (`moe.fallback`) and MTP (sequential, no speedup).'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('rounds patched')
