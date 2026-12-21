p=r'docs/STRETCH_STATUS.md'
s=open(p,encoding='utf-8').read()
s=s.replace('# Stretch objective status (rounds 1-81)','# Stretch objective status (rounds 1-82)',1)
s=s.replace('M6_RESULTS 2.29-2.85','M6_RESULTS 2.29-2.86',1)
old='| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **no forward engine** (flow stages missing) | b13413 supports qwen4exp; local r69: 0.45 tok/s, prompt 1.08 t/s, ` Paris.` | **not working yet; not comparable** |'
new='| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **no forward engine**; round 82 prep: rope/kpool config, head-mixer ref, extra-IQ dispatch helpers | b13413 server (round 82): load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok (7.11 t/s); ids `[11751,13,561,6511,314,9338,369,524]` (`docs/QWEN4_ORACLE.md`) | **not working yet; parity oracle captured** |'
assert old in s
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s); print('stretch updated')
