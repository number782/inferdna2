p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 53:** qwen4exp mHC GPU pipeline.'
new='''**Round 54:** qwen4exp PLE CPU reference. `ple_rows` (u64 n-gram hash,
per-head vocab+offset), `ple_rows_for_tokens` (EOS/missing cut rules),
`ple_layer` (key/value, grouped RMSNorm, signed-sqrt gate, gated value
broadcast, depthwise causal conv kern 4 × dilation 3 with 9-token history,
SiLU, residual add). Hand tests for hash/EOS/conv-history; PLE GPU, QSA, GDN,
grouped MoE, MTP still missing.
**Round 53:** qwen4exp mHC GPU pipeline.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
