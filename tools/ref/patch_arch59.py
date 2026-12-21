p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 58:** qwen4exp GDN single-token CPU reference.'
new='''**Round 59:** qwen4exp QSA key-pool state CPU reference. `rope_partial`,
`qsa_query_rows`, `QsaKeyPool` (raw/pooled keys per kpool=4 block, mean ->
RMSNorm -> RoPE at first member pos, pool/tail cells); hand test passes.
Missing: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP,
wiring.
**Round 58:** qwen4exp GDN single-token CPU reference.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
