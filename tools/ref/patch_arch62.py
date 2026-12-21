p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 61:** qwen4exp MoE block CPU reference.'
new='''**Round 62:** qwen4exp QSA full-attention step CPU reference.
`qsa_attention_step` (indexer query/pool/selection + gated GQA over selected
cells + wo); hand test passes. All qwen4exp layer types now have complete CPU
step refs; still no forward engine.
**Round 61:** qwen4exp MoE block CPU reference.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
