p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 57:** qwen4exp QSA GPU score kernel.'
new='''**Round 58:** qwen4exp GDN single-token CPU reference. `gdn_step` (fused
qkv+z, fused beta/alpha, conv+history, L2 norm q/k, delta rule state
[32][128][128], sigmoid-gated RMSNorm, ssm_out); hand test passes. Missing:
GDN GPU/engine, QSA key-pool/sparse attention, grouped MoE, MTP, wiring.
**Round 57:** qwen4exp QSA GPU score kernel.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
