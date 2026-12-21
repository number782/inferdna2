p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 52:** qwen4exp extra IQ GPU GEMV.'
new='''**Round 53:** qwen4exp mHC GPU pipeline. `mhc_norm`/`mhc_lo`/`mhc_mixed`/
`mhc_combine` (+ `gemv_q8k0` down/up, caller barriers) implement read+combine
at hc=4/hidden=2048/rank=256; GPU test vs CPU reference passes with max diff
3.9e-7 mixed / 2.4e-7 residual. Missing: PLE/QSA/GDN/grouped MoE/MTP.
**Round 52:** qwen4exp extra IQ GPU GEMV.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
