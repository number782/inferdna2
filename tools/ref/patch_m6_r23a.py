p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
t=t.replace('Status: **round 22 done — IQ3_XXS family support (optimization pass complete through round 21; see §2.24/§2.26/§5)** — round 1: grouped/chunked MoE prefill + calibrated',
'Status: **round 23 done — IQ3_XXS prefill/profile pass + ERNIE-4.5-MoE (IQ4_XS/IQ4_NL/SPM); see §2.26/§2.27/§5** — round 1: grouped/chunked MoE prefill + calibrated')
old='''  3.5×, p8 64-gen 32.2–32.3 t/s vs 8.61–8.63 → full-run 3.45–3.6×); 0.6B IQ3_XXS
  prompt 21.8 ms / 32 gen 182.8 ms (175.1 t/s) vs llama 121.8 / 213.3 ms (150.0 t/s).'''
# find actual intro phrase near top
if 'round 22' in t.lower():
    pass
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('status updated' if 'round 23 done' in t else 'STATUS MISS')
