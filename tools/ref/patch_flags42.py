p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 36: qwen35moe cache default 4096 MiB (87 slots/layer, allocation
  halving fallback); p2 gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072),'''
new='''- Round 42: `INF_Q35MOE_CACHE_MB` over-cap/allocation-failure reduction now
  steps down 256 MiB at a time (not halving), with an explicit warning; 4096 MiB
  is the effective maximum for this model (4 GiB 32-bit table offset cap; 87
  slots/layer). 4352/4608/5120 requests settle at 4096; p2 8-gen 18.6–18.7 tok/s.
- Round 36: qwen35moe cache default 4096 MiB (87 slots/layer; round 42 changed
  the fallback from halving to 256 MiB steps); p2 gen 426.2 ms / 18.8 tok/s
  (vs 463.9 ms at 3072),'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags updated')
