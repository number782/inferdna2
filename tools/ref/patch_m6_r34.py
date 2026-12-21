p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.38 New defaults/flags' in t
t=t.replace('### 2.38 New defaults/flags','### 2.39 New defaults/flags',1)
add=open(r'tools\ref\round34_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.39 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 33: qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default
  3072 → 65 slots/layer, ~3050 MiB); 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7
  tok/s, 1.57x), ~65% hit by token 19; ids unchanged.'''
new='''- Round 33: qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default
  3072 → 65 slots/layer, ~3050 MiB); 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7
  tok/s, 1.57x), ~65% hit by token 19; ids unchanged.
- Round 34: qwen35moe single-submit-per-layer pipeline (41 submits/token vs 81)
  + table-only cache init (no 3 GiB zero-fill; total run 5.43 s). 16-gen
  1328.0 ms (12.0 tok/s, 1.63x vs round 32); p2 prompt 4500.6 ms (1.67x),
  8-gen 463.9 ms (17.2 tok/s, 1.89x); ids unchanged exact.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 33 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 34 done — qwen35moe single-submit-per-layer pipeline + table-only cache init (16-gen 1328.0 ms / 12.0 tok/s / 83.0 ms/tok, 1.63x vs no-cache; p2 prompt 4500.6 ms 1.67x, gen 463.9 ms 17.2 tok/s 1.89x; ids exact); round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round34 inserted')
