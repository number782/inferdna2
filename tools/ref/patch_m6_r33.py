p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.37 New defaults/flags' in t
t=t.replace('### 2.37 New defaults/flags','### 2.38 New defaults/flags',1)
add=open(r'tools\ref\round33_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.38 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 32: qwen35moe Vulkan engine (`Qwen35MoeEngine`, `Runner::Qwen35Moe`,
  40 main layers incl. 30 GDN + 10 full attention, 256 experts top-8 IQ2_S
  gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token,
  no expert cache/MTP yet; ~110–135 ms/token on 35B-A3B; 16-gen exact vs llama).'''
new='''- Round 32: qwen35moe Vulkan engine (`Qwen35MoeEngine`, `Runner::Qwen35Moe`,
  40 main layers incl. 30 GDN + 10 full attention, 256 experts top-8 IQ2_S
  gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token,
  no expert cache/MTP yet; ~110–135 ms/token on 35B-A3B; 16-gen exact vs llama).
- Round 33: qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default
  3072 → 65 slots/layer, ~3050 MiB); 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7
  tok/s, 1.57x), ~65% hit by token 19; ids unchanged.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 32 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 33 done — qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default 3072; 16-gen 2159.7→1371.1 ms, 7.4→11.7 tok/s, 1.57x; exact ids unchanged); round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round33 inserted')
