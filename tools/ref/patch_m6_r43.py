p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.47 New defaults/flags' in t
t=t.replace('### 2.47 New defaults/flags','### 2.48 New defaults/flags',1)
add=open(r'tools\ref\round43_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.48 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 42: qwen35moe expert-cache cap resilience: over-cap requests and
  allocation failures reduce in 256 MiB steps instead of halving; warn with
  requested→effective size. 4352/4608/5120 MiB requests now settle at 4096 MiB
  (87 slots/layer, the 4 GiB offset cap maximum) and p2 8-gen runs at
  18.6–18.7 tok/s (formerly halved to 2304/2560 MiB → 15.5–16.2 tok/s).'''
new='''- Round 42: qwen35moe expert-cache cap resilience: over-cap requests and
  allocation failures reduce in 256 MiB steps instead of halving; warn with
  requested→effective size. 4352/4608/5120 MiB requests now settle at 4096 MiB
  (87 slots/layer, the 4 GiB offset cap maximum) and p2 8-gen runs at
  18.6–18.7 tok/s (formerly halved to 2304/2560 MiB → 15.5–16.2 tok/s).
- Round 43: preserve header-boundary snapshots across full reuse / prefix
  restores (keep old boundaries at pos <= reuse, merge with new suffix
  boundaries, dedup, cap 4). 3-turn chat + identical turn3 + turn4 extension:
  dense cached 0/9/34, identical 62/0 (0 ms prompt), turn4 58/28 (904 ms, was
  reset to 0/86 without fix); qwen35moe 0/199/222, identical 242/0 (0 ms, 76 ms
  gen), turn4 244/20 (912 ms); replies unchanged.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 42 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 43 done — boundary snapshots preserved across full reuse / prefix restores (3-turn chat + identical turn3 + turn4: dense cached 0/9/34 → 62/0 (0 ms) → 58/28 (904 ms, was reset to 0/86); qwen35moe 0/199/222 → 242/0 (0 ms, 76 ms gen) → 244/20 (912 ms); replies unchanged); round 42 qwen35moe cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§2.44/§2.45/§2.46/§2.47/§2.48/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round43 inserted')
