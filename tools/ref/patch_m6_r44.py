p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.48 New defaults/flags' in t
t=t.replace('### 2.48 New defaults/flags','### 2.49 New defaults/flags',1)
add=open(r'tools\ref\round44_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.49 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 43: preserve header-boundary snapshots across full reuse / prefix
  restores (keep old boundaries at pos <= reuse, merge with new suffix
  boundaries, dedup, cap 4). 3-turn chat + identical turn3 + turn4 extension:
  dense cached 0/9/34, identical 62/0 (0 ms prompt), turn4 58/28 (904 ms, was
  reset to 0/86 without fix); qwen35moe 0/199/222, identical 242/0 (0 ms, 76 ms
  gen), turn4 244/20 (912 ms); replies unchanged.'''
new='''- Round 43: preserve header-boundary snapshots across full reuse / prefix
  restores (keep old boundaries at pos <= reuse, merge with new suffix
  boundaries, dedup, cap 4). 3-turn chat + identical turn3 + turn4 extension:
  dense cached 0/9/34, identical 62/0 (0 ms prompt), turn4 58/28 (904 ms, was
  reset to 0/86 without fix); qwen35moe 0/199/222, identical 242/0 (0 ms, 76 ms
  gen), turn4 244/20 (912 ms); replies unchanged.
- Round 44: help refresh (all archs, split gguf, spec rejection/adaptive,
  qwen35moe cache env, bench spec stats, environment section) + final validation
  matrix: qwen35 dense 8-gen ids exact (prompt 158.0 ms, gen 239.5 ms/33.4 t/s);
  qwen35moe 16-gen ids exact (gen 1345.0 ms/11.9 t/s), p2 8-gen ids exact
  (gen 457.3 ms/17.5 t/s, range 426–457 ms across runs); 30B IQ baseline vs
  draft-spec greedy ids identical (baseline 25.6 t/s vs spec 8.2 t/s, drafted 8
  accepted 3/37.5%); bench `--spec prompt` reports drafted 6 / accepted 4
  (66.7%); `cargo test --workspace` passes.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 43 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 44 done — help refresh + final validation matrix (qwen35 dense 8-gen exact, gen 33.4 t/s; qwen35moe 16-gen exact, gen 11.9 t/s, p2 8-gen 17.5 t/s; 30B IQ greedy baseline vs draft-spec ids identical, 25.6 vs 8.2 t/s, accepted 3/8; bench `--spec prompt` drafted 6 accepted 4 (66.7%); `cargo test --workspace` passes); round 43 boundary snapshot retention; round 42 qwen35moe cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§2.44/§2.45/§2.46/§2.47/§2.48/§2.49/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round44 inserted')
