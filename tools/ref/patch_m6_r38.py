p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.42 New defaults/flags' in t
t=t.replace('### 2.42 New defaults/flags','### 2.43 New defaults/flags',1)
add=open(r'tools\ref\round38_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.43 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 37: speculative rejection sampling for `--spec draft` with non-greedy
  sampling (`build_dist`/`prob_of`/`residual_dist`/`sample_dist`/`next_uniform`
  in sampling.rs; accept min(1,q/p), residual replacement, bonus from target)
  + adaptive draft length (`spec_k_cur`: +1 on full acceptance, `max(1,r)` on
  rejection, cap 8; debug `k_next`). Greedy draft output exact vs baseline on
  0.6B and 30B+0.6B; prompt non-greedy falls back to baseline exactly; 30B+0.6B
  non-greedy run exercises residual path (" Paris. The capital of the United
  Kingdom"); unit tests 5 pass. Spec still opt-in/slower.'''
new='''- Round 37: speculative rejection sampling for `--spec draft` with non-greedy
  sampling (`build_dist`/`prob_of`/`residual_dist`/`sample_dist`/`next_uniform`
  in sampling.rs; accept min(1,q/p), residual replacement, bonus from target)
  + adaptive draft length (`spec_k_cur`: +1 on full acceptance, `max(1,r)` on
  rejection, cap 8; debug `k_next`). Greedy draft output exact vs baseline on
  0.6B and 30B+0.6B; prompt non-greedy falls back to baseline exactly; 30B+0.6B
  non-greedy run exercises residual path (" Paris. The capital of the United
  Kingdom"); unit tests 5 pass. Spec still opt-in/slower.
- Round 38: hybrid prompt reuse for identical prompts and prefixes via dual
  snapshots (`prefill_snapshot` at prompt.len() with logits, `end_snapshot` at
  KV end with logits); full reuse skips prefill entirely and uses stored logits.
  Serve: dense req identical 5 cached / 0 new / 0 ms prompt (was 158 ms);
  extended 12 cached/1 new/34 ms; qwen35moe identical 5 cached/0 new/0 ms
  (was 829 ms), extended 12 cached/1 new/69 ms, identical gen 255 ms /
  31.4 tok/s; outputs identical.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 37 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 38 done — hybrid prompt reuse for identical prompts and prefixes via dual snapshots (qwen35: identical 5 cached/0 new/0 ms prompt vs 158 ms; qwen35moe: identical 5 cached/0 new/0 ms vs 829 ms, extended 12 cached/1 new/69 ms; outputs identical); round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache default + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline + table-only cache init; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round38 inserted')
