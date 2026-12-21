p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.49 New defaults/flags' in t
t=t.replace('### 2.49 New defaults/flags','### 2.50 New defaults/flags',1)
add=open(r'tools\ref\round45_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.50 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 44: help refresh (all archs, split gguf, spec rejection/adaptive,
  qwen35moe cache env, bench spec stats, environment section) + final validation
  matrix: qwen35 dense 8-gen ids exact (prompt 158.0 ms, gen 239.5 ms/33.4 t/s);
  qwen35moe 16-gen ids exact (gen 1345.0 ms/11.9 t/s), p2 8-gen ids exact
  (gen 457.3 ms/17.5 t/s, range 426–457 ms across runs); 30B IQ baseline vs
  draft-spec greedy ids identical (baseline 25.6 t/s vs spec 8.2 t/s, drafted 8
  accepted 3/37.5%); bench `--spec prompt` reports drafted 6 / accepted 4
  (66.7%); `cargo test --workspace` passes.'''
new='''- Round 44: help refresh (all archs, split gguf, spec rejection/adaptive,
  qwen35moe cache env, bench spec stats, environment section) + final validation
  matrix: qwen35 dense 8-gen ids exact (prompt 158.0 ms, gen 239.5 ms/33.4 t/s);
  qwen35moe 16-gen ids exact (gen 1345.0 ms/11.9 t/s), p2 8-gen ids exact
  (gen 457.3 ms/17.5 t/s, range 426–457 ms across runs); 30B IQ baseline vs
  draft-spec greedy ids identical (baseline 25.6 t/s vs spec 8.2 t/s, drafted 8
  accepted 3/37.5%); bench `--spec prompt` reports drafted 6 / accepted 4
  (66.7%); `cargo test --workspace` passes.
- Round 45: periodic prefix snapshots (`INF_SNAP_STRIDE` default 16,
  `INF_SNAP_KEEP` default 8; headers prioritized, periodic points spread) and
  best snapshot reuse at greatest `pos <= LCP` (prefill remainder). Serve
  token-id branch prompts: dense `A` 54 tok 0 cached/1862 ms; `C` shares 48 →
  48 cached/6 new 193 ms; `B` shares 40 → 32 cached/14 new 438 ms. qwen35moe:
  `A` 4916 ms; `C` 48 cached/6 new 275 ms; `B` 32 cached/14 new 524 ms. Chat
  regression unchanged (0/9/34, identical 62/0, turn4 58/28); +2 periodic
  captures ≈ +50–70 ms on chat turns 2–4. Unit test for point selection.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 44 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 45 done — periodic prefix snapshots + best `pos <= LCP` reuse (`INF_SNAP_STRIDE` default 16, `INF_SNAP_KEEP` default 8; headers prioritized, periodic points spread; restore greatest snapshot <= LCP then prefill remainder). Dense 54-tok branch prompts: A 0 cached/1862 ms → C (shares 48) 48 cached/6 new 193 ms → B (shares 40) 32 cached/14 new 438 ms; qwen35moe: A 4916 ms → C 48 cached/6 new 275 ms → B 32 cached/14 new 524 ms; chat regression cached 0/9/34, identical 62/0, turn4 58/28, replies unchanged; unit test + 3 serve tests pass. Prior: round 44 help refresh + validation matrix; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§2.44/§2.45/§2.46/§2.47/§2.48/§2.49/§2.50/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round45 inserted')
