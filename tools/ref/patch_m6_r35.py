p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.39 New defaults/flags' in t
t=t.replace('### 2.39 New defaults/flags','### 2.40 New defaults/flags',1)
add=open(r'tools\ref\round35_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.40 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 34: qwen35moe single-submit-per-layer pipeline (41 submits/token vs 81)
  + table-only cache init (no 3 GiB zero-fill; total run 5.43 s). 16-gen
  1328.0 ms (12.0 tok/s, 1.63x vs round 32); p2 prompt 4500.6 ms (1.67x),
  8-gen 463.9 ms (17.2 tok/s, 1.89x); ids unchanged exact.'''
new='''- Round 34: qwen35moe single-submit-per-layer pipeline (41 submits/token vs 81)
  + table-only cache init (no 3 GiB zero-fill; total run 5.43 s). 16-gen
  1328.0 ms (12.0 tok/s, 1.63x vs round 32); p2 prompt 4500.6 ms (1.67x),
  8-gen 463.9 ms (17.2 tok/s, 1.89x); ids unchanged exact.
- Round 35: hybrid prompt-prefix reuse via full state snapshots
  (`Runner::snapshot_state/restore_state`, magic `Q35S`: used KV + conv + delta
  state; Session restores when snapshot position == reused prefix). Serve test:
  qwen35 13-token req with 12 cached → 34 ms prompt (vs 158 ms for 5 new);
  qwen35moe 13-token req with 12 cached → 68 ms prompt (vs 808 ms); identical
  greedy outputs. Exact-position match only; no disk persistence.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 34 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 35 done — hybrid prompt-prefix reuse via full state snapshots (qwen35/qwen35moe; `Runner::snapshot_state/restore_state`; serve test: 12 cached tokens → qwen35 prompt 34 ms vs 158 ms, qwen35moe 68 ms vs 808 ms; outputs unchanged); round 34 qwen35moe one-submit pipeline + table-only cache init; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round35 inserted')
