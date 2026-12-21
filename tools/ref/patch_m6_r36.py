p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.40 New defaults/flags' in t
t=t.replace('### 2.40 New defaults/flags','### 2.41 New defaults/flags',1)
add=open(r'tools\ref\round36_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.41 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 35: hybrid prompt-prefix reuse via full state snapshots
  (`Runner::snapshot_state/restore_state`, magic `Q35S`: used KV + conv + delta
  state; Session restores when snapshot position == reused prefix). Serve test:
  qwen35 13-token req with 12 cached → 34 ms prompt (vs 158 ms for 5 new);
  qwen35moe 13-token req with 12 cached → 68 ms prompt (vs 808 ms); identical
  greedy outputs. Exact-position match only; no disk persistence.'''
new='''- Round 35: hybrid prompt-prefix reuse via full state snapshots
  (`Runner::snapshot_state/restore_state`, magic `Q35S`: used KV + conv + delta
  state; Session restores when snapshot position == reused prefix). Serve test:
  qwen35 13-token req with 12 cached → 34 ms prompt (vs 158 ms for 5 new);
  qwen35moe 13-token req with 12 cached → 68 ms prompt (vs 808 ms); identical
  greedy outputs. Exact-position match only; no disk persistence.
- Round 36: qwen35moe cache default 4096 MiB (87 slots/layer, allocation
  halving fallback); p2 gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072),
  16-gen 1324.9 ms / 12.1 tok/s. Generic chat-template rewrite for
  `ident.startswith/endswith`: qwen35moe renders its real 192-token template
  (was 13-token ChatML fallback); chat `hi` → "Hi. What do you need?"
  (prompt 12.1 s cold, gen 404 ms / 17.3 tok/s).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 35 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 36 done — qwen35moe cache default 4096 MiB with allocation-halving fallback (p2 8-gen 426.2 ms / 18.8 tok/s; 16-gen 1324.9 ms / 12.1 tok/s; ids exact) + generic chat-template startswith/endswith rewrite so qwen35moe uses its real 192-token template ("Hi. What do you need?"); round 35 hybrid state-snapshot prompt reuse; round 34 qwen35moe one-submit pipeline + table-only cache init; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round36 inserted')
