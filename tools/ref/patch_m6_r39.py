p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.43 New defaults/flags' in t
t=t.replace('### 2.43 New defaults/flags','### 2.44 New defaults/flags',1)
add=open(r'tools\ref\round39_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.44 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 38: hybrid prompt reuse for identical prompts and prefixes via dual
  snapshots (`prefill_snapshot` at prompt.len() with logits, `end_snapshot` at
  KV end with logits); full reuse skips prefill entirely and uses stored logits.
  Serve: dense req identical 5 cached / 0 new / 0 ms prompt (was 158 ms);
  extended 12 cached/1 new/34 ms; qwen35moe identical 5 cached/0 new/0 ms
  (was 829 ms), extended 12 cached/1 new/69 ms, identical gen 255 ms /
  31.4 tok/s; outputs identical.'''
new='''- Round 38: hybrid prompt reuse for identical prompts and prefixes via dual
  snapshots (`prefill_snapshot` at prompt.len() with logits, `end_snapshot` at
  KV end with logits); full reuse skips prefill entirely and uses stored logits.
  Serve: dense req identical 5 cached / 0 new / 0 ms prompt (was 158 ms);
  extended 12 cached/1 new/34 ms; qwen35moe identical 5 cached/0 new/0 ms
  (was 829 ms), extended 12 cached/1 new/69 ms, identical gen 255 ms /
  31.4 tok/s; outputs identical.
- Round 39: multi-turn chat reuse via assistant-header boundary snapshots:
  `assistant_header_ends` + `Runner::prefill_with_snapshots` capture state after
  each `<|im_start|>assistant\\n` during prefill (last 4 kept, no logits);
  Session tries end → prefill → boundary snapshots. Serve 3-turn chat: dense
  cached 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe cached 0/199/222
  (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new); replies
  unchanged.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 38 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 39 done — multi-turn chat prompt reuse via assistant-header boundary snapshots (`assistant_header_ends` + `Runner::prefill_with_snapshots`; dense cached 0/9/34 over 3 chat turns; qwen35moe cached 0/199/222; turn3 dense prompt 1928→1228 ms; qwen35moe 2nd/3rd turns 1503/1352 ms for 21/20 new tokens); round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache default + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline + table-only cache init; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§2.44/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round39 inserted')
