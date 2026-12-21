p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.44 New defaults/flags' in t
t=t.replace('### 2.44 New defaults/flags','### 2.45 New defaults/flags',1)
add=open(r'tools\ref\round40_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.45 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 39: multi-turn chat reuse via assistant-header boundary snapshots:
  `assistant_header_ends` + `Runner::prefill_with_snapshots` capture state after
  each `<|im_start|>assistant\\n` during prefill (last 4 kept, no logits);
  Session tries end → prefill → boundary snapshots. Serve 3-turn chat: dense
  cached 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe cached 0/199/222
  (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new); replies
  unchanged.'''
new='''- Round 39: multi-turn chat reuse via assistant-header boundary snapshots:
  `assistant_header_ends` + `Runner::prefill_with_snapshots` capture state after
  each `<|im_start|>assistant\\n` during prefill (last 4 kept, no logits);
  Session tries end → prefill → boundary snapshots. Serve 3-turn chat: dense
  cached 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe cached 0/199/222
  (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new); replies
  unchanged.
- Round 40: fast state snapshots — `snap_buf` prefers host-CACHED coherent
  memory (save 434→24 ms dense; moe 35 ms) + batched region copies (4 submits
  vs 18/22; in-memory layout K-group then V-group) + `INF_SNAP_DEBUG=1` timing.
  Re-measured 3-turn chat: dense prompt 444/946/900 ms (cached 0/9/34); moe
  11335/1096/938 ms (cached 0/199/222); outputs identical. Round-39 prompt
  times superseded.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 39 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 40 done — fast hybrid state snapshots (host-cached staging buffer + batched region copies; snapshot save 434→24 ms dense, 35 ms qwen35moe, restore 15/20 ms; 3-turn chat prompt dense 444/946/900 ms cached 0/9/34, qwen35moe 11335/1096/938 ms cached 0/199/222, outputs identical); round 39 multi-turn chat reuse via assistant-header boundary snapshots; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache default + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline + table-only cache init; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§2.44/§2.45/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round40 inserted')
