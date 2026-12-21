p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.52 New defaults/flags' in t
t=t.replace('### 2.52 New defaults/flags','### 2.53 New defaults/flags',1)
add=open(r'tools\ref\round48_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.53 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  (12/16), ids exact. Serve MTP 2 requests: gen 395/386 ms (40.5/41.5 t/s),
  0 cached. Workspace tests pass (serve 4).'''
new='''  (12/16), ids exact. Serve MTP 2 requests: gen 395/386 ms (40.5/41.5 t/s),
  0 cached. Workspace tests pass (serve 4).
- Round 48: checkpointed verify rollback on dense qwen35. `q35_conv_ck`/
  `q35_delta_ck` record 16 per-token GDN state slots inside the batched verify
  (delta transposed in vec4 groups, `q35_delta_restore` on rollback; ~804 MiB
  lazy device memory); fallback to backup+replay if allocation fails. p2
  16-gen MTP k15: gen 373.1 ms (42.9 t/s) vs baseline 525.4 (30.5) = 1.41x;
  p2 32-gen MTP k15: gen 970.7 ms (33.0 t/s) vs baseline 1085.1 (29.5) = 1.12x
  (1.11x end-to-end; r=10 rejection step 356.5 ms, no replay); short 8-gen MTP
  k8 779.4 ms (vs 996.3 before, 242.2 baseline; 37.5% accepted); prompt lookup
  ngram1 990.2 ms; default ctx4096 works; ids exact everywhere; workspace tests
  pass.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 47 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 48 done — checkpointed verify rollback for dense qwen35 MTP/prompt-lookup spec.** `q35_conv_ck`/`q35_delta_ck` save 16 per-token GDN state slots inside the batched verify (transposed vec4 delta checkpoints + `q35_delta_restore`, ~804 MiB lazy VRAM; fallback to backup+replay on alloc failure); `set_pos` restores slot `keep` + pending normalized hidden row, no replay. p2 16-gen MTP k15: gen 373.1 ms/42.9 t/s vs baseline 525.4 ms/30.5 t/s (1.41x; 16/16 accepted); p2 32-gen MTP k15: gen 970.7 ms/33.0 t/s vs 1085.1 ms/29.5 (1.12x; 1.11x end-to-end; 35 drafted/29 accepted; r=10 rollback step 356.5 ms, no replay); short 8-gen MTP k8 779.4 ms vs 996.3 before (baseline 242.2; 6/16 accepted); prompt ngram1 990.2 ms; default ctx4096 works; all ids exact. Round 47 dense qwen35 native MTP (`--spec mtp`, greedy, k≤15, snapshots off): p2 16-gen 388.8 ms/41.2 t/s vs 525.4/30.5; p2 32-gen 1406.9 ms/22.7 t/s (r=10 replay ~255 ms); short 8-gen 996.3 ms; prompt spec ngram3 14/14 635.9 ms, ngram1 12/16 1009.9 ms; serve MTP 2 requests 395/386 ms gen, 0 cached. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token (ids exact); serve branch A 1137, C 170, B 249 ms; qwen35moe count=1 parity exact. Round 45 periodic prefix snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.53 and §5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round48 inserted')
