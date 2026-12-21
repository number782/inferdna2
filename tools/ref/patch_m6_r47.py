p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.51 New defaults/flags' in t
t=t.replace('### 2.51 New defaults/flags','### 2.52 New defaults/flags',1)
add=open(r'tools\ref\round47_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.52 New defaults/flags')
t=t[:idx]+add+t[idx:]
# add validation list item after round 46 bullet (before Status line)
old='''  C(48 shared) 170 ms, B(32 shared) 249 ms (was 438); qwen35moe count=1 parity
  exact; workspace tests pass.'''
new='''  C(48 shared) 170 ms, B(32 shared) 249 ms (was 438); qwen35moe count=1 parity
  exact; workspace tests pass.
- Round 47: dense qwen35 native MTP (`blk.32`): batched all-logits head
  (`forward_batch_logits`), verify + GDN/pending rollback/replay, MTP block with
  own K/V cache and post-output-norm `h_nextn` pending/chain hidden, catch-up in
  single/batched forwards, drafting (`--spec mtp`, `--spec-k` up to 15, greedy
  only, snapshots disabled); `--spec prompt` enabled on dense qwen35. p2 16-gen:
  baseline gen 525.4 ms (30.5 t/s) vs MTP k15 **388.8 ms (41.2 t/s)** (1.35x;
  drafted/accepted 16/16), ids exact. p2 32-gen: baseline 1085.1 ms (29.5 t/s)
  vs MTP k15 1406.9 ms (22.7 t/s), 35 drafted/29 accepted (one r=10 rejection
  replays ~250 ms). Short 8-gen: baseline 242.2 ms vs MTP 996.3 ms (6/16
  accepted). Prompt lookup on qwen35: ngram3 635.9 ms (14/14), ngram1 1009.9 ms
  (12/16), ids exact. Serve MTP 2 requests: gen 395/386 ms (40.5/41.5 t/s),
  0 cached. Workspace tests pass (serve 4).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 46 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 47 done — dense qwen35 native MTP + batched verify/rollback + prompt-lookup spec on qwen35.** `--spec mtp` (greedy, `--spec-k` 1..=15, snapshots disabled): MTP block `blk.32` with own f32 KV, post-output-norm target hidden pending/chain, catch-up in batched/single forwards; batched all-logits head + verify with GDN/pending backup + accepted-prefix replay rollback. p2 16-gen: gen 388.8 ms/41.2 t/s vs baseline 525.4 ms/30.5 t/s (1.35x; 16/16 accepted, ids exact); p2 32-gen: 1406.9 ms/22.7 t/s vs 1085.1 ms/29.5 t/s (35 drafted/29 accepted; r=10 rollback replay costs ~250 ms); short 8-gen: 996.3 ms vs 242.2 ms (6/16 accepted); serve MTP 2 requests 395/386 ms gen, 0 cached. `--spec prompt` on qwen35 works (ngram3 14/14, 635.9 ms; ngram1 12/16, 1009.9 ms), still slower than baseline. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token-by-token (ids exact); serve branch A 1137, C 170, B 249 ms; qwen35moe count=1 parity exact. Round 45 periodic prefix snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.52 and §5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round47 inserted')
