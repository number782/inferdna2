import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.67 New defaults/flags' in t
t=t.replace('### 2.67 New defaults/flags','### 2.68 New defaults/flags',1)
add=open(r'tools\ref\round63_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.68 New defaults/flags')
t=t[:idx]+add+t[idx:]
anchor='''  have complete CPU step refs; remaining QSA GPU attention/selection, GDN
  GPU, grouped MoE GPU, MTP, engine wiring.
'''
assert anchor in t
bullet='''- Round 63: qwen35moe verify snapshot trimming: `snapshot_verify_state`/
  `restore_verify_state` copy only conv+delta state of the 30 recurrent layers
  (header 20 B + 30*(96 KiB + 2 MiB) = 62.8 MiB) and skip the used-KV copy
  (append-only; accepted prefix replayed; stale cells beyond pos never read).
  At pos 54: 85.9 MiB -> 62.8 MiB (-27%); at pos 1024 ~130 MiB -> 62.8 MiB
  (-52%). MTP k4 8-gen ids exact (drafted 10/accepted 7, rollback exercised);
  p2 MTP k4 16-gen ids exact (14/14, 4198.5 ms prompt, 1308.1 ms gen); public
  snapshot_state/restore_state unchanged for prompt cache. Workspace tests
  pass (engine 21, gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912,
  0 missing; dense 8-gen ids unchanged.
'''
t=t.replace(anchor, anchor+bullet,1)
ms=re.search(r'Status: \*\*round 62 done[^\n]*', t)
assert ms
status='Status: **round 63 done — qwen35moe verify snapshot trimming (recurrent-only, no KV copy).** `snapshot_verify_state`/`restore_verify_state`: header (magic 0x51525646,pos,n_rec,conv_stride,delta_stride) + conv+delta regions of the 30 non-full layers only; KV not copied (append-only; accepted prefix replayed; positions past new pos never read); verify_drafts/set_pos use it; public snapshot_state/restore_state unchanged. Snapshot at pos54: 85.9 -> 62.8 MiB (-27%); at pos1024 ~130 -> 62.8 MiB (-52%). MTP k4 ids exact: 5-token 8-gen (10 drafted/7 accepted, rollback), p2 16-gen (14/14; prompt 4198.5 ms, gen 1308.1 ms). Workspace tests pass (engine 21, gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912 roles, 0 missing; dense 8-gen ids unchanged. Round 62 QSA full-attention step CPU reference `qsa_attention_step`; all qwen4exp layer types have complete CPU refs; remaining QSA GPU attention/selection, GDN GPU, grouped MoE GPU, MTP, engine wiring. Round 61 MoE CPU reference `moe_step`. Round 60 qwen35moe per-layer expert-slot strides (98 vs 87 slots/layer, 4055.5 MiB; p2 prompt 4076.3 ms/13.2 t/s, gen 945.7 ms/16.9 t/s, ids exact). Round 59 QSA key-pool state CPU ref. Round 58 GDN CPU ref. Round 57 QSA GPU score kernel. Round 56 QSA scoring/selection CPU ref. Round 55 PLE GPU pipeline + Q8_0 table gather. Round 54 PLE CPU ref. Round 53 mHC GPU pipeline. Round 52 extra IQ GPU GEMV. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC ref. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.68 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round63 fixed; section', t.count('### 2.67 Round 63'), 'flags', t.count('### 2.68 New defaults'))
