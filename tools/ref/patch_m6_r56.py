import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.60 New defaults/flags' in t
t=t.replace('### 2.60 New defaults/flags','### 2.61 New defaults/flags',1)
add=open(r'tools\ref\round56_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.61 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  Measured qwen35moe p2 baseline: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms
  (9.3 t/s); first-token 320/320 expert misses, 79% hit by pos 50.
'''
new='''  Measured qwen35moe p2 baseline: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms
  (9.3 t/s); first-token 320/320 expert misses, 79% hit by pos 50.
- Round 56: qwen4exp QSA indexer scoring + block/tail selection CPU reference:
  `qsa_indexer_scores` (lightning indexer: score = (1/sqrt(idx_dim)) * sum_h
  ReLU(q_h.k); masked -> -inf) and `qsa_select_cells` (top_k/kpool pools by
  score desc/index tie; selected live pool member cells + kpool-1 tail cells;
  padded/invisible/tail sentinel n_kv; dense n_kv mask 0 for live selected
  cells else -inf). Tests: hand score case (3/sqrt2, 3/sqrt2, 1/sqrt2, masked
  -inf), selection with kpool4/top_k8 -> pools [0,2] + cells 0..3,8..14 and
  mask; padded members/tail sentinel; all-invisible pools -> pool cells
  sentinel while tail live; top_k=7 -> 1 pool. Workspace tests pass (engine 16,
  gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912, 0 missing. qwen35moe
  p2 baseline re-measured without debug env: prompt 4140.6 ms (13.0 t/s), gen
  954.5 ms (16.8 t/s, 59.7 ms/step); round-55 1718.2 ms gen had
  QWEN35MOE_CACHE_DEBUG=1 and is not the default; INF_Q35MOE_CACHE_MB 4608/5120
  clamped to 4096 (4 GiB offset cap; 87 slots/layer x 40).
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 55 done[^\n]*', t)
assert m
status='Status: **round 56 done — qwen4exp QSA indexer scoring + top-k pool block/tail selection CPU reference.** `qsa_indexer_scores` (score = (1/sqrt(idx_dim)) * sum_h ReLU(q_h.k), masked -> -inf; matches ggml lightning indexer with uniform 1/sqrt(dim) weights) and `qsa_select_cells` (n_top_pool = min(n_pool, top_k/kpool); score desc/index tie; live pool member cells + kpool-1 tail cells; padded/invisible/tail sentinel n_kv; dense n_kv mask 0 for live selected else -inf); hand tests for scores and selection incl. padded members, all-invisible pools, top_k truncation. Workspace tests pass (engine 16, gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912 roles, 0 missing; remaining QSA key-pool state/GPU sparse attention, GDN, grouped MoE, MTP block, engine wiring. qwen35moe p2 baseline re-measured without debug: prompt 4140.6 ms (13.0 t/s), gen 954.5 ms (16.8 t/s, 59.7 ms/step), ids exact; INF_Q35MOE_CACHE_MB >4096 clamped (4 GiB offset cap; 87 slots/layer x 40 = 4078.1 MiB); pos0 239 ms 320/320 misses. Round 55 qwen4exp PLE GPU pipeline (`ple_gate`/`ple_norm_gated`/`ple_conv_add` + gemv_bf16 + mhc_norm; max hidden diff 2.74e-6, history 6.23e-6) + real Q8_0 table gather `ple_embedding` + `q4 --ple-sample` (16 rows -> 2048 f32). Round 54 PLE CPU reference (hash/EOS/layer hand tests). Round 53 mHC GPU pipeline (max diff 3.87e-7/2.38e-7). Round 52 extra IQ GPU GEMV `gemv_iq_extra`. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.61 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round56 inserted')
