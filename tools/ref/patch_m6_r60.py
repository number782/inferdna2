import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.64 New defaults/flags' in t
t=t.replace('### 2.64 New defaults/flags','### 2.65 New defaults/flags',1)
add=open(r'tools\ref\round60_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.65 New defaults/flags')
t=t[:idx]+add+t[idx:]
m=re.search(r'  GPU/engine, grouped MoE, MTP, wiring\.\n', t)
assert m
bullet='''- Round 60: qwen35moe per-layer expert-slot strides: `layer_stride[l] =
  align16(gate+up+down)` + `layer_base[l]` instead of one uniform stride sized
  by the IQ4_XS layers; `stage_experts` returns absolute byte offsets in
  `chosen`/`misses`, `fill_staging` uses the layer stride, `append_ffn` copies
  `i*stride -> byte offset` and passes byte offsets to the fused IQ kernels
  unchanged. Default 4096 MiB cache: 98 slots/layer (was 87), per-slot total
  41.38 MiB, 4055.5 MiB; 99 slots would exceed the u32 offset cap. p2
  54-token prompt: 4076.3 ms (13.2 t/s) vs 4140.6 (13.0); gen 945.7 ms
  (16.9 t/s, 59.1 ms/step) vs 954.5 (16.8); ids exact. 5-token baseline
  8-gen prompt 884.8 ms, gen 655.4 ms (12.2 t/s), ids [11751,13,198,760,6511,
  314,9338,369]; MTP k4 8-gen ids exact, drafted 10/accepted 7 (70.0%).
  Workspace tests pass (engine 19, gguf 7, model 1, serve 4, tokenizer 1);
  q4 plan 912/912, 0 missing; dense 8-gen ids unchanged.
'''
t=t[:m.end()]+bullet+t[m.end():]
ms=re.search(r'Status: \*\*round 59 done[^\n]*', t)
assert ms
status='Status: **round 60 done — qwen35moe per-layer expert-slot strides (98 vs 87 LRU slots/layer in 4055.5 MiB).** `layer_stride[l]=align16(gate+up+down)` per layer + `layer_base[l]` layout; `stage_experts` returns absolute byte offsets, `fill_staging` uses layer stride, `append_ffn` copies `i*stride -> byte offset` and passes byte offsets to the fused IQ MoE kernels unchanged; cache cap from per-slot total (41.38 MiB), staging sized by max stride. Default 4096 MiB gives 98 slots/layer (was 87; 99 would exceed u32 offset cap). p2 54-token prompt: 4076.3 ms (13.2 t/s) vs 4140.6 (13.0); gen 945.7 ms (16.9 t/s, 59.1 ms/step) vs 954.5 (16.8); ids exact. 5-token baseline 8-gen: prompt 884.8 ms, gen 655.4 ms (12.2 t/s), ids [11751,13,198,760,6511,314,9338,369]; MTP k4 8-gen ids exact, drafted 10/accepted 7 (70.0%). Workspace tests pass (engine 19, gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912 roles, 0 missing; dense 8-gen ids unchanged. Round 59 QSA key-pool state + query/pool RoPE CPU reference (QsaKeyPool, qsa_query_rows, rope_partial; hand test). Round 58 GDN single-token CPU reference `gdn_step`. Round 57 QSA GPU score kernel `qsa_score` (1.49e-7). Round 56 QSA scoring/selection CPU reference. Round 55 PLE GPU pipeline + Q8_0 table gather. Round 54 PLE CPU reference. Round 53 mHC GPU pipeline. Round 52 extra IQ GPU GEMV. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.65 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round60 inserted')
