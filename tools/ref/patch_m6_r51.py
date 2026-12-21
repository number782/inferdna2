import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.55 New defaults/flags' in t
t=t.replace('### 2.55 New defaults/flags','### 2.56 New defaults/flags',1)
add=open(r'tools\ref\round51_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.56 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  (GPU unit test matches CPU) wired into dispatch; mHC mix/combine reference
  math + tests. No qwen4exp forward yet.
'''
new='''  (GPU unit test matches CPU) wired into dispatch; mHC mix/combine reference
  math + tests. No qwen4exp forward yet.
- Round 51: qwen4exp IQ dequant primitives: grid tables (IQ2XXS_GRID[256],
  IQ2XS_GRID[512], IQ1S_GRID[2048], KMASK_IQ2XS; KSIGNS_IQ2XS verified equal
  to ggml) + CPU dequant for IQ2_XXS (66 B), IQ2_XS (74 B), IQ1_M (56 B) in
  `dequantize_row`. Golden tests compare 256 values/type against ggml
  `dequantize_row_iq*` (tandem libggml-base.so): all bit-exact (max diff 0.0);
  gguf tests 7; workspace tests pass (engine 8, model 1, serve 4, tokenizer 1).
  GPU decoders for these IQ types still pending.
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 50 done[^\n]*', t)
assert m
status='Status: **round 51 done — qwen4exp IQ dequant primitives bit-exact vs ggml.** Grid tables IQ2XXS_GRID[256]/IQ2XS_GRID[512]/IQ1S_GRID[2048]/KMASK_IQ2XS extracted from ggml-common.h (KSIGNS_IQ2XS verified equal); CPU `dequantize_row` now decodes IQ2_XXS (66 B), IQ2_XS (74 B), IQ1_M (56 B); golden tests vs ggml `dequantize_row_iq*` on deterministic blocks require max diff 0.0 and all 256 values bit-exact (gguf tests 7, all pass). qwen4exp plan unchanged: 912/912 roles present, 0 missing (35560 MiB; BF16:78 F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281; PLE table [128,160003584] Q8_0 20752.4 MiB); no qwen4exp forward yet. Round 50 qwen4exp foundation: Qwen4Config from Gguf/GgufSet, `inferdna2 q4` plan, BF16 dequant/GEMV kernels (GPU test vs CPU), mHC `mhc_mix`/`mhc_combine` reference + tests. Round 49 qwen35moe MTP (blk.40) with Q3_K MoE staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity, 13/16 accepted, ids exact). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.56 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round51 inserted')
