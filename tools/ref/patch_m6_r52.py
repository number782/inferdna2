import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.56 New defaults/flags' in t
t=t.replace('### 2.56 New defaults/flags','### 2.57 New defaults/flags',1)
add=open(r'tools\ref\round52_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.57 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  `dequantize_row`. Golden tests compare 256 values/type against ggml
  `dequantize_row_iq*` (tandem libggml-base.so): all bit-exact (max diff 0.0);
  gguf tests 7; workspace tests pass (engine 8, model 1, serve 4, tokenizer 1).
  GPU decoders for these IQ types still pending.
'''
new='''  `dequantize_row`. Golden tests compare 256 values/type against ggml
  `dequantize_row_iq*` (tandem libggml-base.so): all bit-exact (max diff 0.0);
  gguf tests 7; workspace tests pass (engine 8, model 1, serve 4, tokenizer 1).
- Round 52: qwen4exp extra IQ GPU GEMV: `extra_table_words()` (5666 u32:
  KSIGNS@0, KMASK@32, IQ2XXS_GRID@34, IQ2XS_GRID@546, IQ1S_GRID@1570; old
  table_words untouched) + `gemv_iq_extra.comp`/kernel (W,X,O,T; wave32/row;
  ty 0/1/2 = IQ2_XXS/IQ2_XS/IQ1_M; 8 lanes per 32-value group, 4 superblocks
  per wave). GPU test `iq_extra_gemv_matches_cpu_dequant` compares 3 rows x
  3 types (in_dim 512, 2 blocks) against CPU dequant+dot; all pass at 1e-4.
  Workspace tests pass (engine 9). q4 plan unchanged (912/912 roles, expert
  formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3);
  single-token GPU GEMV now covers these 3 IQ types; grouped MoE/mHC/PLE/QSA/
  GDN/MTP still open.
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 51 done[^\n]*', t)
assert m
status='Status: **round 52 done — qwen4exp extra IQ GPU GEMV (IQ2_XXS / IQ2_XS / IQ1_M).** `iq_tables::extra_table_words()` packs 5666 u32 (KSIGNS@0, KMASK@32, IQ2XXS@34, IQ2XS@546, IQ1S@1570; legacy `table_words()` untouched); new `gemv_iq_extra.comp`/kernel (W,X,O,T; wave32/row; push ty 0/1/2; 8 lanes per 32-value group, 4 superblocks per wave) mirrors CPU dequant math for IQ2_XXS (66 B), IQ2_XS (74 B), IQ1_M (56 B). GPU unit test `iq_extra_gemv_matches_cpu_dequant` compares 3 rows x 3 types (in_dim 512) against CPU `dequantize_row`+dot: all pass within 1e-4; workspace tests pass (engine 9, gguf 7, model 1, serve 4, tokenizer 1); q4 plan unchanged (912/912 roles, 0 missing; expert formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3); dense 8-gen ids unchanged. Round 51 CPU dequant for IQ2_XXS/IQ2_XS/IQ1_M bit-exact vs ggml `dequantize_row_iq*` (golden tests, gguf 7) with ggml grid tables. Round 50 qwen4exp foundation: ModelConfig from Gguf/GgufSet (`Qwen4Config` mHC/PLE/QSA/GDN + U64 n-gram multipliers), `inferdna2 q4` plan, BF16 dequant/GEMV kernels (GPU test), mHC `mhc_mix`/`mhc_combine` reference + tests. Round 49 qwen35moe MTP (blk.40) Q3_K MoE staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted, ids exact). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.57 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round52 inserted')
