import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.59 New defaults/flags' in t
t=t.replace('### 2.59 New defaults/flags','### 2.60 New defaults/flags',1)
add=open(r'tools\ref\round55_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.60 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  unchanged 912/912; PLE GPU/QSA/GDN/grouped MoE/MTP remain.
'''
new='''  unchanged 912/912; PLE GPU/QSA/GDN/grouped MoE/MTP remain.
- Round 55: qwen4exp PLE GPU pipeline + real Q8_0 table gather: `ple_gate`
  (signed-sqrt dot gate), `ple_norm_gated` (gated-value grouped RMSNorm),
  `ple_conv_add` (BF16 depthwise causal conv kern4/dilation3, history shift,
  SiLU, residual add) + reused `gemv_bf16` key/value and `mhc_norm`; GPU test at
  real geometry (hc=4/hidden=2048/emb=2048/kern=4/ngram=3) vs CPU
  `dequantize_row(BF16)`+`ple_layer`: max hidden diff 2.74e-6, history diff
  6.23e-6; `ple_embedding` gathers real Q8_0 table rows (136 B/row,
  20.75 GiB shard2) and `q4 --ple-sample` hashes tokens [11751,13,198,32,13]
  -> rows in range, 16 rows -> 2048 f32 (min -0.988 max 1.086 l2 14.12).
  Workspace tests pass (engine 14, gguf 7, model 1, serve 4, tokenizer 1);
  q4 plan 912/912, 0 missing; remaining QSA/GDN/grouped MoE/MTP/engine wiring.
  Measured qwen35moe p2 baseline: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms
  (9.3 t/s); first-token 320/320 expert misses, 79% hit by pos 50.
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 54 done[^\n]*', t)
assert m
status='Status: **round 55 done — qwen4exp PLE GPU pipeline + real Q8_0 table gather.** Kernels `ple_gate` (signed-sqrt dot gate), `ple_norm_gated` (gated-value grouped RMSNorm), `ple_conv_add` (BF16 conv kern4 dilation3, history, SiLU, residual) reuse `gemv_bf16` key/value + `mhc_norm`; GPU test at real geometry (hc=4/hidden=2048/emb=2048/kern=4/ngram=3) vs CPU `dequantize_row(BF16)`+`ple_layer`: max hidden diff 2.74e-6, history 6.23e-6. `ple_embedding` gathers real Q8_0 `per_layer_token_embd` rows (136 B/row, 20.75 GiB shard2; optional scale); `inferdna2 q4 --ple-sample` hashes [11751,13,198,32,13] (eos 248044, 16 heads) -> rows in range; 16 rows -> 2048 f32 (min -0.988 max 1.086 mean 0.0037 l2 14.12). Workspace tests pass (engine 14, gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912 roles, 0 missing; remaining QSA/GDN/grouped MoE/MTP/engine wiring. Measured qwen35moe p2 54-token baseline: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms (9.3 t/s, 107.4 ms/step); resident 2036 MiB, cache 4078.1 MiB (87 slots/layer x 40), pos0 239 ms with 320/320 expert misses, 79% hit by pos 50. Round 54 PLE CPU reference (ple_rows hash, EOS-cut rows, ple_layer hand tests). Round 53 mHC GPU pipeline (mhc_norm/lo/mixed/combine; max diff 3.87e-7/2.38e-7). Round 52 extra IQ GPU GEMV `gemv_iq_extra`. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.60 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round55 inserted')
