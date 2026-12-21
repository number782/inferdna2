import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.57 New defaults/flags' in t
t=t.replace('### 2.57 New defaults/flags','### 2.58 New defaults/flags',1)
add=open(r'tools\ref\round53_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.58 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  single-token GPU GEMV now covers these 3 IQ types; grouped MoE/mHC/PLE/QSA/
  GDN/MTP still open.
'''
new='''  single-token GPU GEMV now covers these 3 IQ types; grouped MoE/mHC/PLE/QSA/
  GDN/MTP still open.
- Round 53: qwen4exp mHC GPU pipeline: `mhc_norm` (per-stream RMSNorm with
  folded gamma; one WG per stream), `mhc_lo` (1/hc fused down+inject split,
  SiLU), `mhc_mixed` (gated mean over streams), `mhc_combine` (2*sigmoid(inject)
  scatter add) + existing `gemv_q8k0` for down [260,8192]/up [8192,256] with
  explicit pipeline barriers. GPU test at real geometry (hc=4, hidden=2048,
  rank=256; Q8_0-encoded synthetic weights, f16 scale) vs CPU `dequantize_row` +
  `mhc_mix`/`mhc_combine`: max mixed diff 3.87e-7, max residual diff 2.38e-7
  (tolerance 1e-5); workspace tests pass (engine 10). q4 plan unchanged
  (912/912 roles); mHC now done on GPU; PLE/QSA/GDN/grouped MoE/MTP remain.
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 52 done[^\n]*', t)
assert m
status='Status: **round 53 done — qwen4exp mHC GPU read/combine pipeline validated vs CPU at real geometry.** Four kernels (`mhc_norm` per-stream RMSNorm w/ folded gamma, `mhc_lo` 1/hc fused down+inject split+SiLU, `mhc_mixed` gated mean, `mhc_combine` 2*sigmoid(inject) scatter add) + existing `gemv_q8k0` down [260,8192]/up [8192,256] with explicit compute barriers; GPU test (hc=4, hidden=2048, rank=256, Q8_0-encoded synthetic weights) vs CPU `dequantize_row`+`mhc_mix`/`mhc_combine`: max mixed diff 3.87e-7, max residual diff 2.38e-7 (tol 1e-5); workspace tests pass (engine 10, gguf 7, model 1, serve 4, tokenizer 1). q4 plan unchanged (912/912 roles, 0 missing; expert formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3); missing ops now PLE/QSA/GDN/grouped MoE/MTP. Round 52 extra IQ GPU GEMV `gemv_iq_extra` (IQ2_XXS/IQ2_XS/IQ1_M; W,X,O,T; extra_table_words 5666 u32; GPU test vs CPU 1e-4). Round 51 CPU dequant IQ2_XXS/IQ2_XS/IQ1_M bit-exact vs ggml (golden, gguf 7). Round 50 qwen4exp foundation: config/plan from Gguf/GgufSet (`Qwen4Config`), BF16 dequant/GEMV, mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K MoE staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted, ids exact). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.58 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round53 inserted')
