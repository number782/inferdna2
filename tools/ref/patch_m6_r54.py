import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.58 New defaults/flags' in t
t=t.replace('### 2.58 New defaults/flags','### 2.59 New defaults/flags',1)
add=open(r'tools\ref\round54_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.59 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  (912/912 roles); mHC now done on GPU; PLE/QSA/GDN/grouped MoE/MTP remain.
'''
new='''  (912/912 roles); mHC now done on GPU; PLE/QSA/GDN/grouped MoE/MTP remain.
- Round 54: qwen4exp PLE CPU reference: `ple_rows` (u64 n-gram hash per
  reference `qwen4exp_ple_rows_of`; n=2..ngram, wrapping multiply, XOR, per-head
  `% vocab + offset`), `ple_rows_for_tokens` (EOS-cut/missing rules; own EOS
  keeps context), `ple_layer` (BF16 key/value matvecs as f32 reference, grouped
  RMSNorm on key/query/conv with per-stream gamma, signed-sqrt dot gate, gated
  value broadcast, depthwise causal conv kern 4 dilated by ngram 3 with
  9-token/channel history updated in place, SiLU, residual add). Tests: hand
  hash cases ([2,1,4], m=[3,5,7] -> [13,23,61,71]; modulo/offset -> [3,1003,
  1,14]; u64 wrap), EOS-cut rows for tokens [5,2,7] eos 2, hand PLE layer case
  (hc=2/hidden=2/emb=2/kern=2/ngram=2; expected 1+2g+silu(1), lag-2 history
  3.0 -> 0.5*3+1=2.5). Workspace tests pass (engine 13; qwen4exp 8). q4 plan
  unchanged 912/912; PLE GPU/QSA/GDN/grouped MoE/MTP remain.
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 53 done[^\n]*', t)
assert m
status='Status: **round 54 done — qwen4exp PLE CPU reference (hash rows + full layer + dilated conv history).** `ple_rows`: n=2..ngram u64-wrapping `(ctx[0]*m[0]) ^ ...`, per-head `% vocab + offset` (16 heads for ngram 3 x 8); `ple_rows_for_tokens`: missing predecessor/EOS cuts window, own EOS does not cut; `ple_layer`: key/value projections, grouped RMSNorm (key/query/conv, per-stream gamma), `s=key·query/sqrt(hidden)`, `gate=sigmoid(sign(s)*sqrt(max(|s|,1e-6)))`, gated value broadcast, depthwise causal conv kern 4 dilated by 3 with 9-token/channel history, SiLU, residual add. Tests: hand hash ([2,1,4], m=[3,5,7] -> [13,23,61,71]; per-head modulo/offset -> [3,1003,1,14]; u64 wrap), EOS-cut rows ([5,2,7] eos 2 -> [5,5,11,11]/[31,31,17,17]/[31,31,17,17]), hand PLE layer case (hc=2/hidden=2/emb=2/kern=2/ngram=2; 1+2g+silu(1); preloaded lag-2 hist 3.0 -> 0.5*3+1=2.5). Workspace tests pass (engine 13, gguf 7, model 1, serve 4, tokenizer 1). q4 plan unchanged (912/912 roles, 0 missing; PLE GPU/QSA/GDN/grouped MoE/MTP missing). Round 53 mHC GPU pipeline `mhc_norm`/`mhc_lo`/`mhc_mixed`/`mhc_combine` + gemv_q8k0; GPU test hc=4/hidden=2048/rank=256 max diff 3.87e-7/2.38e-7. Round 52 extra IQ GPU GEMV `gemv_iq_extra` (IQ2_XXS/IQ2_XS/IQ1_M). Round 51 CPU IQ2_XXS/IQ2_XS/IQ1_M dequant bit-exact vs ggml (golden, gguf 7). Round 50 qwen4exp config/plan + BF16 GEMV/dequant + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K MoE staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted, ids exact). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.59 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round54 inserted')
