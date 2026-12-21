import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.68 New defaults/flags' in t
t=t.replace('### 2.68 New defaults/flags','### 2.69 New defaults/flags',1)
add=open(r'tools\ref\round64_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.69 New defaults/flags')
t=t[:idx]+add+t[idx:]
m=re.search(r'  0 missing; dense 8-gen ids unchanged\.\n', t)
assert m, 'round63 bullet end'
bullet='''- Round 64: qwen4exp GDN GPU pipeline: `q4_gnorm` (sigmoid output gate copy
  of q35_gnorm) + reused `q35_conv`/`q35_delta`/`gemv_f32` (fused qkv_gate
  [qkv|z], fused beta_alpha [beta|alpha] via binding offsets, z bound at
  qkv_gate+z, ssm_out). Test hidden2/groups1/rank1/state128/conv2 vs CPU
  `gdn_step`: max out diff 1.05e-9, conv 0.00, delta 3.49e-10; workspace tests
  pass (engine 22; qwen4exp 17 = 6 GPU + 11 CPU); q4 plan 912/912, 0 missing;
  remaining QSA GPU attention/selection, GDN engine wiring (real IQ4_XS/BF16),
  grouped MoE GPU, MTP, wiring; dense 8-gen unchanged.
'''
t=t[:m.end()]+bullet+t[m.end():]
ms=re.search(r'Status: \*\*round 63 done[^\n]*', t)
assert ms
status='Status: **round 64 done — qwen4exp GDN GPU pipeline (`q4_gnorm` + `q35_conv`/`q35_delta`/`gemv_f32`) validated vs CPU `gdn_step`.** `q4_gnorm` = q35_gnorm with sigmoid(z) gate (same bindings/push); GDN GPU test: fused qkv_gate via gemv_f32 -> q35_conv -> q35_delta (beta/alpha bound at ba offsets; sigmoid/softplus internal) -> q4_gnorm (Z bound at qkv_gate+z) -> gemv_f32 ssm_out; hidden2/groups1/rank1/state128/conv2 deterministic f32 weights vs CPU: max out diff 1.05e-9, conv 0.00, delta 3.49e-10. Workspace tests pass (engine 22, gguf 7, model 1, serve 4, tokenizer 1; qwen4exp 17 = 6 GPU + 11 CPU); q4 plan 912/912 roles, 0 missing; remaining QSA GPU attention/selection, GDN engine wiring (IQ4_XS/BF16), grouped MoE GPU, MTP blk.40, engine wiring. Round 63 qwen35moe verify snapshot trimming: recurrent-only conv+delta (62.8 MiB vs 85.9 MiB at pos54, -27%; ~130->62.8 at pos1024, -52%), no KV copy; MTP k4 ids exact (10/7 accepted rollback; p2 14/14). Round 62 QSA full-attention CPU ref `qsa_attention_step`. Round 61 MoE CPU ref. Round 60 qwen35moe per-layer expert cache 98 slots/layer (4055.5 MiB; p2 prompt 4076.3 ms/13.2 t/s, gen 945.7 ms/16.9 t/s). Round 59 QSA key-pool CPU ref. Round 58 GDN CPU ref. Round 57 QSA GPU score kernel. Round 56 QSA scoring/selection CPU ref. Round 55 PLE GPU pipeline + Q8_0 table gather. Round 54 PLE CPU ref. Round 53 mHC GPU pipeline. Round 52 extra IQ GPU GEMV. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC ref. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.69 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round64 inserted')
