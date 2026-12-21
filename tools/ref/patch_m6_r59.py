import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.63 New defaults/flags' in t
t=t.replace('### 2.63 New defaults/flags','### 2.64 New defaults/flags',1)
add=open(r'tools\ref\round59_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.64 New defaults/flags')
t=t[:idx]+add+t[idx:]
m=re.search(r'  key-pool/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring\.\n', t)
assert m
bullet='''- Round 59: qwen4exp QSA key-pool state + query/pool RoPE CPU reference:
  `rope_partial` (partial NeoX: first n_rot dims, half-pairs, theta^-2j/n_rot),
  `qsa_query_rows` (per-head RMSNorm index_q_norm [128] + RoPE at pos),
  `QsaKeyPool` (raw indexer keys per cell; completed kpool=4 blocks pooled as
  mean -> RMSNorm index_k_norm -> RoPE at first member pos; pool_cells
  member-cell layout; tail_cells padded with n_valid sentinel to kpool-1).
  Hand test idx_dim=4/kpool=2/n_rot=2/norm_k=[1,2,1,1]: block0 [2r,4r,0,0],
  block1 [-4r1 sin2, 4r1 cos2,0,0], query 2 heads at pos1
  [rq cos1, rq sin1,..], layout [0,1]/[0,1,2,3], tail [2]/[4]/[0,1,5].
  Workspace tests pass (engine 19; qwen4exp 14 = 5 GPU + 9 CPU); q4 plan
  912/912, 0 missing; remaining QSA GPU selection/sparse attention, GDN
  GPU/engine, grouped MoE, MTP, wiring.
'''
t=t[:m.end()]+bullet+t[m.end():]
ms=re.search(r'Status: \*\*round 58 done[^\n]*', t)
assert ms
status='Status: **round 59 done — qwen4exp QSA key-pool state + query/pool RoPE CPU reference.** `rope_partial` (partial NeoX first n_rot dims, half pairs, theta^-2j/n_rot; n_rot=64 of idx_dim=128), `qsa_query_rows` (per-head RMSNorm index_q_norm [128] + RoPE at token pos), `QsaKeyPool` (raw keys per cell; completed kpool=4 blocks: mean -> RMSNorm index_k_norm -> RoPE at first member pos; `pool_cells`; `tail_cells(n_valid)` with sentinel padding to kpool-1). Hand test idx_dim4/kpool2/n_rot2/norm_k=[1,2,1,1]: block0 [2r,4r,0,0], block1 [-4r1 sin2,4r1 cos2,0,0], query 2 heads pos1 [rq cos1,rq sin1,..], pool_cells [0,1]/[0,1,2,3], tail [2]/[4]/[0,1,5]. Workspace tests pass (engine 19, gguf 7, model 1, serve 4, tokenizer 1; qwen4exp 14 = 5 GPU + 9 CPU); q4 plan 912/912 roles, 0 missing; remaining QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring. Round 58 GDN single-token CPU reference `gdn_step` (fused qkv+z, fused beta/alpha, conv, delta rule, sigmoid-gated norm; hand test). Round 57 QSA GPU score kernel `qsa_score` (1.49e-7 vs CPU). Round 56 QSA scoring/selection CPU reference. Round 55 PLE GPU pipeline (`ple_gate`/`ple_norm_gated`/`ple_conv_add`; 2.74e-6/6.23e-6) + Q8_0 table gather `ple_embedding` + `q4 --ple-sample`. Round 54 PLE CPU reference. Round 53 mHC GPU pipeline (3.87e-7/2.38e-7). Round 52 extra IQ GPU GEMV `gemv_iq_extra`. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.64 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round59 inserted')
