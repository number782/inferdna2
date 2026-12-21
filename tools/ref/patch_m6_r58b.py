import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.62 New defaults/flags' in t
t=t.replace('### 2.62 New defaults/flags','### 2.63 New defaults/flags',1)
add=open(r'tools\ref\round58_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.63 New defaults/flags')
t=t[:idx]+add+t[idx:]
m=re.search(r'\(engine 17; qwen4exp 12 = 5 GPU \+ 7 CPU\); q4 plan 912/912, 0 missing; QSA\n  scoring CPU\+GPU done; top-k/selection GPU, key-pool state, sparse attention,\n  GDN, grouped MoE, MTP, wiring remain\.\n', t)
assert m, 'round57 bullet anchor'
bullet='''- Round 58: qwen4exp GDN single-token CPU reference `gdn_step` (GdnWeights/
  GdnShape/GdnState): fused attn_qkv_gate [12288,2048] (qkv 8192 = q 2048/k
  2048/v 4096, z 4096), fused ssm_beta_alpha [64,2048] (beta 0..31, alpha
  32..63; beta=sigmoid, gate=softplus(alpha+dt)*a), conv1d kernel4 hist3 +
  SiLU, per-head L2 norm 128, delta state [32][128][128] (hv%groups, decay
  exp(gate), delta=(v-row.k)*beta, row+=delta*k, out=row.q/sqrt(state)),
  gated RMSNorm with SIGMOID output gate (qwen4exp difference vs Qwen3.5
  SiLU), ssm_out [2048,4096]. Hand test hidden2/groups1/rank2/state2/conv2:
  out [0.7070962,0.7070962] vs 1/sqrt2 (eps 1e-6, tol 1e-4), delta [1]/[7] =
  0.5*silu(1), conv history [0,1,0,1,1,0,0,1]. Workspace tests pass (engine 18;
  qwen4exp 13 = 5 GPU + 8 CPU); q4 plan 912/912, 0 missing; remaining QSA
  key-pool/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring.
'''
t=t[:m.end()]+bullet+t[m.end():]
ms=re.search(r'Status: \*\*round 57 done[^\n]*', t)
assert ms
status='Status: **round 58 done — qwen4exp GDN single-token CPU reference `gdn_step`.** GdnWeights/GdnShape/GdnState + gdn_step: fused attn_qkv_gate [12288,2048] (qkv 8192 = q 2048/k 2048/v 4096, z 4096), fused ssm_beta_alpha [64,2048] (beta 0..31 -> sigmoid, alpha 32..63 -> softplus(alpha+dt)*a), conv1d [4,8192] hist3 + SiLU, per-head L2 norm 128, delta state [32][128][128] (hv%groups, decay exp(gate), delta=(v-row.k)*beta, row+=delta*k, out=row.q/sqrt(state)), gated RMSNorm with SIGMOID output gate (qwen4exp difference vs Qwen3.5 SiLU), ssm_out [2048,4096]. Hand test hidden2/groups1/rank2/state2/conv2: out [0.7070962,0.7070962] vs 1/sqrt2 (tol 1e-4), delta [1]/[7]=0.5*silu(1), conv history [0,1,0,1,1,0,0,1]. Workspace tests pass (engine 18, gguf 7, model 1, serve 4, tokenizer 1; qwen4exp 13 = 5 GPU + 8 CPU); q4 plan 912/912 roles, 0 missing; remaining QSA key-pool/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring. Round 57 QSA GPU score kernel `qsa_score` (4 heads x 128 dims vs CPU: 1.49e-7). Round 56 QSA scoring/selection CPU reference. Round 55 PLE GPU pipeline (`ple_gate`/`ple_norm_gated`/`ple_conv_add`; max hidden diff 2.74e-6, history 6.23e-6) + Q8_0 table gather `ple_embedding` + `q4 --ple-sample`. Round 54 PLE CPU reference. Round 53 mHC GPU pipeline (max diff 3.87e-7/2.38e-7). Round 52 extra IQ GPU GEMV `gemv_iq_extra`. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.63 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round58 inserted; sections:', t.count('### 2.62 Round 58'), t.count('### 2.63 New defaults'))
