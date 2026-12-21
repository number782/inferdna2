import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.65 New defaults/flags' in t
t=t.replace('### 2.65 New defaults/flags','### 2.66 New defaults/flags',1)
add=open(r'tools\ref\round61_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.66 New defaults/flags')
t=t[:idx]+add+t[idx:]
m=re.search(r'  q4 plan 912/912, 0 missing; dense 8-gen ids unchanged\.\n', t)
assert m, 'round60 end anchor'
bullet='''- Round 61: qwen4exp MoE block CPU reference `moe_step` (MoeWeights/MoeShape):
  router logits, top-k desc (index tie) + softmax, routed experts
  down(SiLU(gate.x)*(up.x)) weighted, shared expert with scalar
  sigmoid(dot(x, shexp_gate_inp)). Hand test hidden2/ff2/shexp2/2 experts,
  x=[1,0]: n_used=1 -> [0.75*silu(1),0]; n_used=2 -> w0=e^2/(e^2+1) on expert0
  -> [w0*0.5*s+0.25*s,0]. Workspace tests pass (engine 20; qwen4exp 15 =
  5 GPU + 10 CPU); q4 plan 912/912, 0 missing; all qwen4exp layer types now
  have CPU refs; remaining QSA GPU selection/sparse attention, GDN GPU/engine,
  grouped MoE GPU, MTP, wiring.
'''
t=t[:m.end()]+bullet+t[m.end():]
ms=re.search(r'Status: \*\*round 60 done[^\n]*', t)
assert ms
status='Status: **round 61 done — qwen4exp MoE block CPU reference `moe_step`.** MoeWeights/MoeShape + moe_step: router logits `ffn_gate_inp.x`, top-n_used descending (index tie) + softmax, routed experts `down(SiLU(gate.x)*(up.x))` weighted, shared expert (`down_s(SiLU(gate_s.x)*(up_s.x))`) gated by `sigmoid(dot(x, ffn_gate_inp_shexp))`. Hand test hidden2/ff2/shexp2/2 experts, x=[1,0]: n_used=1 -> [0.75*silu(1),0]; n_used=2 -> w0=e^2/(e^2+1), expert1 zero -> [w0*0.5*s+0.25*s,0]. Workspace tests pass (engine 20, gguf 7, model 1, serve 4, tokenizer 1; qwen4exp 15 = 5 GPU + 10 CPU); q4 plan 912/912 roles, 0 missing; all qwen4exp layer types now have CPU refs (mHC, PLE, QSA, GDN, MoE); remaining QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE GPU, MTP, wiring. Round 60 qwen35moe per-layer expert-slot strides: 98 vs 87 slots/layer in 4055.5 MiB; p2 prompt 4076.3 ms (13.2 t/s) vs 4140.6, gen 945.7 ms (16.9 t/s, 59.1 ms/step) vs 954.5; ids exact; MTP k4 ids exact; 5-token base 8-gen prompt 884.8 ms/gen 655.4 ms. Round 59 QSA key-pool state + query/pool RoPE CPU reference. Round 58 GDN single-token CPU reference. Round 57 QSA GPU score kernel. Round 56 QSA scoring/selection CPU reference. Round 55 PLE GPU pipeline + Q8_0 table gather. Round 54 PLE CPU reference. Round 53 mHC GPU pipeline. Round 52 extra IQ GPU GEMV. Round 51 IQ CPU dequant bit-exact vs ggml. Round 50 qwen4exp config/plan + BF16 kernels + mHC reference. Round 49 qwen35moe MTP (blk.40) Q3_K staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 13/16 accepted). Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.66 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round61 inserted')
