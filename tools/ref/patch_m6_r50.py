import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.54 New defaults/flags' in t
t=t.replace('### 2.54 New defaults/flags','### 2.55 New defaults/flags',1)
add=open(r'tools\ref\round50_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.55 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  experts (resident 346 MiB variant OOM'd); dense MTP regression exact
  (p2 16-gen 365.8 ms/43.7 t/s, 16/16).
'''
new='''  experts (resident 346 MiB variant OOM'd); dense MTP regression exact
  (p2 16-gen 365.8 ms/43.7 t/s, 16/16).
- Round 50: qwen4exp foundation beyond the split loader: ModelConfig for
  qwen4exp from Gguf/GgufSet (`Qwen4Config`: mHC, PLE incl. U64 n-gram hash
  multipliers, QSA indexer, GDN geometry, recurrent/compress arrays);
  `inferdna2 q4` plan validates 912/912 required roles on the real 2-shard
  model (0 missing; 35560 MiB; BF16:78 F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9
  IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281;
  PLE table [128,160003584] Q8_0 20752.4 MiB). BF16 dequant/GEMV kernels
  (GPU unit test matches CPU) wired into dispatch; mHC mix/combine reference
  math + tests. No qwen4exp forward yet.
'''
assert old in t
t=t.replace(old,new,1)
m=re.search(r'Status: \*\*round 49 done[^\n]*', t)
assert m
status='Status: **round 50 done — qwen4exp foundation beyond the split loader: config/plan + BF16 compute + mHC reference.** `ModelConfig` qwen4exp from `Gguf`/`GgufSet` (`Qwen4Config`: mHC 4 streams/lr256, PLE layer [1]/ngram3x8/head_dim128/U64 multipliers, QSA indexer 4x128 top2048, GDN geometry, recurrent/compress arrays, nextn 1); `inferdna2 q4` validates all 912 required tensor roles (0 missing) on Qwen4-35B-A3B GSQ (35560 MiB; BF16:78 F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281; PLE table [128,160003584] Q8_0 20752.4 MiB shard2); BF16 dequant/GEMV shaders+kernels (GPU unit test vs CPU) wired into dispatch; mHC `mhc_mix`/`mhc_combine` reference + tests. Full qwen4exp forward still open (mHC/PLE/QSA/GDN/MoE/MTP kernels; IQ1_M/IQ2_XXS/IQ2_XS decoders). Round 49 qwen35moe native MTP (blk.40) with Q3_K MoE staging + sequential exact verify: baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; 16 drafted/13 accepted=81.2%, ids exact); default ctx16384 fits with staged experts. Round 48 dense checkpointed verify rollback: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense qwen35 MTP + prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token. Round 45 periodic snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.55 and §5**'
t=t[:m.start()]+status+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round50 inserted')
