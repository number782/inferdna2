p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.53 New defaults/flags' in t
t=t.replace('### 2.53 New defaults/flags','### 2.54 New defaults/flags',1)
add=open(r'tools\ref\round49_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.54 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''  lookup ngram1 990.2 ms; default ctx4096 works; ids exact everywhere; workspace tests
  pass.'''
new='''  lookup ngram1 990.2 ms; default ctx4096 works; ids exact everywhere; workspace tests
  pass.
- Round 49: qwen35moe native MTP (`blk.40`): Q3_K MoE kernels
  (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`), MtpMoe block (Q8_0
  attn/shared, F32 router, Q3_K experts staged per draft ~10.8 MiB, own f32
  KV, post-output-norm pending/chain hidden), target MTP catch-up/pending hooks,
  sequential exact verify with snapshot+pending rollback and accepted-prefix
  replay; `--spec mtp` enabled for qwen35moe. Prompt 5 tok, 16 gen: baseline
  gen 1754.0 ms (9.1 t/s) vs MTP k4 1815.7 ms (8.8 t/s; 16 drafted/13 accepted
  =81.2%, ids exact); default ctx16384 4-gen works with staged experts
  (resident 346 MiB OOM'd); dense MTP regression exact (365.8 ms/43.7 t/s).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 48 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 49 done — qwen35moe native MTP (blk.40) with Q3_K MoE staging + sequential exact verify.** New Q3_K MoE kernels (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`); `MtpMoe` block (Q8_0 attn/shared, F32 router, Q3_K experts staged per draft ~10.8 MiB, own f32 KV, post-output-norm pending/chain hidden); MTP catch-up/pending hooks in target `forward_token`; sequential exact `verify_drafts` (snapshot target state + pending) and `set_pos` rollback (restore snapshot+pending, replay accepted prefix); `--spec mtp` allowed on qwen35moe (other spec modes rejected). qwen35moe 16-gen (5-token prompt, warm): baseline gen 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity; drafted 16/accepted 13 = 81.2%, ids exact; draft ~25-30 ms/block, verify sequential); default ctx16384 fits with staged experts (resident 346 MiB variant OOM); dense MTP regression exact (p2 16-gen 365.8 ms/43.7 t/s, 16/16). Round 48 checkpointed verify rollback: dense p2 16-gen MTP k15 gen 373.1 ms/42.9 t/s vs baseline 525.4/30.5 (1.41x), p2 32-gen 970.7 ms/33.0 vs 1085.1/29.5 (1.12x, 1.11x e2e; r=10 rollback 356.5 ms, no replay), ~804 MiB lazy GDN checkpoints. Round 47 dense qwen35 native MTP + prompt spec on qwen35. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 ms token; serve branch A 1137, C 170, B 249 ms; qwen35moe count=1 parity exact. Round 45 periodic prefix snapshots + best `<= LCP` reuse. Prior: round 44 help refresh; round 43 boundary snapshot retention; round 42 cache cap resilience; round 41 split-GGUF `GgufSet`; round 40 fast hybrid snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29–§2.54 and §5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round49 inserted')
