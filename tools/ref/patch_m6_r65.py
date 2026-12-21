import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.69 New defaults/flags' in t
t=t.replace('### 2.69 New defaults/flags','### 2.70 New defaults/flags',1)
add=open(r'tools\ref\round65_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.70 New defaults/flags')
t=t[:idx]+add+t[idx:]
anchor='''  grouped MoE GPU, MTP, wiring; dense 8-gen unchanged.
'''
assert anchor in t
bullet='''- Round 65: final verification/status (`docs/STRETCH_STATUS.md`): build clean;
  engine 22/gguf 7/model 1/serve 4/tokenizer 1; dense p2 16-gen baseline gen
  516.1 ms (31.0 t/s) vs MTP k15 382.3 ms (41.9 t/s) = 1.35x, 16/16 accepted,
  ids exact; qwen35moe p2 prompt 4132.8 ms (13.1 t/s), gen 918.4 ms
  (17.4 t/s, 57.4 ms/step), cache 98 slots/layer (4055.5 MiB), ids exact; MTP
  k4 8-gen ids exact (10/7 accepted); q4 plan 912/912 roles, 0 missing,
  35560 MiB, PLE sample gathered (min -0.988 max 1.086 l2 14.12); no processes
  left. Status: MTP dense done (speedup), qwen35moe MTP done (parity); qwen4exp
  substantially advanced (config/plan, BF16, IQ, mHC, PLE, QSA CPU+score GPU,
  GDN CPU+GPU step, MoE CPU) but forward engine still open; qwen35moe cache
  and verify snapshot improved; batched verify/grouped prefill open.
'''
t=t.replace(anchor, anchor+bullet,1)
ms=re.search(r'Status: \*\*round 64 done[^\n]*', t)
assert ms
status='Status: **round 65 done — final objective verification and status snapshot (docs/STRETCH_STATUS.md).** Build clean; tests engine 22 (qwen4exp 17 = 6 GPU + 11 CPU), gguf 7, model 1, serve 4, tokenizer 1. Dense p2 16-gen: baseline gen 516.1 ms (31.0 t/s) vs MTP k15 382.3 ms (41.9 t/s) = 1.35x, 16/16 accepted, ids exact. qwen35moe p2 16-gen: prompt 4132.8 ms (13.1 t/s), gen 918.4 ms (17.4 t/s, 57.4 ms/step), cache 98 slots/layer = 4055.5 MiB, ids exact; MTP k4 8-gen ids exact, 10/7 accepted. qwen4exp: 912/912 roles 0 missing, 35560 MiB, PLE sample gathers 16 rows -> 2048 f32. Status: MTP dense done with speedup; qwen35moe MTP done exact at parity; qwen4exp advanced beyond loader (config/plan, BF16, IQ1_M/IQ2_XXS/IQ2_XS dequant bit-exact + GPU GEMV, mHC GPU, PLE CPU/GPU/table gather, QSA scoring/pool/selection/attention CPU + qsa_score GPU, GDN CPU+GPU step, MoE CPU) — forward engine open (QSA GPU attention/selection, GDN real-weight wiring, grouped MoE GPU, MTP, wiring); qwen35moe cache (98 vs 87 slots/layer) and verify snapshot (-27% pos54, -52% pos1024) improved; grouped prefill/batched verify or 64-bit cache offsets open. No processes left running; tree/docs clean. Round 64 GDN GPU pipeline validation (1.05e-9). Round 63 verify snapshot trimming. Round 62 QSA attention CPU ref. Round 61 MoE CPU ref. Round 60 per-layer cache. Round 59 QSA key-pool CPU ref. Round 58 GDN CPU ref. Round 57 QSA GPU score. Round 56 QSA scoring/selection. Round 55 PLE GPU+table gather. Round 54 PLE CPU ref. Round 53 mHC GPU. Round 52 extra IQ GPU GEMV. Round 51 IQ dequant bit-exact. Round 50 qwen4exp config/plan+BF16+mHC ref. Round 49 qwen35moe MTP + Q3_K kernels. Round 48 dense checkpoints; round 47 dense MTP; round 46 batched dense prefill; round 45 snapshots; round 44 help; 43 boundary snapshot; 42 cache cap; 41 split GGUF; 40 fast snapshots; 39 chat reuse; 38 dual snapshots; 37 spec rejection+adaptive; 36 qwen35moe cache+chat template; 35 hybrid snapshot reuse; 34 qwen35moe one-submit; 33 LRU cache; 32 qwen35moe engine; 31 qwen35 engine; 30 qwen35 CPU backend; 29 rename; 28 CPU oracle; 27 IQ4_XS fix; 25 CPU-share. See §2.29–§2.70 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round65 inserted')
