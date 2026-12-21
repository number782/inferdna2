import re
p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.70 New defaults/flags' in t
t=t.replace('### 2.70 New defaults/flags','### 2.71 New defaults/flags',1)
add=open(r'tools\ref\round66_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.71 New defaults/flags')
t=t[:idx]+add+t[idx:]
m=re.search(r'  left\. Status: MTP dense done \(speedup\), qwen35moe MTP done \(parity\); qwen4exp\n  substantially advanced[^\n]*\n[^\n]*\n[^\n]*\n', t)
assert m, 'round65 bullet anchor'
# insert before '- Rebuilt' marker following round65 bullet
anchor='- Rebuilt `inferdna2` help / README accordingly.'
pos=t.index(anchor, t.index('Round 65: final verification'))
bullet='''- Round 66: qwen35moe chunked layer-major batched prefill (read speedup).
  `MoeBatch` (16 rows) + batched attention/GDN/router/shared-expert per layer;
  routed MoE per token with `MoeRowSets` byte-offset bindings and double-buffer
  async staging (`submit_async`/`wait_fence`); parallel `fill_staging` (4
  threads when >=3 misses); HOST_CACHED staging; batch path in prefill and
  prefill_with_snapshots (chunks end at snapshot points; token fallback for
  MTP-active and 1-token; `INF_Q35MOE_BATCH=0` disables); descriptor pool
  1024/4096. p2 16-gen default ctx: prompt 2857.7/2925.7/2877.6 ms
  (18.5-18.9 t/s) vs token 3994.6/3995.3 ms (13.5 t/s) = 1.38x, -27.8% read
  latency; decode unchanged 942.5-946.3 ms/16 (16.9-17.0 t/s, 58.9-59.1
  ms/step); vs llama same window read gap -66% -> -49%, write +187%;
  long 162-token prompt 6891 ms vs 9481 ms (1.38x); ids exact for p2, short,
  MTP k4 (10/7 and 14/14); snapshot points pos16/32/48 verified; workspace
  tests pass (engine 22, gguf 7, model 1, serve 4, tokenizer 1); dense ids
  unchanged; q4 plan 912/912.
'''
t=t[:pos]+bullet+t[pos:]
ms=re.search(r'Status: \*\*round 65 done[^\n]*', t)
assert ms
status='Status: **round 66 done — qwen35moe chunked layer-major batched prefill: prompt 3995 -> 2887 ms (1.38x, 18.7 t/s), read gap vs llama -66% -> -49%, write +187% unchanged.** MoeBatch (16 rows: bx/bxn, projections, router host read, shared-expert GEMMs+SiLU+per-row shexp_add); per layer one submit runs batched attention/GDN (q35 shaders count=m) + post-norm + router + batched shared expert for all m tokens; routed MoE per token via MoeRowSets (byte-offset bindings, no row copies) with double-buffered staging (submit_async token t, stage t+1 while GPU runs t, wait_fence); parallel fill_staging (4 threads when >=3 misses); HOST_CACHED staging; prefill/prefill_with_snapshots batch path (chunks end at snapshot points, snapshots pos16/32/48 verified; token fallback when mtp_active or 1 token); INF_Q35MOE_BATCH=0 disables; descriptor pool 1024 sets/4096 descriptors. Measurements default ctx p2 54-token 16-gen: batch prompt 2857.7/2925.7/2877.6 ms (18.9/18.5/18.8 t/s) vs token 3994.6/3995.3 ms (13.5 t/s) = 1.38x / -27.8% latency; decode unchanged 942.5-946.3 ms/16 (16.9-17.0 t/s, 58.9-59.1 ms/step); vs llama b13413 same window (read 1477-1484 ms = 36.4-36.6 t/s; write 169.8 ms/tok = 5.89 t/s): read -49% (was -66%), write +187%; long 162-token prompt batch 6891.3 ms (23.5 t/s) vs token 9480.7 ms (17.1 t/s) = 1.38x; ids exact p2/short/MTP k4 (10/7 accepted; p2 14/14). Workspace tests pass (engine 22, gguf 7, model 1, serve 4, tokenizer 1); dense 8-gen ids unchanged; q4 plan 912/912, 0 missing. Remaining read gap: routed MoE ~0.66 ms/layer/token (~1.4 s) + cold chunk-0 staging ~0.6 s; next grouped/batched routed-MoE IQ kernels, faster staging, batch prefill for MTP-active rails. Round 65 final verification/status (docs/STRETCH_STATUS.md). Round 64 GDN GPU pipeline validation (1.05e-9). Round 63 verify snapshot trimming (62.8 vs 85.9 MiB). Round 62 QSA attention CPU ref. Round 61 MoE CPU ref. Round 60 per-layer expert cache 98 slots/layer. Round 59 QSA key-pool CPU ref. Round 58 GDN CPU ref. Round 57 QSA GPU score. Round 56 QSA scoring/selection CPU. Round 55 PLE GPU+table gather. Round 54 PLE CPU ref. Round 53 mHC GPU. Round 52 extra IQ GPU GEMV. Round 51 IQ dequant bit-exact. Round 50 qwen4exp config/plan+BF16+mHC ref. Round 49 qwen35moe MTP + Q3_K kernels (parity; 13/16). Round 48 dense checkpointed verify: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), 32-gen 970.7/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense MTP+prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 token. Round 45 periodic snapshots+best LCP reuse. Prior: round 44 help; 43 boundary snapshots; 42 cache cap; 41 split GGUF; 40 fast snapshots; 39 chat reuse; 38 dual snapshots; 37 spec rejection+adaptive; 36 qwen35moe cache+chat template; 35 hybrid snapshot reuse; 34 one-submit; 33 LRU cache; 32 qwen35moe engine; 31 qwen35 engine; 30 qwen35 CPU backend; 29 rename; 28 CPU oracle; 27 IQ4_XS fix; 25 CPU-share. See §2.29–§2.71 and §5**'
t=t[:ms.start()]+status+t[ms.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round66 inserted')
