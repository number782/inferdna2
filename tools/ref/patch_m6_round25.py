p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
add=open(r'tools\ref\round25_m6.md',encoding='utf-8').read().lstrip('\ufeff')
marker='### 2.29 New defaults/flags'
assert marker in t
t=t.replace(marker,'### 2.30 New defaults/flags',1)
idx=t.index('### 2.30 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Rebuilt `inf` help / README accordingly.'''
new='''- Round 25 CPU-share: `--cpu-share <threads>` (0 = off, default off; Q4_K/Q6_K
  MoE layers only, e.g. `--cpu-share 4` on Qwen3-30B Q4_K_M; with 24 slots
  ~1.46x decode at 64-gen). `INF_CPU_SHARE_MIN` (default 2 misses in a layer to
  engage), `INF_CPU_SHARE_MAX` (default 1 expert/layer), `INF_CPU_SHARE_DEBUG`.
  Auto-disables when no layer has CPU-capable experts.
- `inf gguf <model> [--verbose]` now prints the full tensor list.
- Rebuilt `inf` help / README accordingly.'''
assert old in t
t=t.replace(old,new,1)
t=t.replace('Status: **round 24 done — speculative decoding v1 (prompt-lookup + dense draft; greedy-exact, measured slower) + Stage-0 spikes (CPU Q4_K GEMV, bench matrix/hygiene); see §2.28/§2.29/§5**','Status: **round 25 done — CPU-share of missed MoE experts (Q4_K/Q6_K; +1.46x on Qwen3-30B Q4_K_M decode); see §2.29/§2.30/§5**',1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('round25 inserted')
