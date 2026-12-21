p='README.md'
t=open(p,encoding='utf-8').read()
old='rounds 1–24 done (rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM; round 24 added opt-in speculative decoding v1 and Stage-0 spikes - see `docs/M6_RESULTS.md` §2.28/§3.5).**'
new='rounds 1–25 done (rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM; round 24 added opt-in speculative decoding v1 and Stage-0 spikes; round 25 added opt-in CPU-share of missed MoE experts for Q4_K/Q6_K layers: +1.46x on Qwen3-30B Q4_K_M decode - see `docs/M6_RESULTS.md` §2.29).**'
assert old in t
t=t.replace(old,new,1)
old2='''Speculative decoding (round 24; **default off**, greedy generation only):'''
new2='''CPU-share of missed MoE experts (round 25; **default off**, Q4_K/Q6_K layers
only): `--cpu-share <threads>` computes a capped share of missed experts on a
persistent CPU worker pool (AVX2/FMA Q4_K/Q6_K) while the GPU runs cached/uploaded
experts, avoiding their PCIe upload; CPU partials are added on the GPU. Default
policy takes one missed expert on layers with >=2 misses (`INF_CPU_SHARE_MIN` /
`INF_CPU_SHARE_MAX` override). Measured on Qwen3-30B-A3B-Q4_K_M (p2, ctx4096,
`--kv q8 --expert-cache-mib 3500`, 64-gen): 91.6 -> **62.7 ms/tok (1.46x)**,
uploaded bytes -22.5%, greedy ids identical (`--cpu-share 4`). All-miss CPU is
slower (CPU expert ~0.67 ms vs 0.42 ms upload); the default is deliberately
capped so CPU work hides under GPU time. Models whose expert tensors are not
Q4_K/Q6_K (e.g. Qwen3-30B IQ3_XXS, ERNIE IQ3_S/IQ4_XS) auto-disable with a log;
IQ CPU kernels are next. `INF_CPU_SHARE_DEBUG=1` prints per-token timing.

Speculative decoding (round 24; **default off**, greedy generation only):'''
assert old2 in t
t=t.replace(old2,new2,1)
old3='''CPU-share of missed
experts with a persistent multi-thread pool (round-24 Q4_K spike: 0.36-0.44x
upload time at 4-8 amortized threads; not wired yet).'''
new3='''CPU-share of missed
experts now implemented for Q4_K/Q6_K (round 25: +1.46x on Q4_K_M); IQ3_XXS/
IQ3_S/IQ4_XS CPU kernels + ERNIE CPU-share loop and lower pool dispatch
overhead are next.'''
assert old3 in t
t=t.replace(old3,new3,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README updated')
