p=r'docs/QWEN4_ORACLE.md'
s=open(p,encoding='utf-8').read()
old='- CPU timing: 5-token prompt 28.0 s, 8 gen 39.0 s (4.87 s/step), load 2.4 s.'
new='- CPU timing (round 83): 5-token prompt 28.0 s, 8 gen 39.0 s (4.87 s/step), load 2.4 s.\n- CPU timing (round 84, parallel `INF_QWEN4_THREADS`): prompt 16.45 s, 8 gen 23.76 s (2.97 s/step), wall 43.5 s; logits/ids bit-identical.'
assert old in s
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
p=r'docs/QWEN4_BRINGUP_PLAN.md'
s=open(p,encoding='utf-8').read()
old='**Round 83 progress (CPU forward works):**'
assert old in s
new='''**Round 84 progress (CPU parallel):** `INF_QWEN4_THREADS` row-parallel
matvecs, parallel mHC/head, 8-thread routed experts; bit-identical; CLI
oracle prompt 16.45 s, gen 2.97 s/step (MoE 2.41 s dequant bound). Still
~8x/21x slower than llama `-t 16`; Vulkan `Qwen4Engine` is the next step.
**Round 83 progress (CPU forward works):**'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('oracle/plan updated')
