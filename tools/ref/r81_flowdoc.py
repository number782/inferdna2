p=r'docs/ENGINE_FLOW.md'
s=open(p,encoding='utf-8').read()
s=s.replace('## 4b. Example: muse-glimmer (rounds 70-80, CPU backend)','## 4b. Example: muse-glimmer (rounds 70-81, CPU backend)',1)
old='''  optional levers: fusion polish (wq+wgate/ffn gate+up, SiLU in epilogue),
  DFlash reuse/adaptive-k/compressed weights, pool error as Session Err,
  semantic long-context run, Vulkan Muse path.'''
assert old in s
new='''  Round 81: Muse block-major `q1b[b][t][256]` cut p2 prompt to 3.42 s vs
  same-window llama 4.09 s (1.19x faster; short 1.18 vs 1.69); DFlash gen
  2.03 s, prompt-lookup 2.35 s; base greedy decode remains slower (~430 vs
  ~340 ms/step). qwen35moe grouped MoE fixed/default-on: p2 prompt 1.92-1.97 s
  vs llama 2.07 s (1.05x), gen 0.66 vs 2.63 s (4.0x), total 1.79x; ids exact.
  Qwen3-30B-A3B 5.6x prompt / 5.2x decode vs llama. Qwen4-35B-A3B has no
  forward engine yet (`docs/QWEN4_BRINGUP_PLAN.md`). Optional levers: fusion
  polish, DFlash reuse/adaptive-k/compressed weights, pool error as Session
  Err, semantic long-context run, Vulkan Muse; Qwen4 bring-up 4-7 rounds.'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s); print('flow updated')
