p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 60:** qwen35moe per-layer expert-slot strides.'
new='''**Round 61:** qwen4exp MoE block CPU reference. `moe_step` (router top-k
softmax, routed experts, shared expert with sigmoid gate); hand tests pass.
All layer types now have CPU references; no forward engine yet.
**Round 60:** qwen35moe per-layer expert-slot strides.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
