p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 36:** qwen35moe expert cache default raised to 4096 MiB'
new='''**Round 37:** speculative rejection sampling + adaptive draft length:
sampling.rs now exposes `build_dist/prob_of/residual_dist` and
`Sampler::{sample_dist, next_uniform}`; Session allows non-greedy `--spec draft`
(draft filtered distribution p_i; target q_i from logits before draft i; accept
min(1,q/p); residual max(0,q-p) replacement on rejection; target bonus when all
accepted) while `--spec prompt` stays greedy-only (non-greedy falls back to the
baseline loop identically). `spec_k_cur` adapts draft length (start `--spec-k`,
+1 up to 8 on full acceptance, max(1,r) on rejection; `INF_SPEC_DEBUG` k_next).
Greedy draft output remains argmax-exact; 30B+0.6B non-greedy exercised the
residual path. Spec still opt-in/slower.
**Round 36:** qwen35moe expert cache default raised to 4096 MiB'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
