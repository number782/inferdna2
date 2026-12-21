p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 30:** qwen35 dense has a CPU fallback backend'
new='''**Round 31:** qwen35 dense now has a Vulkan hybrid engine (`Qwen35Engine`):
new q35_qprep/kprep/vstore/attn/conv/delta/gnorm shaders; Gated DeltaNet layers
(conv state 32x8192x3, delta state 32x32x128x128) + full attention every 4th
layer (joint Q+gate per head, q/k RMSNorm 256, partial NEOX RoPE 64 dims, GQA
16/4x256, two-pass f32-KV decode attention, sigmoid gate); other projections/
FFN reuse generic gemv/rmsnorm/silu/add kernels. Token-by-token only (prompt
tokens run through decode step); no MTP/qwen35moe yet; f32 KV cache; prefix
reuse disabled; `--spec` rejected. Default for arch qwen35 (CPU fallback via
`INF_QWEN35_CPU=1`). Qwen3.5-4B ~30 ms/token; exact 8-gen ids vs llama/CPU.
**Round 30:** qwen35 dense has a CPU fallback backend'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
