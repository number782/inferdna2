p='README.md'
t=open(p,encoding='utf-8').read()
old='''implemented. Still open: `qwen35moe` (hybrid SSM/attention, 256 experts, MTP),
Qwen4 split shards and Muse-Glimmer; other IQ recipes (IQ2_XXS/IQ1_S/Q3_K/IQ3_M);'''
new='''implemented. Still open: `qwen35`/`qwen35moe` (Gated DeltaNet + full attention
every 4th layer, 256 experts, MTP; round 26 added `qwen35`/`qwen4` pre-tokenizer
support matching llama-tokenize and scoped the tensor layouts — the hybrid
engine, IQ2_S MoE and MTP head are pending), `qwen4exp` + split shards (hyper-
connections, attention indexer, PLE, IQ1_M/IQ2_XXS/etc; scoped only) and
Muse-Glimmer; other IQ recipes (Q3_K/IQ3_M);'''
assert old in t
t=t.replace(old,new,1)
old2='''experts now implemented for Q4_K/Q6_K (round 25: +1.46x on Q4_K_M); IQ3_XXS/
IQ3_S/IQ4_XS CPU kernels + ERNIE CPU-share loop and lower pool dispatch
overhead are next.'''
new2='''experts now implemented for Q4_K/Q6_K (round 25: +1.46x on Q4_K_M); IQ3_XXS/
IQ3_S/IQ4_XS scalar CPU kernels were validated per type in round 26, but ERNIE
CPU-share stays disabled (~12 ms/expert scalar vs 0.76 ms upload) and the GPU
`moe_down_accum_iq` IQ4_XS scales_l indexing needs a llama token-identical check.
Lower pool dispatch overhead and AVX2 IQ kernels remain open.'''
assert old2 in t
t=t.replace(old2,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README gaps updated')
