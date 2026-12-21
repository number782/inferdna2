p='README.md'
t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–26 done (','rounds 1–27 done (',1)
old='round 26 added qwen35/qwen4 tokenizer support, IQ CPU-kernel validation/diagnosis and qwen35moe/qwen4exp architecture scoping - see `docs/M6_RESULTS.md` §2.29/§2.30).**'
new='round 26 added qwen35/qwen4 tokenizer support, IQ CPU-kernel validation/diagnosis and qwen35moe/qwen4exp architecture scoping; round 27 fixed the IQ4_XS `scales_l` indexing bug in both GPU kernels (`gemm_iq4xs_n64`, `moe_down_accum_iq`) - ERNIE p2 16-gen now matches llama exactly - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31).**'
assert old in t
t=t.replace(old,new,1)
old='''experts now implemented for Q4_K/Q6_K (round 25: +1.46x on Q4_K_M); IQ3_XXS/
IQ3_S/IQ4_XS scalar CPU kernels were validated per type in round 26, but ERNIE
CPU-share stays disabled (~12 ms/expert scalar vs 0.76 ms upload) and the GPU
`moe_down_accum_iq` IQ4_XS scales_l indexing needs a llama token-identical check.
Lower pool dispatch overhead and AVX2 IQ kernels remain open.'''
new='''experts now implemented for Q4_K/Q6_K (round 25: +1.46x on Q4_K_M); IQ3_XXS/
IQ3_S/IQ4_XS scalar CPU kernels were validated per type in round 26, and round 27
fixed the IQ4_XS `scales_l` indexing bug in both GPU kernels (ERNIE p2 16-gen
now matches llama exactly; numeric/code prompts match). ERNIE CPU-share stays
disabled (~12 ms/expert scalar vs 0.76 ms upload). Lower pool dispatch overhead
and AVX2 IQ kernels remain open.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
p=r'docs\ARCHITECTURE.md'
t=open(p,encoding='utf-8').read()
old='''**Round 26:** `tokenizer.ggml.pre=qwen35|qwen4` uses the Qwen35 pre-tokenizer'''
new='''**Round 27:** IQ4_XS `scales_l` is 4 bytes (2 x 4-bit scales/byte); the GPU
decode down kernel (`moe_down_accum_iq`) and grouped prefill kernel
(`gemm_iq4xs_n64`) had read it as one word and shifted by `4*(ib&1)`, using only
byte 0 for all 8 subblocks. Both now use per-byte `scales_l[ib/2]`, matching
`gemv_iq`, ggml and the CPU kernel; ERNIE p2 raw 16-gen now matches llama
exactly (previously diverged at token 3), numeric/code prompts match too.
**Round 26:** `tokenizer.ggml.pre=qwen35|qwen4` uses the Qwen35 pre-tokenizer'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme/arch updated')
