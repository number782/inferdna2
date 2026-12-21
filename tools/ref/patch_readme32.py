p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–31 done (','rounds 1–32 done (',1)
old='Round 31 added the qwen35 Vulkan hybrid engine (`Qwen35Engine`: Gated DeltaNet + full-attention, token-by-token, default; CPU fallback `INF_QWEN35_CPU=1`; MTP and qwen35moe still pending).'
new='Round 31 added the qwen35 Vulkan hybrid engine (`Qwen35Engine`: Gated DeltaNet + full-attention, token-by-token, default; CPU fallback `INF_QWEN35_CPU=1`; MTP still pending). Round 32 added the qwen35moe Vulkan engine (`Qwen35MoeEngine`: 40 main layers, 256 experts top-8 IQ2_S gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token, no expert cache/MTP yet; exact 16-gen and p2 vs llama; ~110–135 ms/token on 35B-A3B).'
assert old in t
t=t.replace(old,new,1)
old='''on Qwen3.5-4B, default; CPU fallback `INF_QWEN35_CPU=1`). Still open:
qwen35moe (IQ2_S MoE + shared expert), MTP head, grouped prefill / faster
qwen35 attention, `qwen4exp` +'''
new='''on Qwen3.5-4B, default; CPU fallback `INF_QWEN35_CPU=1`); round 32 added
qwen35moe main 40 layers (`Qwen35MoeEngine`, token-by-token, no expert
cache/overlap/MTP yet; exact 16-gen and p2 vs llama). Still open: MTP head/draft
(`blk.40`), qwen35moe expert cache + overlap + grouped prefill, grouped prefill
/ faster qwen35 attention, `qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
