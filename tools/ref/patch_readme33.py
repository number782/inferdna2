p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–32 done (','rounds 1–33 done (',1)
old='Round 32 added the qwen35moe Vulkan engine (`Qwen35MoeEngine`: 40 main layers, 256 experts top-8 IQ2_S gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token, no expert cache/MTP yet; exact 16-gen and p2 vs llama; ~110–135 ms/token on 35B-A3B).'
new='Round 32 added the qwen35moe Vulkan engine (`Qwen35MoeEngine`: 40 main layers, 256 experts top-8 IQ2_S gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token; exact 16-gen and p2 vs llama). Round 33 added a per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default 3072 → 65 slots/layer): 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7 tok/s, 1.57x), ~65% hit rate by token 19, ids unchanged; MTP/overlap still open.'
assert old in t
t=t.replace(old,new,1)
old='''qwen35moe main 40 layers (`Qwen35MoeEngine`, token-by-token, no expert
cache/overlap/MTP yet; exact 16-gen and p2 vs llama). Still open: MTP head/draft
(`blk.40`), qwen35moe expert cache + overlap + grouped prefill, grouped prefill
/ faster qwen35 attention, `qwen4exp` +'''
new='''qwen35moe main 40 layers (`Qwen35MoeEngine`, token-by-token; exact 16-gen and p2
vs llama; round 33 added a per-layer LRU expert cache, default 3072 MiB, 1.57x
on 16-gen). Still open: MTP head/draft (`blk.40`), qwen35moe transfer overlap +
grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
