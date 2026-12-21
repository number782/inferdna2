p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–33 done (','rounds 1–34 done (',1)
old='Round 33 added a per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default 3072 → 65 slots/layer): 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7 tok/s, 1.57x), ~65% hit rate by token 19, ids unchanged; MTP/overlap still open.'
new='Round 33 added a per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default 3072 → 65 slots/layer): 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7 tok/s, 1.57x). Round 34 cut submits to one per layer (41 vs 81) and made cache init table-only (no 3 GiB zero-fill; whole 16-gen run 5.43 s): 16-gen 1328.0 ms (12.0 tok/s, 83.0 ms/tok, 1.63x vs no-cache); p2 prompt 4500.6 ms (1.67x), 8-gen 463.9 ms (17.2 tok/s, 1.89x); ids exact; MTP/overlap still open.'
assert old in t
t=t.replace(old,new,1)
old='''vs llama; round 33 added a per-layer LRU expert cache, default 3072 MiB, 1.57x
on 16-gen). Still open: MTP head/draft (`blk.40`), qwen35moe transfer overlap +
grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp` +'''
new='''vs llama; rounds 33–34 added a per-layer LRU expert cache, default 3072 MiB,
and a one-submit-per-layer pipeline: 16-gen 1328 ms / 12.0 tok/s, p2 gen
17.2 tok/s; exact ids). Still open: MTP head/draft (`blk.40`), qwen35moe
transfer overlap + grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
