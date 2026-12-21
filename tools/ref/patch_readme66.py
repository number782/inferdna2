p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–65 done (','rounds 1–66 done (',1)
old='Round 65 final verification/status'
new="Round 66 added qwen35moe chunked layer-major batched prefill: `MoeBatch` (up to 16 rows) with batched attention/GDN/router and batched shared expert per layer, per-token routed MoE via per-row descriptor sets and double-buffered async staging (`submit_async`/`wait_fence`), parallel host staging, and batch paths in `prefill`/`prefill_with_snapshots` (chunk boundaries at snapshot points; token fallback for MTP-active/1-token; `INF_Q35MOE_BATCH=0` disables). p2 54-token prompt (default ctx, 16-gen): **2858–2926 ms (18.5–18.9 t/s) vs 3995 ms token (13.5 t/s) = 1.38×**, decode unchanged (~59 ms/step, 17 t/s); vs llama.cpp same window the read gap narrows from −66% to **−49%**, write stays **+187%**. Long 162-token prompt 6891 vs 9481 ms (1.38×); ids exact for p2/short/MTP k4; snapshots pos 16/32/48 verified. Engine tests 22, q4 plan 912/912; remaining read gap is routed-MoE per-token IQ kernels (~1.4 s) + cold chunk-0 staging (~0.6 s). Round 65 final verification/status"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
