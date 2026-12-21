p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–46 done (','rounds 1–47 done (',1)
old='Round 46 added batched dense qwen35 prefill:'
new="Round 47 added dense qwen35 native MTP speculative drafting (`--spec mtp`, greedy only, `--spec-k` up to 15, snapshots disabled): `blk.32` MTP block with its own f32 KV cache, post-output-norm target-hidden pending/chain state and catch-up in batched/single forwards; batched all-logits head and `verify_drafts` with GDN/pending backup + accepted-prefix replay on rollback. p2 54-token prompt + 16 gen: gen 388.8 ms (41.2 t/s) vs baseline 525.4 ms (30.5 t/s) — 1.35x, 16/16 drafts accepted, ids exact; p2 32-gen MTP is slower (1406.9 vs 1085.1 ms) because an r=10 rejection costs a ~250 ms replay; short-prompt MTP (6/16 accepted) is much slower. `--spec prompt` on dense qwen35 now works via the same verify path (ngram3 14/14, 635.9 ms; ngram1 12/16, 1009.9 ms; ids exact, slower than baseline). Serve MTP 2 requests: gen 395/386 ms, snapshots disabled (0 cached). qwen35moe speculation still rejected; workspace tests pass (serve 4). Round 46 added batched dense qwen35 prefill:"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
