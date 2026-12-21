p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 46:** batched dense qwen35 prefill.'
new='''**Round 47:** dense qwen35 native MTP (`--spec mtp`, greedy, `--spec-k` 1..=15,
snapshots disabled). `Mtp` (blk.32) owns a f32 KV cache + post-output-norm target
hidden `pending`/chain hidden and runs catch-up inside single/batched target
forwards; `forward_batch_logits` + `verify_drafts` compute all draft logits in
one batch; rollback (`set_pos`) restores GDN (conv/delta) and pending from
backups then replays the accepted prefix; Session drafts `[argmax(logits)]` +
MTP tokens and grows blocks to 15 on full acceptance. p2 16-gen gen 388.8 ms
(41.2 t/s) vs baseline 525.4 ms (30.5 t/s) with 16/16 accepted and exact ids;
p2 32-gen slower (1406.9 vs 1085.1 ms) due to r=10 replay (~250 ms); prompt
lookup also enabled on qwen35 via same verify path (exact, slower).
**Round 46:** batched dense qwen35 prefill.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
