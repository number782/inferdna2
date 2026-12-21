p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–34 done (','rounds 1–35 done (',1)
old='Round 34 cut submits to one per layer (41 vs 81) and made cache init table-only (no 3 GiB zero-fill; whole 16-gen run 5.43 s): 16-gen 1328.0 ms (12.0 tok/s, 83.0 ms/tok, 1.63x vs no-cache); p2 prompt 4500.6 ms (1.67x), 8-gen 463.9 ms (17.2 tok/s, 1.89x); ids exact; MTP/overlap still open.'
new='Round 34 cut submits to one per layer (41 vs 81) and made cache init table-only (no 3 GiB zero-fill; whole 16-gen run 5.43 s): 16-gen 1328.0 ms (12.0 tok/s, 83.0 ms/tok, 1.63x vs no-cache); p2 prompt 4500.6 ms (1.67x), 8-gen 463.9 ms (17.2 tok/s, 1.89x); ids exact. Round 35 added hybrid prompt-prefix reuse via full state snapshots (`Runner::snapshot_state/restore_state`, just used KV + conv + delta state; Session restores when the snapshot position matches the reused prefix): serve test with 12 cached tokens → qwen35 prompt 34 ms (vs 158 ms for 5 new) and qwen35moe prompt 68 ms (vs 808 ms), identical greedy outputs; exact-position match only, no disk persistence; MTP/overlap still open.'
assert old in t
t=t.replace(old,new,1)
old='''transfer overlap + grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp` +'''
new='''transfer overlap + grouped prefill, grouped prefill / faster qwen35 attention,
`qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
# insert hybrid prompt reuse note in gap paragraph after qwen35moe phrase
old='''vs llama; round 33 added a per-layer LRU expert cache, default 3072 MiB,
and a one-submit-per-layer pipeline: 16-gen 1328 ms / 12.0 tok/s, p2 gen
17.2 tok/s; exact ids). Still open: MTP head/draft (`blk.40`), qwen35moe
transfer overlap + grouped prefill, grouped prefill / faster qwen35 attention,
`qwen4exp` +'''
new='''vs llama; rounds 33–34 added a per-layer LRU expert cache, default 3072 MiB,
and a one-submit-per-layer pipeline: 16-gen 1328 ms / 12.0 tok/s, p2 gen
17.2 tok/s; exact ids; round 35 added exact-position state-snapshot prompt
reuse for qwen35/qwen35moe). Still open: MTP head/draft (`blk.40`), qwen35moe
transfer overlap + grouped prefill, grouped prefill / faster qwen35 attention,
`qwen4exp` +'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
