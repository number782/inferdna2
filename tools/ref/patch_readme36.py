p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–35 done (','rounds 1–36 done (',1)
old='Round 35 added hybrid prompt-prefix reuse via full state snapshots (`Runner::snapshot_state/restore_state`, used KV + conv + delta state; Session restores when the snapshot position matches the reused prefix): serve test with 12 cached tokens → qwen35 prompt 34 ms (vs 158 ms for 5 new) and qwen35moe prompt 68 ms (vs 808 ms), identical greedy outputs; exact-position match only, no disk persistence; MTP/overlap still open.'
new='Round 35 added hybrid prompt-prefix reuse via full state snapshots (`Runner::snapshot_state/restore_state`, used KV + conv + delta state; Session restores when the snapshot position matches the reused prefix): serve test with 12 cached tokens → qwen35 prompt 34 ms (vs 158 ms for 5 new) and qwen35moe prompt 68 ms (vs 808 ms), identical greedy outputs; exact-position match only, no disk persistence. Round 36 raised the qwen35moe expert cache default to 4096 MiB (87 slots/layer, with allocation-halving fallback): p2 8-gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072), 16-gen 1324.9 ms / 12.1 tok/s, ids exact; and made the tokenizer rewrite `ident.startswith/endswith` generically so qwen35moe renders its real 192-token chat template (chat `hi` → "Hi. What do you need?"). MTP/overlap still open.'
assert old in t
t=t.replace(old,new,1)
old='''round 35 added exact-position state-snapshot prompt
reuse for qwen35/qwen35moe). Still open: MTP'''
new='''round 35 added exact-position state-snapshot prompt
reuse for qwen35/qwen35moe; round 36 raised the expert cache default to 4096 MiB
and enabled qwen35moe's real chat template). Still open: MTP'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
