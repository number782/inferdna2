p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–35 done (','rounds 1–36 done (',1)
old='MTP/overlap still open. M0 hardware spike'
new='MTP/overlap still open. Round 36 raised the qwen35moe expert cache default to 4096 MiB (87 slots/layer, allocation-halving fallback): p2 8-gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072), 16-gen 1324.9 ms / 12.1 tok/s, ids exact; and made the tokenizer rewrite `ident.startswith/endswith` generically so qwen35moe renders its real 192-token chat template (chat `hi` → "Hi. What do you need?"). M0 hardware spike'
assert old in t
t=t.replace(old,new,1)
old='round 35 added exact-position state-snapshot prompt reuse for qwen35/qwen35moe). Still open: MTP'
new='round 35 added exact-position state-snapshot prompt reuse for qwen35/qwen35moe; round 36 raised the expert cache default to 4096 MiB and enabled qwen35moe\'s real chat template). Still open: MTP'
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
