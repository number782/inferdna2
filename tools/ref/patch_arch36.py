p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 35:** hybrid prompt-prefix reuse via full state snapshots'
new='''**Round 36:** qwen35moe expert cache default raised to 4096 MiB (87
slots/layer = 4078.1 MiB) with allocation-halving fallback (cache_mb/=2 and
recompute cap/bytes/tab_word/expert_total on alloc failure, down to 8 slots;
>4 GiB total-offset targets also halved). p2 8-gen 426.2 ms / 18.8 tok/s (vs
463.9 ms at 3072); 16-gen 1324.9 ms / 12.1 tok/s; ids exact. Tokenizer
`rewrite_py_str_methods` generically rewrites `ident.startswith/endswith` to the
minijinja helpers, so qwen35moe's template renders natively (192-token prompt
for `hi` incl. built-in system prompt; output "Hi. What do you need?"), while
the ChatML fallback remains for unsupported chained string methods.
**Round 35:** hybrid prompt-prefix reuse via full state snapshots'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
