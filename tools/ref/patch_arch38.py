p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 37:** speculative rejection sampling + adaptive draft length'
new='''**Round 38:** Session keeps two hybrid state snapshots (`prefill_snapshot` at
prompt.len() with logits; `end_snapshot` at generation end with logits). Reuse
tries end first then prefill against `lcp(kv_tokens, prompt)`; a full-prompt
match skips prefill entirely and uses stored logits; extended prompts restore
the end state and prefill only the suffix. Serve: identical 5-token requests
0 ms prefill (dense 158→0 ms, qwen35moe 829→0 ms), extended 13-token 12 cached
/ 1 new (34 ms dense, 69 ms moe); qwen35moe identical requests 31.4 t/s with
warm expert cache. Exact snapshot-position matches only; two snapshots/session
in host RAM.
**Round 37:** speculative rejection sampling + adaptive draft length'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
