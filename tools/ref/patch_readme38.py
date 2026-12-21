p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–37 done (','rounds 1–38 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 38 extended hybrid prompt reuse to identical prompts and prefixes via dual snapshots (post-prefill snapshot with logits + end-of-generation snapshot with logits): identical prompts are fully cached (0 ms prefill, stored logits), extended chat prompts restore the end snapshot and prefill only the suffix. Serve: dense qwen35 identical 5-token prompt 5 cached / 0 new / 0 ms (was 158 ms); extended 12 cached / 1 new / 34 ms; qwen35moe identical 5 cached / 0 new / 0 ms (was 829 ms), extended 12 cached / 1 new / 69 ms, and identical requests generate at 31.4 tok/s with a warm expert cache; outputs identical. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
old='round 35 added exact-position state-snapshot prompt reuse for qwen35/qwen35moe; round 36 raised the expert cache default to 4096 MiB and enabled qwen35moe\'s real chat template). Still open: MTP'
new='round 35 added exact-position state-snapshot prompt reuse for qwen35/qwen35moe; round 36 raised the expert cache default to 4096 MiB and enabled qwen35moe\'s real chat template; round 38 added dual prefill/end snapshots so identical prompts skip prefill and extended prompts reuse the end state). Still open: MTP'
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
