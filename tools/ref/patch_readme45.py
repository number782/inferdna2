p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–44 done (','rounds 1–45 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 45 generalized hybrid prompt reuse: periodic prefix snapshots (`INF_SNAP_STRIDE` default 16 tokens, `INF_SNAP_KEEP` default 8, assistant headers prioritized) and restoring the greatest snapshot at or before the prompt LCP (prefill only the remaining tokens). Serve token-id branch prompts: dense 54-token A 0 cached/1862 ms → C (shares 48) 48 cached/6 new 193 ms → B (shares 40) 32 cached/14 new 438 ms; qwen35moe A 4916 ms → C 48 cached/6 new 275 ms → B 32 cached/14 new 524 ms; chat regression unchanged (cached 0/9/34, identical 62/0, turn4 58/28). `INF_SNAP_STRIDE=0` restores header-only behavior. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
