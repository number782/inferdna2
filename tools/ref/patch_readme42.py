p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–41 done (','rounds 1–42 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 42 hardened the qwen35moe expert cache cap: `INF_Q35MOE_CACHE_MB` above 4096 (or an allocation failure) now reduces in 256 MiB steps instead of halving, so 4352/4608/5120 MiB requests settle at the 4 GiB offset-cap maximum 4096 MiB (87 slots/layer) with a warning, keeping p2 8-gen at 18.6–18.7 tok/s instead of dropping to 15.5–16.2 tok/s at 2304/2560 MiB. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
