p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–45 done (','rounds 1–46 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 46 added batched dense qwen35 prefill: qwen35 GDN/attention shaders take a `count` and loop batch tokens in-workgroup; new `Batch` buffers + `forward_batch` run batched projections/FFN GEMMs, RMSNorm, SiLU and residual adds for up to 16 tokens per submit (`INF_Q35_BATCH` default 16, 0 = token-by-token; chunks break at snapshot points). Dense p2 54-token prompt: prompt 1119.8 ms / 48.2 t/s vs 1828.7 ms / 29.5 t/s token-by-token, identical ids/text; 5-token ids exact; serve A(54) 1137 ms, C (48 shared) 48 cached/6 new 170 ms, B (32 shared) 32 cached/14 new 249 ms; qwen35moe count=1 parity exact; workspace tests pass. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
