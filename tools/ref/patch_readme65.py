p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–64 done (','rounds 1–65 done (',1)
old='Round 64 added the qwen4exp GDN GPU pipeline validation'
new="Round 65 final verification/status (`docs/STRETCH_STATUS.md`): dense p2 16-gen baseline gen 516.1 ms (31.0 t/s) vs MTP k15 382.3 ms (41.9 t/s) = 1.35×, 16/16 accepted, ids exact; qwen35moe p2 prompt 4132.8 ms (13.1 t/s), gen 918.4 ms (17.4 t/s, 57.4 ms/step), cache 98 slots/layer (4055.5 MiB), ids exact; MTP k4 8-gen ids exact (10/7 accepted); q4 plan 912/912 roles, 35560 MiB, PLE sample gathered; engine tests 22, gguf 7, model 1, serve 4, tokenizer 1. Status: MTP dense done with speedup, qwen35moe MTP done exact at parity; qwen4exp advanced beyond loader but forward engine open; qwen35moe cache+snapshot improved, grouped prefill/batched verify open. Round 64 added the qwen4exp GDN GPU pipeline validation"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
