p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–48 done (','rounds 1–49 done (',1)
old='Round 48 added checkpointed verify rollback'
new="Round 49 added native MTP drafting for qwen35moe (`--spec mtp`): new Q3_K MoE kernels (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`), `MtpMoe` block (`blk.40`: Q8_0 attention/shared experts, F32 router, Q3_K routed experts staged per draft ~10.8 MiB, own f32 KV, post-output-norm target hidden pending/chain), MTP catch-up hooks in target decode, and sequential exact verify (target snapshot + pending rollback, accepted-prefix replay). 5-token prompt + 16 gen: baseline gen 1754.0 ms (9.1 t/s) vs MTP k4 1815.7 ms (8.8 t/s) — parity because verify is token-by-token; drafted 16/accepted 13 (81.2%), ids exact. Default ctx 16384 fits thanks staging (resident 346 MiB version OOM'd); dense MTP regression exact (p2 16-gen 365.8 ms, 43.7 t/s, 16/16). Round 48 added checkpointed verify rollback"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
