p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 48:** checkpointed verify rollback.'
new='''**Round 49:** qwen35moe native MTP (`--spec mtp`, `blk.40`): new Q3_K MoE
kernels (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`); `MtpMoe` (Q8_0
attn/shared expert, F32 router/norms, Q3_K routed experts staged top-8 per
draft ~10.8 MiB, own f32 KV, post-output-norm pending/chain hidden); MTP
catch-up in target `forward_token`; sequential exact verify with target
snapshot+pending rollback and accepted-prefix replay (snapshots disabled when
active). qwen35moe 5-tok prompt + 16 gen: baseline gen 1754.0 ms (9.1 t/s) vs
MTP k4 1815.7 ms (8.8 t/s; 16 drafted/13 accepted = 81.2%, exact ids) — parity
because verify is token-by-token; default ctx16384 fits with staged experts;
dense MTP regression exact (365.8 ms/43.7 t/s).
**Round 48:** checkpointed verify rollback.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
