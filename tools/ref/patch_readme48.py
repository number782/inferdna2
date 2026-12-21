p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–47 done (','rounds 1–48 done (',1)
old='Round 47 added dense qwen35 native MTP speculative drafting'
new="Round 48 added checkpointed verify rollback for dense qwen35 MTP/prompt-lookup spec: `q35_conv_ck`/`q35_delta_ck` save 16 per-token GDN state slots during the batched verify (delta checkpoints transposed in vec4 groups + `q35_delta_restore`, ~804 MiB lazy device memory; fallback to backup+replay if allocation fails); `set_pos` restores the accepted slot + pending hidden row with no replay. p2 54-token prompt + 32 gen: MTP k15 gen 970.7 ms (33.0 t/s) vs baseline 1085.1 ms (29.5 t/s) — 1.12x gen, 1.11x end-to-end (1985.5 vs 2202.5 ms), 35 drafted/29 accepted, r=10 rollback step 356.5 ms (was 625.6); p2 + 16 gen: gen 373.1 ms (42.9 t/s) vs 525.4 ms (30.5 t/s) — 1.41x; short-prompt MTP 779.4 ms (was 996.3, baseline 242.2; 6/16 accepted); default ctx 4096 works; ids exact. Round 47 added dense qwen35 native MTP speculative drafting"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
