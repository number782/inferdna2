p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 47:** dense qwen35 native MTP'
new='''**Round 48:** checkpointed verify rollback. `q35_conv_ck`/`q35_delta_ck` save
16 per-token GDN state slots inside the batched verify (delta transposed vec4
checkpoint groups; `q35_delta_restore` transposes back on rollback; ~804 MiB
lazy VRAM, fallback to replay if alloc fails); `set_pos` restores slot `keep` +
pending hidden row without replay. p2 16-gen MTP gen 373.1 ms (42.9 t/s) vs
baseline 525.4 ms (30.5 t/s) = 1.41x; p2 32-gen gen 970.7 ms (33.0 t/s) vs
1085.1 ms (29.5 t/s) = 1.12x (r=10 rollback step 356.5 ms, no replay); short
8-gen 779.4 ms (was 996.3; baseline 242.2); exact ids.
**Round 47:** dense qwen35 native MTP'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
