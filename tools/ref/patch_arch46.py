p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 45:** periodic prefix snapshots'
new='''**Round 46:** batched dense qwen35 prefill. q35 GDN/attention shaders take a
trailing `count` and loop batch tokens in-workgroup (state/KV advance token by
token); `Batch` buffers + `forward_batch` batch all projections/FFN (GEMM),
RMSNorm/SiLU/add up to 16 tokens per submit, head for the last token only;
`INF_Q35_BATCH` (default 16, 0=token-by-token), chunks break at snapshot
positions. Dense p2 54-token prompt 1119.8 ms (48.2 t/s) vs 1828.7 ms (29.5 t/s)
token-by-token, identical ids/text; serve A/C/B prompt 1137/170/249 ms with
48/32 cached; qwen35moe count=1 parity exact.
**Round 45:** periodic prefix snapshots'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
