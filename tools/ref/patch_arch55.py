p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 54:** qwen4exp PLE CPU reference.'
new='''**Round 55:** qwen4exp PLE GPU + table gather. `ple_gate`, `ple_norm_gated`,
`ple_conv_add` + `gemv_bf16` key/value + `mhc_norm` grouped norms; GPU test at
real geometry vs CPU `ple_layer`: max hidden diff 2.74e-6, history 6.23e-6.
`ple_embedding` gathers real Q8_0 table rows (136 B/row, 20.75 GiB shard2);
`inferdna2 q4 --ple-sample` hashes/gathers sample tokens. Missing: QSA/GDN/
grouped MoE/MTP/engine wiring.
**Round 54:** qwen4exp PLE CPU reference.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
