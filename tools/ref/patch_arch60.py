p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 59:** qwen4exp QSA key-pool state CPU reference.'
new='''**Round 60:** qwen35moe per-layer expert-slot strides. `layer_stride[l]` /
`layer_base[l]` replace one uniform stride; 98 slots/layer in 4055.5 MiB (was
87 in 4078.1); staged experts addressed by absolute byte offsets; p2 4076.3 ms
prompt / 945.7 ms gen (ids exact).
**Round 59:** qwen4exp QSA key-pool state CPU reference.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
