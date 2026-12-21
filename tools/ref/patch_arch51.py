p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 50:** qwen4exp foundation beyond the split loader.'
new='''**Round 51:** qwen4exp IQ dequant primitives. Grid tables `IQ2XXS_GRID[256]`,
`IQ2XS_GRID[512]`, `IQ1S_GRID[2048]`, `KMASK_IQ2XS` from ggml-common.h
(`KSIGNS_IQ2XS` verified equal); CPU `dequantize_row` for IQ2_XXS (66 B),
IQ2_XS (74 B), IQ1_M (56 B); golden tests against ggml `dequantize_row_iq*`
are bit-exact (max diff 0.0, 256/256 values). GPU decode kernels for these
types still missing; qwen4exp forward still open.
**Round 50:** qwen4exp foundation beyond the split loader.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
