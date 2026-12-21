p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–50 done (','rounds 1–51 done (',1)
old='Round 50 advanced qwen4exp beyond the split loader'
new="Round 51 added qwen4exp IQ dequant primitives: grid tables (IQ2XXS_GRID[256], IQ2XS_GRID[512], IQ1S_GRID[2048], KMASK_IQ2XS) and CPU `dequantize_row` for IQ2_XXS (66 B), IQ2_XS (74 B) and IQ1_M (56 B), validated bit-exact (max diff 0.0, all 256 values) against ggml `dequantize_row_iq*` via golden tests. `inferdna2 q4` plan unchanged (912/912 roles, 0 missing); GPU decode kernels for these IQ types; no qwen4exp forward yet. Round 50 advanced qwen4exp beyond the split loader"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
