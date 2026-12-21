p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 51:** qwen4exp IQ dequant primitives.'
new='''**Round 52:** qwen4exp extra IQ GPU GEMV. `extra_table_words()` packs
KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S grids (5666 u32); `gemv_iq_extra` (W,X,O,T;
wave32/row; ty 0/1/2) computes single-token GEMV for IQ2_XXS (66 B), IQ2_XS
(74 B), IQ1_M (56 B); GPU unit test vs CPU dequant+dot passes (3 rows x 3
types, in_dim 512, 1e-4). No qwen4exp forward yet; grouped MoE/mHC/PLE/QSA/
GDN/MTP remain.
**Round 51:** qwen4exp IQ dequant primitives.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
