p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 56:** qwen4exp QSA indexer/selection CPU reference.'
new='''**Round 57:** qwen4exp QSA GPU score kernel. `qsa_score` (Q,K,MASK,O; wave32
per key; per-head subgroup dot, ReLU sum, ×1/√idx_dim + mask) matches
`qsa_indexer_scores` to 1.49e-7 at 4 heads × 128 dims. Missing: top-k/selection
GPU, key-pool state, sparse attention, GDN, grouped MoE, MTP, wiring.
**Round 56:** qwen4exp QSA indexer/selection CPU reference.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
