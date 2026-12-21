p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 55:** qwen4exp PLE GPU + table gather.'
new='''**Round 56:** qwen4exp QSA indexer/selection CPU reference. `qsa_indexer_scores`
(lightning indexer: (1/sqrt(dim)) * sum_h ReLU(q_h.k), mask -> -inf),
`qsa_select_cells` (top_k/kpool pools, live member cells, kpool-1 tail,
sentinel n_kv for padded/invisible/missing, dense mask). Key-pool state, GPU
sparse attention, GDN, grouped MoE, MTP still missing.
**Round 55:** qwen4exp PLE GPU + table gather.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
