p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–56 done (','rounds 1–57 done (',1)
old='Round 56 added the qwen4exp QSA indexer/selection CPU reference'
new="Round 57 added the qwen4exp QSA lightning-indexer GPU score kernel: `qsa_score` (Q,K,MASK,O; one wave32 per key; per-head subgroup dot → ReLU sum → ×1/√idx_dim + mask); GPU test at real indexer geometry (4 heads × 128 dims, 8 keys, 3 masked) matches `qsa_indexer_scores` to 1.49e-7, masked keys −inf. Engine tests 17 (qwen4exp 12); q4 plan unchanged (912/912 roles). Still open: QSA top-k/selection GPU, key-pool state, sparse attention, GDN, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 56 added the qwen4exp QSA indexer/selection CPU reference"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
