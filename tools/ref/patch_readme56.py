p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–55 done (','rounds 1–56 done (',1)
old='Round 55 completed the qwen4exp PLE GPU path'
new="Round 56 added the qwen4exp QSA indexer/selection CPU reference: lightning-indexer scores (`qsa_indexer_scores`: (1/√dim)·Σ_h ReLU(q_h·k), masked → −inf) and top-k pool block + tail selection (`qsa_select_cells`: `top_k/kpool` pools by score, live member cells, kpool−1 tail, sentinel n_kv for padded/invisible/missing slots, dense n_kv mask), with hand tests. Engine tests 16; q4 plan unchanged (912/912 roles). Re-measured qwen35moe p2 baseline without debug flags: prompt 4140.6 ms (13.0 t/s), gen 954.5 ms (16.8 t/s, 59.7 ms/step), ids exact; cache requests >4096 MiB are clamped (4 GiB offset cap, 87 slots/layer). Remaining: QSA key-pool state/GPU sparse attention, GDN, grouped MoE, MTP, engine wiring; qwen35moe grouped prefill/batched verify. Round 55 completed the qwen4exp PLE GPU path"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
