p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–58 done (','rounds 1–59 done (',1)
old='Round 58 added the qwen4exp Gated DeltaNet single-token CPU reference'
new="Round 59 added the qwen4exp QSA key-pool state + query/pool RoPE CPU reference: `rope_partial` (partial NeoX on first 64 of 128 dims), `qsa_query_rows` (per-head RMSNorm + RoPE), and `QsaKeyPool` (raw keys per cell; completed kpool=4 blocks pooled as mean → RMSNorm → RoPE at first member position; `pool_cells`/`tail_cells` layout), with a hand-computed test; engine tests 19 (qwen4exp 14). q4 plan unchanged (912/912 roles). Remaining: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 58 added the qwen4exp Gated DeltaNet single-token CPU reference"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
