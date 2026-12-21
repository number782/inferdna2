p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–51 done (','rounds 1–52 done (',1)
old='Round 51 added qwen4exp IQ dequant primitives'
new="Round 52 added qwen4exp extra IQ GPU GEMV: `extra_table_words()` packs the IQ2_XXS/IQ2_XS/IQ1_S(M) grids + sign/mask tables (5666 u32 words), and the new `gemv_iq_extra` kernel (W,X,O,T; one wave32 per row; ty 0/1/2) computes single-token GEMV for IQ2_XXS (66 B), IQ2_XS (74 B) and IQ1_M (56 B). GPU test compares 3 rows × 3 types (in_dim 512) against CPU dequant+dot and passes within 1e-4; workspace tests pass (engine 9, gguf 7, model 1, serve 4, tokenizer 1). q4 plan unchanged (912/912 roles); grouped MoE, mHC/PLE/QSA/GDN/MTP still open; dense 8-gen ids unchanged. Round 51 added qwen4exp IQ dequant primitives"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
