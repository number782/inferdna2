p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–53 done (','rounds 1–54 done (',1)
old='Round 53 added the qwen4exp mHC GPU pipeline'
new="Round 54 added the qwen4exp PLE CPU reference: n-gram row hashing (`ple_rows`, u64 wrapping multiply/XOR, per-head vocab+offset; EOS-cut context rules in `ple_rows_for_tokens`) and the full PLE layer (`ple_layer`: key/value projections, grouped RMSNorm, signed-sqrt gate, gated value broadcast, kernel-4 dilation-3 depthwise causal conv with 9-token/channel history, SiLU, residual add). Hand-computed tests cover hash/modulo/EOS cases and a small PLE layer (incl. conv history); engine tests 13. q4 plan unchanged (912/912 roles); PLE GPU, QSA/GDN/grouped MoE/MTP still open; dense 8-gen ids unchanged. Round 53 added the qwen4exp mHC GPU pipeline"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
