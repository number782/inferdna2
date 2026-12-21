p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–54 done (','rounds 1–55 done (',1)
old='Round 54 added the qwen4exp PLE CPU reference'
new="Round 55 completed the qwen4exp PLE GPU path + real table gather: `ple_gate`, `ple_norm_gated` and `ple_conv_add` kernels (BF16 conv kern4/dilation3 with history, SiLU, residual), reusing `gemv_bf16` for key/value and `mhc_norm` for grouped norms; GPU test at real geometry (hc=4/hidden=2048/emb=2048/kern=4/ngram=3) matches the CPU `ple_layer` reference (max hidden diff 2.74e-6, history 6.23e-6). `ple_embedding` gathers real Q8_0 `per_layer_token_embd` rows (136 B/row; 20.75 GiB in shard 2), and `inferdna2 q4 <model> --ple-sample` hashes tokens [11751,13,198,32,13] with EOS 248044 into 16 rows/token, gathering 16 rows into 2048 f32. Engine tests 14; q4 plan 912/912 roles; QSA/GDN/grouped MoE/MTP + engine wiring remain. Measured qwen35moe p2 baseline for next round: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms (9.3 t/s); expert cache 4078.1 MiB, pos0 320/320 misses. Round 54 added the qwen4exp PLE CPU reference"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
