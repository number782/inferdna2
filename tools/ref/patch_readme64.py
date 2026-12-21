p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–63 done (','rounds 1–64 done (',1)
old='Round 63 trimmed the qwen35moe MTP verify snapshot'
new="Round 64 added the qwen4exp GDN GPU pipeline validation: `q4_gnorm` (q35_gnorm with sigmoid output gate) + reused `q35_conv`/`q35_delta`/`gemv_f32` (fused qkv_gate and beta/alpha via binding offsets); a GPU test at hidden2/groups1/rank1/state128/conv2 matches the CPU `gdn_step` reference to 1.05e-9 (out), 0 (conv), 3.49e-10 (delta state). Engine tests 22 (qwen4exp 17). q4 plan unchanged (912/912 roles). Remaining: QSA GPU attention/selection, GDN engine wiring for real IQ4_XS/BF16 weights, grouped MoE GPU, MTP, engine wiring; qwen35moe grouped prefill/batched verify. Round 63 trimmed the qwen35moe MTP verify snapshot"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
