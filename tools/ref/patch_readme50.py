p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–49 done (','rounds 1–50 done (',1)
old='Round 49 added native MTP drafting for qwen35moe'
new="Round 50 advanced qwen4exp beyond the split loader: `ModelConfig` for qwen4exp (from `Gguf`/`GgufSet`; `Qwen4Config` with mHC, PLE incl. U64 n-gram multipliers, QSA indexer, GDN geometry, recurrent/compress arrays), a new `inferdna2 q4 <model>` plan command that validates 912/912 required tensor roles on the real 2-shard Qwen4-35B-A3B (0 missing) and reports quant/op gaps, BF16 row-dequant + GEMV GPU kernels (unit test matches CPU), and mHC `mhc_mix`/`mhc_combine` reference math with tests. Full qwen4exp forward (mHC/PLE/QSA/GDN/MoE/MTP kernels) is next; dense 8-gen and dense MTP p2 16-gen regressions exact (366.9 ms, 43.6 t/s). Round 49 added native MTP drafting for qwen35moe"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
