p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 49:** qwen35moe native MTP'
new='''**Round 50:** qwen4exp foundation beyond the split loader. `ModelConfig`
supports qwen4exp from `Gguf`/`GgufSet` (`Qwen4Config`: mHC 4 streams/lr256, PLE
layer [1]/ngram 3x8/U64 hash multipliers, indexer 4x128/top 2048, GDN geometry,
recurrent/compress arrays); `inferdna2 q4` validates all 912 required tensor
roles (0 missing) on Qwen4-35B-A3B GSQ (35560 MiB; PLE table [128,160003584]
Q8_0 20752 MiB; quant histogram incl. BF16:78 F32:335 IQ1_M:2 IQ2_XS:9
IQ2_XXS:11 IQ3_S:66 Q8_0:281); BF16 dequant/GEMV kernels (GPU unit test vs
CPU) + dispatch wiring; mHC `mhc_mix`/`mhc_combine` reference math + tests. No
qwen4exp forward yet (mHC/PLE/QSA/GDN/MoE/MTP kernels remain).
**Round 49:** qwen35moe native MTP'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
