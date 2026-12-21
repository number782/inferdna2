p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.36 New defaults/flags' in t
t=t.replace('### 2.36 New defaults/flags','### 2.37 New defaults/flags',1)
add=open(r'tools\ref\round32_m6.md',encoding='utf-8').read().lstrip('\ufeff')
assert add.endswith('\n\n')
idx=t.index('### 2.37 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 31: qwen35 Vulkan hybrid engine (`Qwen35Engine`, `Runner::Qwen35`,
  default for arch qwen35; `INF_QWEN35_CPU=1` fallback; token-by-token;
  ~30 ms/token on Qwen3.5-4B; MTP/qwen35moe pending).'''
new='''- Round 31: qwen35 Vulkan hybrid engine (`Qwen35Engine`, `Runner::Qwen35`,
  default for arch qwen35; `INF_QWEN35_CPU=1` fallback; token-by-token;
  ~30 ms/token on Qwen3.5-4B; MTP/qwen35moe pending).
- Round 32: qwen35moe Vulkan engine (`Qwen35MoeEngine`, `Runner::Qwen35Moe`,
  40 main layers incl. 30 GDN + 10 full attention, 256 experts top-8 IQ2_S
  gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token,
  no expert cache/MTP yet; ~110–135 ms/token on 35B-A3B; 16-gen exact vs llama).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 31 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 32 done — qwen35moe Vulkan engine (40 main layers: Gated DeltaNet + full attention, 256 experts top-8 IQ2_S/IQ3_XXS/IQ4_XS + gated shared Q6_K/Q8_0; exact 16-gen and p2 vs llama; ~110–135 ms/token, no MTP/expert cache yet); round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round32 inserted')
