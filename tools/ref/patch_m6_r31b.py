p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
# remove accidental stray quote line from round-30 insertion
t=t.replace("\n'''\n### 2.35 New defaults/flags", "\n### 2.36 New defaults/flags")
assert '### 2.36 New defaults/flags' in t
assert '### 2.35 New defaults/flags' not in t
add=open(r'tools\ref\round31_m6.md',encoding='utf-8').read().lstrip('\ufeff')
if not add.endswith('\n\n'):
    add=add.rstrip('\n')+'\n\n'
idx=t.index('### 2.36 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 30: qwen35 dense CPU fallback in `inferdna2-engine` (`Qwen35Cpu`,
  `Runner::Qwen35Cpu`, Session branch; `--spec` rejected; ~2.4 s/token).'''
new='''- Round 30: qwen35 dense CPU fallback in `inferdna2-engine` (`Qwen35Cpu`,
  `Runner::Qwen35Cpu`, Session branch; `--spec` rejected; ~2.4 s/token).
- Round 31: qwen35 Vulkan hybrid engine (`Qwen35Engine`, `Runner::Qwen35`,
  default for arch qwen35; `INF_QWEN35_CPU=1` fallback; token-by-token;
  ~30 ms/token on Qwen3.5-4B; MTP/qwen35moe pending).'''
assert old in t
t=t.replace(old,new,1)
t=t.replace('- Rebuilt `inf` help / README accordingly.','- Rebuilt `inferdna2` help / README accordingly.')
import re
m=re.search(r'Status: \*\*round 30 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 31 done — qwen35 Vulkan hybrid engine (Gated DeltaNet + full attention, token-by-token; ~30 ms/token on Qwen3.5-4B, exact 8-gen ids vs llama and CPU); round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round31 inserted, stray fixed')
