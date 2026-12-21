p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.34 New defaults/flags' in t
t=t.replace('### 2.34 New defaults/flags','### 2.35 New defaults/flags',1)
add=open(r'tools\ref\round30_m6.md',encoding='utf-8').read().lstrip('\ufeff')
idx=t.index('### 2.35 New defaults/flags')
t=t[:idx]+add+t[idx:]
# fix round28 runtime claim
t=t.replace('~16 GiB RAM; ~6 s), then runs the full 32-layer forward on CPU (~0.4 s/token).','~16 GiB RAM; ~5 s), then runs the full 32-layer forward on CPU (~2.4 s/token: ~0.4 s lm-head logits + ~2 s forward; corrected in round 30).')
# new defaults flags bullets
old='''- Round 28: `inf-gguf` Q6_K dequant second-half scales fix + `qwen35_ref` CPU
  reference (`inf-cli` bin; exact 8-gen match vs llama on Qwen3.5-4B).'''
new='''- Round 28: `inf-gguf` Q6_K dequant second-half scales fix + `qwen35_ref` CPU
  reference (`inf-cli` bin; exact 8-gen match vs llama on Qwen3.5-4B).
- Round 29: rename `inf` → `inferdna2` (binary `inferdna2`, crates
  `inferdna2-*`, helper `inferdna2-qwen35-ref`; legacy `INF_*` env prefix).
- Round 30: qwen35 dense CPU fallback in `inferdna2-engine` (`Qwen35Cpu`,
  `Runner::Qwen35Cpu`, Session branch; `--spec` rejected; ~2.4 s/token).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 29 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 30 done — qwen35 dense CPU backend wired into inferdna2 (`run`/`chat`/`bench`/`serve`; ~2.4 s/token; exact llama ids); round 29 renamed to `inferdna2`; round 28 qwen35 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round30 inserted')
