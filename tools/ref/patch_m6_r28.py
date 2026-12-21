p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.32 New defaults/flags' in t
t=t.replace('### 2.32 New defaults/flags','### 2.33 New defaults/flags',1)
add=open(r'tools\ref\round28_m6.md',encoding='utf-8').read().lstrip('\ufeff')
idx=t.index('### 2.33 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 26: `tokenizer.ggml.pre = qwen35|qwen4` support (QWEN35 pre-tokenizer,
  ids match llama-tokenize); `inf gguf` byte sizes for IQ2_XXS/IQ2_XS/IQ1_S/
  IQ1_M; `INF_CPU_SHARE_TYPES` diagnostic override for IQ CPU-kernel validation
  (default CPU-share still Q4_K/Q6_K only).'''
new='''- Round 26: `tokenizer.ggml.pre = qwen35|qwen4` support (QWEN35 pre-tokenizer,
  ids match llama-tokenize); `inf gguf` byte sizes for IQ2_XXS/IQ2_XS/IQ1_S/
  IQ1_M; `INF_CPU_SHARE_TYPES` diagnostic override for IQ CPU-kernel validation
  (default CPU-share still Q4_K/Q6_K only).
- Round 27: IQ4_XS `scales_l` per-byte fix in `gemm_iq4xs_n64` +
  `moe_down_accum_iq` (ERNIE p2 16-gen matches llama).
- Round 28: `inf-gguf` Q6_K dequant second-half scales fix + `qwen35_ref` CPU
  reference (`inf-cli` bin; exact 8-gen match vs llama on Qwen3.5-4B).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 27 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 28 done — qwen35 CPU reference validated vs llama (exact 8-gen match on Qwen3.5-4B) + inf-gguf Q6_K second-half scales bug fixed; Q6_K GPU path unaffected; IQ4_XS fix from round 27; CPU-share Q4_K/Q6_K (round 25). See §2.29/§2.31/§2.32/§2.33/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('round28 inserted')
