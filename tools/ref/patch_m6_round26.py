p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
add=open(r'tools\ref\round26_m6.md',encoding='utf-8').read().lstrip('\ufeff')
marker='### 2.30 New defaults/flags'
assert marker in t
t=t.replace(marker,'### 2.31 New defaults/flags',1)
idx=t.index('### 2.31 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Rebuilt `inf` help / README accordingly.'''
new='''- Round 26: `tokenizer.ggml.pre = qwen35|qwen4` support (QWEN35 pre-tokenizer,
  ids match llama-tokenize); `inf gguf` byte sizes for IQ2_XXS/IQ2_XS/IQ1_S/
  IQ1_M; `INF_CPU_SHARE_TYPES` diagnostic override for IQ CPU-kernel validation
  (default CPU-share still Q4_K/Q6_K only).
- Rebuilt `inf` help / README accordingly.'''
assert old in t
t=t.replace(old,new,1)
t=t.replace('Status: **round 25 done — CPU-share of missed MoE experts (Q4_K/Q6_K; +1.46x on Qwen3-30B Q4_K_M decode); see §2.29/§2.30/§5**','Status: **round 26 done — IQ CPU-kernel diagnosis + qwen35/qwen4 tokenizer + architecture scoping; see §2.30/§2.31/§5**',1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('round26 inserted')
