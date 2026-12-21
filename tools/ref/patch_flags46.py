p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 45: `INF_SNAP_STRIDE` (periodic prefix snapshot spacing in tokens,'''
new='''- Round 46: `INF_Q35_BATCH` (dense qwen35 prefill batch tokens, default 16,
  clamped to 16; 0 = token-by-token). Chunks break at requested snapshot
  positions; `forward_batch` runs batched GEMM/RMSNorm/SiLU/add and count-loop
  GDN/attention shaders; head for the last token only.
- Round 45: `INF_SNAP_STRIDE` (periodic prefix snapshot spacing in tokens,'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags updated')
