p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 37: speculative rejection sampling for `--spec draft` with non-greedy'''
new='''- Round 40: `INF_SNAP_DEBUG=1` prints `[snap]` timings for hybrid prefill
  boundary snapshots, prefill/end saves and restores (save now ~24 ms dense /
  ~35 ms qwen35moe thanks to host-CACHED coherent staging + batched region
  copies; restore ~15/~20 ms).
- Round 37: speculative rejection sampling for `--spec draft` with non-greedy'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags bullet added')
