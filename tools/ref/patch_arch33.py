p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 32:** qwen35moe (35B-A3B) Vulkan engine'
new='''**Round 33:** qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`,
default 3072 → 65 slots/layer, ~3047 MiB): cache buffer holds
`n_layer x cap x slot_stride` expert slots + IQ tables; only misses are copied
from mmap through host staging into absolute per-layer slots; LRU replacement
per layer; cache persists across reset(). 16-gen 2159.7 → 1371.1 ms (1.57x),
~65% expert hit rate by token 19; ids unchanged. Still no transfer overlap,
grouped prefill, or MTP.
**Round 32:** qwen35moe (35B-A3B) Vulkan engine'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
