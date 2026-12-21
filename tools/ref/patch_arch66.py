p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 65:** final verification/status'
new='''**Round 66:** qwen35moe chunked layer-major batched prefill. `MoeBatch` 16-row
buffers/sets; batched attention/GDN/router + batched shared expert per layer;
per-token routed MoE with per-row byte-offset sets and double-buffered async
staging; parallel staging; batch path in prefill/prefill_with_snapshots
(snapshots at chunk boundaries). p2 read 3995 -> 2887 ms (1.38x), write
unchanged; vs llama read gap -66% -> -49%, write +187%.
**Round 65:** final verification/status'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
