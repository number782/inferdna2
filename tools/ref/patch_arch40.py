p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 39:** multi-turn chat reuse via assistant-header boundary snapshots'
new='''**Round 40:** fast hybrid state snapshots: `snap_buf` prefers host-CACHED
coherent memory (save 434→24 ms dense / ~35 ms qwen35moe, restore ~15/~20 ms);
batched region copies (`snap_read_regions`/`snap_write_regions`) pack K all
slots, V all slots, conv, delta into 4 submits instead of one per region
(in-memory layout changed accordingly); `INF_SNAP_DEBUG=1` prints `[snap]`
timings. 3-turn chat prompt: dense 444/946/900 ms (was 735/1239/1228), qwen35moe
11335/1096/938 ms (was 11730/1503/1352); same outputs and cached counts.
**Round 39:** multi-turn chat reuse via assistant-header boundary snapshots'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
