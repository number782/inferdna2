p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–39 done (','rounds 1–40 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 40 made hybrid state snapshots fast: the staging buffer now prefers host-CACHED coherent memory (snapshot save 434→24 ms for 70 MiB; restore 15 ms) and region copies are batched (K all slots, V all slots, conv, delta per submit group; 4 submits instead of 18/22). Re-measured 3-turn serve chat: dense prompt 444/946/900 ms (cached 0/9/34, was 735/1239/1228); qwen35moe 11335/1096/938 ms (cached 0/199/222, was 11730/1503/1352); outputs unchanged. `INF_SNAP_DEBUG=1` prints snapshot timings. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
