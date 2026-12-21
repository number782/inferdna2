p=r'README.md'
s=open(p,encoding='utf-8').read()
s=s.replace('`INF_MUSE_TILE_R` (tiled row tile, default\\n  16)', '`INF_MUSE_TILE_R` (tiled row tile, default\n  16)')
s=s.replace('`INF_Q35MOE_GROUP=0` disables qwen35moe grouped\\n  routed prefill (default on).', '`INF_Q35MOE_GROUP=0` disables qwen35moe grouped\n  routed prefill (default on).')
open(p,'w',encoding='utf-8',newline='').write(s)
print('\\n' in open(p,encoding='utf-8').read())
