p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 44:** CLI help refresh'
new='''**Round 45:** periodic prefix snapshots + best-snapshot `<= LCP` reuse.
`INF_SNAP_STRIDE` (default 16; 0=off) adds periodic prefix snapshots during
suffix prefill alongside prioritized assistant headers; `INF_SNAP_KEEP` (default
8, max 16) bounds retained prefix snapshots. Reuse restores the greatest
snapshot position `<= lcp` and prefills only the remainder (not exact-match
only). Serve branch prompts: dense A 54 tok 1862 ms → C (shares 48) 48 cached/6
new 193 ms → B (shares 40) 32 cached/14 new 438 ms; qwen35moe A 4916 ms → C 275
ms → B 524 ms; chat regression unchanged (0/9/34, identical 62/0, turn4 58/28).
**Round 44:** CLI help refresh'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
