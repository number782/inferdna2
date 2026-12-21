p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 44: help refresh (all archs, split gguf, spec rejection/adaptive,'''
new='''- Round 45: `INF_SNAP_STRIDE` (periodic prefix snapshot spacing in tokens,
  default 16; 0 = off) and `INF_SNAP_KEEP` (max prefix snapshots kept, default 8,
  clamped 1..=16); assistant headers are prioritized, periodic points are spread
  over the suffix, and reuse restores the greatest snapshot with `pos <= LCP`
  then prefills the remainder. `INF_SNAP_STRIDE=0` keeps header-only snapshots
  (with best-<=LCP selection).
- Round 44: help refresh (all archs, split gguf, spec rejection/adaptive,'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags updated')
