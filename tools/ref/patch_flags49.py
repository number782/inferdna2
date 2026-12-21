p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 48: no new flags. Verify rollback uses per-token GDN checkpoints'''
new='''- Round 49: `--spec mtp` now also supported for qwen35moe (`blk.40` MoE MTP;
  greedy only; `--spec-k` 1..=15; snapshots disabled; verification is sequential
  exact, no speedup yet); other spec modes remain rejected for qwen35moe.
- Round 48: no new flags. Verify rollback uses per-token GDN checkpoints'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags updated')
