p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 47: `--spec mtp` (dense qwen35 native MTP drafting; greedy only;'''
new='''- Round 48: no new flags. Verify rollback uses per-token GDN checkpoints
  (`q35_conv_ck`/`q35_delta_ck`/`q35_delta_restore`; ~804 MiB lazy device
  memory; allocated on first `--spec mtp`/`prompt` verify; fallback to
  backup+replay if allocation fails).
- Round 47: `--spec mtp` (dense qwen35 native MTP drafting; greedy only;'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags updated')
