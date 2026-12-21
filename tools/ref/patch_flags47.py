p=r'docs\M6_RESULTS.md'; t=open(p,encoding='utf-8').read()
old='''- Round 46: `INF_Q35_BATCH` (dense qwen35 prefill batch tokens, default 16,'''
new='''- Round 47: `--spec mtp` (dense qwen35 native MTP drafting; greedy only;
  `--spec-k` 1..=15, default 4; snapshots disabled while MTP active) and
  `--spec prompt` enabled on dense qwen35; batched all-logits verify up to 16
  drafts.
- Round 46: `INF_Q35_BATCH` (dense qwen35 prefill batch tokens, default 16,'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('flags updated')
