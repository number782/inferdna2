p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 64:** qwen4exp GDN GPU pipeline.'
new='''**Round 65:** final verification/status (`docs/STRETCH_STATUS.md`): dense MTP
1.35x; qwen35moe p2 4132.8 ms prompt/918.4 ms gen, 98 slots/layer; q4 912/912
roles; tests engine 22. Open: qwen4exp forward engine; qwen35moe batched
verify/grouped prefill.
**Round 64:** qwen4exp GDN GPU pipeline.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
