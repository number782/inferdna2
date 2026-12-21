p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 62:** qwen4exp QSA full-attention step CPU reference.'
new='''**Round 63:** qwen35moe verify snapshot trimming. Recurrent layers' conv+delta
only (62.8 MiB) + no KV copy (-27% at pos 54, -52% at pos 1024); rollback
replays accepted prefix. MTP k4 ids exact (incl. rollback path).
**Round 62:** qwen4exp QSA full-attention step CPU reference.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
