p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 41:** split-GGUF loader `GgufSet` (inf-gguf)'
new='''**Round 42:** qwen35moe cache-cap resilience: 4 GiB offset-cap reduction and
allocation-failure retry now subtract 256 MiB per step instead of halving (min 8
slots), with a requested→effective warning. 4096 MiB is the effective max (87
slots/layer); 4352/4608/5120 requests settle there, keeping p2 8-gen at
18.6–18.7 tok/s (was 15.5–16.2 at 2304/2560 after halving).
**Round 41:** split-GGUF loader `GgufSet` (inf-gguf)'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
