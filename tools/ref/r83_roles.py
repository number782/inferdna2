import re,collections
rows=[]
for line in open(r'tools/ref/r42_q4_tensors.txt',encoding='utf-16',errors='replace'):
    m=re.match(r'^\s*\[\s*(\d+)\]\s+(\S+)\s+\[([^\]]*)\]\s+(\S+)\s+(\d+) B',line)
    if m: rows.append((m.group(2),m.group(3),m.group(4)))
print('rows',len(rows))
suf=collections.Counter()
for n,d,t in rows:
    s=re.sub(r'^blk\.\d+\.','blk.N.',n); suf[s]+=1
for s,c in sorted(suf.items()):
    ex=[(n,d,t) for n,d,t in rows if re.sub(r'^blk\.\d+\.','blk.N.',n)==s][0]
    print(f'{c:3d} {s:38s} {ex[1]:20s} {ex[2]}')
