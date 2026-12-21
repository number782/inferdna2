p=r'tools\ref\scan_muse.py'
t=open(p,encoding='utf-8').read()
t=t.replace("        if et in (0,1): return list(rd(n))","        if et in (0,1,7): return list(rd(n))")
t=t.replace("        if et==6: return list(struct.unpack('<%df'%n,rd(4*n)))","        if et==6: return list(struct.unpack('<%df'%n,rd(4*n)))\n        if et==12: return list(struct.unpack('<%dd'%n,rd(8*n)))")
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('fixed')
