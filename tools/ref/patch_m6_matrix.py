p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
add=open(r'tools\ref\round24_matrix.md',encoding='utf-8').read()
marker='## 4. Analysis / remaining bottlenecks'
assert marker in t
t=t.replace(marker, add+marker,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('matrix inserted')
