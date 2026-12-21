import re
def ids(p):
    t=open(p,encoding='utf-8',errors='replace').read()
    m=re.search(r'generated ids: (\[.*?\])',t); return m.group(1) if m else None
for a,b in [(r'tools/ref/dense_base.out',r'tools/ref/dense_spec.out')]:
    print(a, '==', b, ':', ids(a)==ids(b))
