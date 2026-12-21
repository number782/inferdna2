import re
def ids(p):
    t=open(p,encoding='utf-16' if open(p,'rb').read(2)==b'\xff\xfe' else 'utf-8',errors='replace').read()
    m=re.search(r'generated ids: \[(.*?)\]',t); return m.group(1) if m else None
b=ids(r'tools/ref/sp_base64.out'); d=ids(r'tools/ref/sp_d4b_64.out')
print('match:', b==d)
if b!=d: print('base',b,'\nspec',d)
