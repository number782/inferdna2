import io
for p in [r'docs\M6_RESULTS.md', r'docs\m6_validation.txt', r'docs\ARCHITECTURE.md', r'docs\REQUIREMENTS.md', r'docs\IMPLEMENTATION_PLAN.md', r'README.md']:
    t=open(p,encoding='utf-8').read()
    n=t.count('\ufeff')
    if n:
        t=t.replace('\ufeff','')
        open(p,'w',encoding='utf-8',newline='\n').write(t)
    print(p, 'bom removed:', n)
