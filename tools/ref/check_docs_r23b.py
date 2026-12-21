import re,os,glob
bad=0
for f in ['README.md']+sorted(glob.glob('docs/*.md')):
    t=open(f,encoding='utf-8').read()
    for m in re.finditer(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', t):
        u=m.group(1)
        if u.startswith('http') or u.startswith('#'): continue
        p=os.path.normpath(os.path.join(os.path.dirname(f),u))
        if not os.path.exists(p):
            print('BROKEN',f,'->',u); bad+=1
print('broken links:',bad)
for f in ['docs/IMPLEMENTATION_PLAN.md','docs/M5_RESULTS.md']:
    t=open(f,encoding='utf-8').read()
    for m in re.finditer('\ufffd',t):
        s=max(0,m.start()-60); e=min(len(t),m.end()+60)
        print(f, 'at',m.start(), repr(t[s:e]))
