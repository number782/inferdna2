import re,os,glob
bad=0
files=['README.md']+sorted(glob.glob('docs/*.md'))+['docs/m6_validation.txt']
for f in files:
    t=open(f,encoding='utf-8').read()
    # BOM or replacement char or literal escapes from patch scripts
    issues=[]
    if '\ufeff' in t: issues.append('BOM')
    if '\ufffd' in t: issues.append('REPLACEMENT')
    for pat in ['\\u2014','\\u2013','\\u00d7','\\u2192','\\u00a7','\\u2581','\\u4e3a','\\u96be']:
        if pat in t: issues.append('literal '+pat)
    if issues: print(f, issues); bad+=1
# markdown local links
for f in ['README.md']+sorted(glob.glob('docs/*.md')):
    t=open(f,encoding='utf-8').read()
    for m in re.finditer(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', t):
        u=m.group(1)
        if u.startswith('http') or u.startswith('#'): continue
        base=os.path.dirname(f) if f.startswith('docs/') else '.'
        p=os.path.normpath(os.path.join(base,u))
        if not os.path.exists(p):
            print('BROKEN',f,'->',u); bad+=1
print('issues',bad)
