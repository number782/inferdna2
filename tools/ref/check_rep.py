import re
for f in ['docs/IMPLEMENTATION_PLAN.md','docs/M5_RESULTS.md']:
    t=open(f,encoding='utf-8').read()
    for m in re.finditer('\ufffd',t):
        s=max(0,m.start()-40); e=min(len(t),m.end()+40)
        print(f, m.start(), ascii(t[s:e]))
