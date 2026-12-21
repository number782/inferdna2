import re,html,glob
for f in sorted(glob.glob(r'tools/ref/r81_ddg_*.html')):
    s=open(f,encoding='utf-8',errors='replace').read()
    print('==',f)
    for m in re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',s,re.S)[:8]:
        t=html.unescape(re.sub(r'<[^>]+>','',m[1])).strip()
        u=html.unescape(m[0])
        print(' -',t[:120],'|',u[:110])
