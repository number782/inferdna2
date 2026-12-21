import re,html
s=open(r'tools/ref/r81_reddit_53.txt',encoding='utf-8',errors='replace').read()
blocks=re.findall(r'<a rel="nofollow" class="result__a" href="([^"]+)">(.*?)</a>.*?<a class="result__snippet"[^>]*>(.*?)</a>',s,re.S)
print('blocks',len(blocks))
for u,t,sn in blocks[:12]:
    print('-',html.unescape(re.sub(r'<[^>]+>','',t)).strip()[:120]); print('  ',html.unescape(re.sub(r'<[^>]+>','',sn)).strip()[:200]); print('  ',html.unescape(u)[:120])
