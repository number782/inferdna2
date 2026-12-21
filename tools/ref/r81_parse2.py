import re,html
p=r'tools/ref/r81_reddit_51.txt'
s=open(p,encoding='utf-8',errors='replace').read()
print('len',len(s),'title',re.findall(r'<title>(.*?)</title>',s,re.S)[:1])
items=re.findall(r'<a[^>]+class="[^"]*title[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',s,re.S)
seen=set(); rows=[]
for href,raw in items:
    t=html.unescape(re.sub(r'<[^>]+>','',raw)).strip()
    if not t or t in seen: continue
    seen.add(t); rows.append((t,href))
print('posts',len(rows))
for i,(t,h) in enumerate(rows[:35]): print(f'{i+1:2d}. {t} | {h[:100]}')
open(r'tools/ref/r81_reddit_posts.txt','w',encoding='utf-8').write('\n'.join(f'{t}\t{h}' for t,h in rows))
# snippets from DDG
print('--- DDG ---')
d=open(r'tools/ref/r81_reddit_52.txt',encoding='utf-8',errors='replace').read()
for m in re.findall(r'class="result__a"[^>]*>(.*?)</a>',d,re.S)[:20]:
    print('-',html.unescape(re.sub(r'<[^>]+>','',m)).strip()[:140])
print('--- Brave ---')
b=open(r'tools/ref/r81_reddit_54.txt',encoding='utf-8',errors='replace').read()
for m in re.findall(r'<div class="snippet[^"]*"[^>]*>.*?<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',b,re.S)[:20]:
    t=html.unescape(re.sub(r'<[^>]+>','',m[1])).strip()
    if t: print('-',t[:140],'|',m[0][:90])
