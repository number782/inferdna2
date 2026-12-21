import re,html
p=r'tools/ref/r81_reddit_52.txt'
s=open(p,encoding='utf-8',errors='replace').read()
print('len',len(s),'title',re.findall(r'<title>(.*?)</title>',s,re.S)[:1])
items=re.findall(r'<a[^>]+class="[^"]*title[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',s,re.S)
seen=set(); rows=[]
for href,raw in items:
    t=html.unescape(re.sub(r'<[^>]+>','',raw)).strip()
    if not t or t in seen: continue
    seen.add(t); rows.append((t,href))
print('posts',len(rows))
for i,(t,h) in enumerate(rows[:40]): print(f'{i+1:2d}. {t} | {h[:110]}')
open(r'tools/ref/r81_reddit_posts.txt','w',encoding='utf-8').write('\n'.join(f'{t}\t{h}' for t,h in rows))
print('--- DDG ---')
d=open(r'tools/ref/r81_reddit_53.txt',encoding='utf-8',errors='replace').read()
print('ddg len',len(d))
for m in re.findall(r'class="result__a"[^>]*>(.*?)</a>',d,re.S)[:25]:
    print('-',html.unescape(re.sub(r'<[^>]+>','',m)).strip()[:150])
print('--- Brave ---')
b=open(r'tools/ref/r81_reddit_55.txt',encoding='utf-8',errors='replace').read()
print('brave len',len(b))
for m in re.findall(r'href="(https://www\.reddit\.com/r/LocalLLaMA/[^"]+)"[^>]*>(.*?)</a>',b,re.S)[:20]:
    t=html.unescape(re.sub(r'<[^>]+>','',m[1])).strip()
    print('-',t[:130],'|',m[0][:100])
