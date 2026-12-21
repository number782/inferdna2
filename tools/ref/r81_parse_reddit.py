import re,html,json
s=open(r'tools/ref/r81_reddit_4.txt',encoding='utf-8',errors='replace').read()
print('len',len(s),'title',re.findall(r'<title>(.*?)</title>',s,re.S)[:1])
# old.reddit post links
items=re.findall(r'<a[^>]+class="[^"]*title[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',s,re.S)
seen=set(); out=[]
for href,t in items:
    t=html.unescape(re.sub(r'<[^>]+>','',t)).strip()
    if not t or t in seen: continue
    seen.add(t); out.append((t,href))
print('posts',len(out))
for t,h in out[:40]: print('-',t,'|',h[:120])
open(r'tools/ref/r81_reddit_posts.txt','w',encoding='utf-8').write('\n'.join(f'{t}\t{h}' for t,h in out))
