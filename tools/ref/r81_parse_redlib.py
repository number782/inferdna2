import re,html
p=r'tools/ref/r81_reddit_32.txt'
s=open(p,encoding='utf-8',errors='replace').read()
print('len',len(s),'title',re.findall(r'<title>(.*?)</title>',s,re.S)[:1])
# redlib post links: href="/r/LocalLLaMA/comments/..."
links=re.findall(r'href="(/r/LocalLLaMA/comments/[^"]+)"[^>]*>(.*?)</a>',s,re.S)
seen=set(); rows=[]
for href,raw in links:
    t=html.unescape(re.sub(r'<[^>]+>','',raw)).strip()
    if not t or href in seen: continue
    seen.add(href)
    rows.append((t,href))
print('posts',len(rows))
for i,(t,h) in enumerate(rows[:45]): print(f'{i+1:2d}. {t} | {h}')
open(r'tools/ref/r81_reddit_posts.txt','w',encoding='utf-8').write('\n'.join(f'{t}\t{h}' for t,h in rows))
# also extract scores/comments? look for post_score etc
