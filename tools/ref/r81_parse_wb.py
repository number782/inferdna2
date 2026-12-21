import re,html
s=open(r'tools/ref/r81_reddit_wayback.html',encoding='utf-8',errors='replace').read()
print('title',re.findall(r'<title>(.*?)</title>',s,re.S)[:1])
# find shreddit-post or faceplate-tracker
posts=re.findall(r'<shreddit-post[^>]*?(?:post-title="([^"]*)"|aria-label="([^"]*)")[^>]*?permalink="([^"]*)"',s)
print('shreddit posts',len(posts))
for p in posts[:25]: print('-',html.unescape(p[0] or p[1])[:140],'|',p[2][:80])
if not posts:
    # generic anchors
    links=re.findall(r'href="(/r/LocalLLaMA/comments/[^"]+)"[^>]*>(.*?)</a>',s,re.S)
    seen=set()
    for h,t in links:
        t=html.unescape(re.sub(r'<[^>]+>','',t)).strip()
        if t and t not in seen:
            seen.add(t); print('-',t[:140],'|',h[:80])
    print('generic links',len(seen))
    # find post-title attributes
    for m in re.findall(r'post-title="([^"]+)"',s)[:30]: print('PT:',html.unescape(m)[:140])
