import re,html
s=open(r'tools/ref/r81_reddit_wayback.html',encoding='utf-8',errors='replace').read()
print('len',len(s),'shreddit-post count',s.count('<shreddit-post'))
tags=re.findall(r'<shreddit-post\b[^>]*>',s,re.S)
print('tags',len(tags))
rows=[]
for t in tags:
    def attr(n):
        m=re.search(n+r'="([^"]*)"',t)
        return html.unescape(m.group(1)) if m else ''
    title=attr('post-title') or attr('aria-label')
    perm=attr('permalink')
    score=attr('score')
    comments=attr('comment-count')
    sub=attr('subreddit-name')
    created=attr('created-timestamp')
    if title:
        rows.append((title,perm,score,comments,created))
print('rows',len(rows))
for i,r in enumerate(rows[:35]):
    print(f'{i+1:2d}. [{r[2]} pts,{r[3]}c] {r[0][:150]} | {r[1][:90]}')
open(r'tools/ref/r81_reddit_posts.txt','w',encoding='utf-8').write('\n'.join('\t'.join(r) for r in rows))
