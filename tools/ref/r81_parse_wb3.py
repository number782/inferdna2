import re,html
for f in [r'tools/ref/r81_reddit_wayback2.html']:
    s=open(f,encoding='utf-8',errors='replace').read()
    tags=re.findall(r'<shreddit-post\b[^>]*>',s,re.S)
    print(f,'tags',len(tags))
    for t in tags:
        def a(n):
            m=re.search(n+r'="([^"]*)"',t); return html.unescape(m.group(1)) if m else ''
        title=a('post-title') or a('aria-label'); perm=a('permalink'); score=a('score'); cc=a('comment-count')
        if title: print(f'[{score} pts,{cc}c] {title[:150]} | {perm[:80]}')
