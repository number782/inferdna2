import re,html
s=open(r'tools/ref/r81_reddit_wayback0.html',encoding='utf-8',errors='replace').read()
tags=re.findall(r'<shreddit-post\b[^>]*>',s,re.S)
print('tags',len(tags),'title',re.findall(r'<title>(.*?)</title>',s,re.S)[:1])
for t in tags:
    def a(n):
        m=re.search(n+r'="([^"]*)"',t); return html.unescape(m.group(1)) if m else ''
    title=a('post-title') or a('aria-label'); perm=a('permalink'); score=a('score'); cc=a('comment-count')
    if title: print(f'[{score} pts,{cc}c] {title[:160]} | {perm[:90]}')
# search for qwen4/muse/llama.cpp mentions in raw text
txt=re.sub(r'<script.*?</script>|<style.*?</style>','',s,flags=re.S)
txt=html.unescape(re.sub(r'<[^>]+>',' ',txt)); txt=re.sub(r'\s+',' ',txt)
for kw in ['Qwen4','Qwen 4','Muse','MoE','llama.cpp','speculative']:
    print('KW',kw,txt.count(kw))
