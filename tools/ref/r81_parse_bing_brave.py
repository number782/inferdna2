import re,html
b=open(r'tools/ref/r81_reddit_54.txt',encoding='utf-8',errors='replace').read()
print('bing items',len(re.findall(r'<item>',b)))
for m in re.findall(r'<item>.*?<title>(.*?)</title>.*?<link>(.*?)</link>.*?<pubDate>(.*?)</pubDate>',b,re.S)[:12]:
    print('-',html.unescape(m[0])[:120],'|',m[2][:25])
print('--- brave ---')
s=open(r'tools/ref/r81_reddit_55.txt',encoding='utf-8',errors='replace').read()
print('reddit mentions',s.count('reddit.com/r/LocalLLaMA'))
# find anchors with reddit links
for m in re.findall(r'<a[^>]+href="(https://www\.reddit\.com/r/LocalLLaMA/[^"]+)"[^>]*>(.*?)</a>',s,re.S)[:20]:
    t=html.unescape(re.sub(r'<[^>]+>',' ',m[1])).strip()
    print('-',t[:140],'|',m[0][:90])
if s.count('reddit.com/r/LocalLLaMA')==0:
    # print snippets
    for m in re.findall(r'<div class="snippet[^>]*>(.*?)</div>',s,re.S)[:8]:
        print('SNIP',html.unescape(re.sub(r'<[^>]+>',' ',m)).strip()[:200])
