import re,html
s=open(r'tools/ref/r81_reddit_55.txt',encoding='utf-8',errors='replace').read()
for m in re.finditer(r'LocalLLaMA',s):
    a=max(0,m.start()-300); b=min(len(s),m.end()+400)
    seg=re.sub(r'\s+',' ',s[a:b])
    print('...',html.unescape(seg)[:600],'...\n')
