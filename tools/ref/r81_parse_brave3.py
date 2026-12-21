import re,html
s=open(r'tools/ref/r81_reddit_55.txt',encoding='utf-8',errors='replace').read()
urls=re.findall(r'https://www\.reddit\.com/r/LocalLLaMA/comments/[A-Za-z0-9_/%-]+',s)
seen=[]
for u in urls:
    if u not in seen: seen.append(u)
print(len(seen))
for u in seen[:15]: print('-',u)
# find title/description fields near first occurrences
for m in re.finditer(r'reddit\.com/r/LocalLLaMA/comments/',s):
    seg=s[max(0,m.start()-150):m.start()+350]
    if 'title' in seg or 'description' in seg:
        print('CTX:',html.unescape(seg)[:480].replace('\n',' ')); print()
