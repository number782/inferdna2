import re,html
s=open(r'tools/ref/r81_reddit_78.txt',encoding='utf-8',errors='replace').read()
print('len',len(s))
for u in sorted(set(re.findall(r'https?://[^"&<> ]*reddit[^"&<> ]*',s)))[:20]: print('-',html.unescape(u)[:150])
txt=re.sub(r'<script.*?</script>|<style.*?</style>','',s,flags=re.S)
txt=html.unescape(re.sub(r'<[^>]+>',' ',txt)); txt=re.sub(r'\s+',' ',txt)
print(txt[:1200])
