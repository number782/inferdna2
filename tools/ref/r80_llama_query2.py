import json,urllib.request,time
p=open(r'tools/ref/bench_p2_trim.txt',encoding='utf-8').read()
vals=[]
for run in range(4):
    body=json.dumps({'model':'m','prompt':p,'max_tokens':1,'temperature':0,'top_k':1,'seed':1,'stream':False,'cache_prompt':False}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8100/v1/completions',data=body,headers={'Content-Type':'application/json'}),timeout=180))
    v=r.get('timings',{}).get('prompt_ms',0); vals.append(v); print('llama run',run,round(v,1),'ms')
print('llama median',sorted(vals)[len(vals)//2],'ms')
