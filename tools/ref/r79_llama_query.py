import json,urllib.request,time
p=open(r'tools/ref/bench_p2_trim.txt',encoding='utf-8').read()
for run in range(2):
    body=json.dumps({'model':'m','prompt':p,'max_tokens':1,'temperature':0,'top_k':1,'seed':1,'stream':False,'cache_prompt':False}).encode()
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8100/v1/completions',data=body,headers={'Content-Type':'application/json'}),timeout=180))
    tm=r.get('timings',{}); print('run',run,'wall',round(time.time()-t,2),'prompt_ms',round(tm.get('prompt_ms',0),1),'pred_ms',tm.get('predicted_ms'),'text',repr(r['choices'][0]['text']))
