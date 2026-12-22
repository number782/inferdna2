import json,urllib.request,time
body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False,'logprobs':5}
req=urllib.request.Request('http://127.0.0.1:8105/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=300).read().decode()); wall=time.time()-t
t_=j.get('timings',{}); c=j['choices'][0]
print('wall',round(wall,3),'text',repr(c.get('text')))
print('ids',[x['id'] for x in (c.get('logprobs') or {}).get('content',[])])
print('timings',{k:round(t_.get(k),3) if isinstance(t_.get(k),(int,float)) else t_.get(k) for k in t_})
open(r'tools/ref/r88_llama_mtp_result.json','w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
