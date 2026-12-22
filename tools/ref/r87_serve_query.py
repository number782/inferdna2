import json,urllib.request,time
body={'model':'qwen4','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False}
req=urllib.request.Request('http://127.0.0.1:8211/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=180).read().decode()); wall=time.time()-t
c=j['choices'][0]
print('wall',round(wall,2),'text',repr(c['text']),'finish',c.get('finish_reason'))
print('usage',j.get('usage'))
open(r'tools/ref/r87_serve_result.json','w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
