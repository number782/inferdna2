import json,urllib.request,time
body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False,'logprobs':5}
req=urllib.request.Request('http://127.0.0.1:8100/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=300).read().decode()); print('wall',round(time.time()-t,2))
c=j['choices'][0]; print('text',repr(c['text']))
lp=c['logprobs']['content']; print('ids',[x['id'] for x in lp]); print('logprobs',[round(x['logprob'],3) for x in lp])
print('step8 top5',[(x['id'],x['token'],round(x['logprob'],3)) for x in lp[-1]['top_logprobs']])
open(r'tools/ref/r83_llama_q4_f32kv_result.json','w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
