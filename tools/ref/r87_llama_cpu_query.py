import json,urllib.request,time
body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False,'logprobs':5}
req=urllib.request.Request('http://127.0.0.1:8102/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=600).read().decode()); wall=time.time()-t
t_=j.get('timings',{}); c=j['choices'][0]
print('wall',round(wall,2),'text',repr(c['text']))
print('ids',[x['id'] for x in c['logprobs']['content']])
print('timings',{k:t_.get(k) for k in ['prompt_per_token_ms','prompt_per_second','predicted_per_token_ms','predicted_per_second']})
print('step8 top5',[(x['id'],x['token'],round(x['logprob'],3)) for x in c['logprobs']['content'][-1]['top_logprobs']])
open(r'tools/ref/r87_llama_cpu_result.json','w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
