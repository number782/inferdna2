import json,urllib.request,time
body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False,'logprobs':5}
req=urllib.request.Request('http://127.0.0.1:8100/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=300).read().decode()); wall=time.time()-t
t_=j.get('timings',{}); c=j['choices'][0]
print('wall',round(wall,3),'text',repr(c['text']))
print('ids',[x['id'] for x in c['logprobs']['content']])
print('timings',{k:t_.get(k) for k in ['prompt_n','prompt_ms','prompt_per_token_ms','prompt_per_second','predicted_n','predicted_ms','predicted_per_token_ms','predicted_per_second','total_time_ms']})
open(r'tools/ref/r87_llama_samewindow.json','w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
