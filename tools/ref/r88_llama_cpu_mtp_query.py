import json,urllib.request,time
body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False}
req=urllib.request.Request('http://127.0.0.1:8106/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=600).read().decode()); wall=time.time()-t
t_=j.get('timings',{}); c=j['choices'][0]
print('wall',round(wall,3),'text',repr(c.get('text')))
print('timings',{k:round(t_.get(k),3) if isinstance(t_.get(k),(int,float)) else t_.get(k) for k in t_ if k in ['prompt_n','prompt_ms','prompt_per_token_ms','prompt_per_second','predicted_n','predicted_ms','predicted_per_token_ms','predicted_per_second','draft_n','draft_n_accepted']})
