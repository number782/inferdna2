import json,urllib.request,time,sys
tag=sys.argv[1]; port=int(sys.argv[2]); n=int(sys.argv[3]) if len(sys.argv)>3 else 2
for i in range(n):
    body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False,'logprobs':5}
    req=urllib.request.Request('http://127.0.0.1:%d/v1/completions'%port,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=600).read().decode()); wall=time.time()-t
    t_=j.get('timings',{}); c=j['choices'][0]
    print(tag,'req'+str(i),'wall',round(wall,3),'text',repr(c['text']))
    print(' ids',[x['id'] for x in c['logprobs']['content']])
    print(' timings',{k:round(t_.get(k),2) for k in ['prompt_per_token_ms','prompt_per_second','predicted_per_token_ms','predicted_per_second']})
    open('tools/ref/r90_llama_%s_%d.json'%(tag,i),'w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
