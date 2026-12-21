import json,urllib.request,time
base='http://127.0.0.1:8100'
def post(path,body,timeout=300):
    req=urllib.request.Request(base+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t=time.time()
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read().decode()), round(time.time()-t,2)
for mt in [8]:
    try:
        j,t=post('/v1/completions',{'model':'m','prompt':'The capital of France is','max_tokens':mt,'temperature':0,'top_k':1,'seed':1,'stream':False,'logprobs':5})
        print('wall',t,'text',repr(j['choices'][0]['text']))
        lp=j['choices'][0].get('logprobs') or {}
        print('logprobs keys',list(lp.keys()))
        print('tokens',lp.get('tokens'))
        print('token_logprobs',lp.get('token_logprobs'))
        print('top',lp.get('top_logprobs'))
        open(r'tools/ref/r82_llama_q4_result.json','w',encoding='utf-8').write(json.dumps(j,indent=1,ensure_ascii=False))
    except Exception as e:
        print('completion err',e)
try:
    j,t=post('/tokenize',{'content':' Paris.','add_special':False})
    print('tokenize Paris.',j)
except Exception as e: print('tok err',e)
