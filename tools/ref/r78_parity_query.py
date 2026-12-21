import json, urllib.request, time
cases=[("short","The capital of France is",8),("math","2+2=",8),("primes","List the first five prime numbers: 2, 3,",12),("story","Once upon a time, in a small village by the sea,",16),("fox","The quick brown fox",8)]
out=[]
for name,prompt,mt in cases:
    body=json.dumps({"model":"m","prompt":prompt,"max_tokens":mt,"temperature":0,"top_k":1,"seed":1,"stream":False,"cache_prompt":False}).encode()
    t=time.time()
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8100/v1/completions",data=body,headers={"Content-Type":"application/json"}),timeout=180))
    tm=r.get("timings",{})
    rec={"name":name,"prompt":prompt,"max":mt,"text":r["choices"][0]["text"],"prompt_ms":tm.get("prompt_ms"),"pred_ms":tm.get("predicted_ms"),"wall":round(time.time()-t,2)}
    out.append(rec); print(json.dumps(rec))
open(r"tools/ref/r78_llama_parity.json","w",encoding="utf-8").write(json.dumps(out,indent=1))
