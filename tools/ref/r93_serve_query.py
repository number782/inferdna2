import json,urllib.request,time
for i in range(2):
    body={'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_p':1,'seed':1,'stream':False}
    req=urllib.request.Request('http://127.0.0.1:8266/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=300).read().decode()); wall=time.time()-t
    print('serve req'+str(i), round(wall,3), repr(j['choices'][0]['text']))
