import json,urllib.request,time
def post(prompt, max_tokens=8):
    body={'model':'m','prompt':prompt,'max_tokens':max_tokens,'temperature':0,'top_p':1,'seed':1,'stream':False}
    req=urllib.request.Request('http://127.0.0.1:8222/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t=time.time(); j=json.loads(urllib.request.urlopen(req,timeout=300).read().decode()); wall=time.time()-t
    c=j['choices'][0]
    return wall, c['text'], j.get('usage'), j.get('timings')
for i,prompt in enumerate(['The capital of France is','The capital of France is','The capital of France is']):
    wall,txt,usage,tm=post(prompt)
    print(f'req{i}: wall={wall:.3f}s text={txt!r} usage={usage} timings={tm}')
# different prompt on same server
wall,txt,usage,tm=post('2+2=', max_tokens=4)
print('req3:', round(wall,3), repr(txt), usage)
