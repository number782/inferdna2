import json,urllib.request
for p in ['The capital of France is']:
    for run in range(2):
        body=json.dumps({'model':'m','prompt':p,'max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False,'cache_prompt':False}).encode()
        r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8100/v1/completions',data=body,headers={'Content-Type':'application/json'}),timeout=180))
        t=r.get('timings',{}); print('llama short',run,'prompt',round(t.get('prompt_ms',0),1),'gen',round(t.get('predicted_ms',0),1),'text',repr(r['choices'][0]['text']))
