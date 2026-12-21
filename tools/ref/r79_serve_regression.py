import json, subprocess, time, urllib.request, urllib.error, os, sys
exe=r'S:\work\inf\target\release\inferdna2.exe'
model=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
port=8099
outf=open(r'tools/ref/r79_serve_regression.log','w',encoding='utf-8')
p=subprocess.Popen([exe,'serve',model,'--port',str(port),'--ctx','2048','--quiet'],stdout=outf,stderr=subprocess.STDOUT)
base=f'http://127.0.0.1:{port}'
def post(path, body, timeout=300):
    data=json.dumps(body).encode()
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
    t=time.time()
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r:
            return json.loads(r.read().decode()), round(time.time()-t,2)
    except urllib.error.HTTPError as e:
        return {'http_error':e.code,'body':e.read().decode()[:300]}, round(time.time()-t,2)
res=[]
try:
    ok=False
    for _ in range(120):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(base+'/v1/models',timeout=2) as r:
                if r.status==200: ok=True; break
        except Exception: pass
    print('server_ready',ok)
    if not ok: raise SystemExit(1)
    # 1) raw completion twice (same prompt => snapshot/full-prefix reuse)
    r1,t1=post('/v1/completions',{'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False})
    r2,t2=post('/v1/completions',{'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False})
    print('completion1',t1,repr(r1.get('choices',[{}])[0].get('text')),'usage',r1.get('usage'),'timings',r1.get('timings'))
    print('completion2',t2,repr(r2.get('choices',[{}])[0].get('text')),'usage',r2.get('usage'),'timings',r2.get('timings'))
    res.append({'k':'completion1','t':t1,'r':r1}); res.append({'k':'completion2','t':t2,'r':r2})
    # 2) chat twice + follow-up (multi-turn snapshot reuse)
    msgs=[{'role':'user','content':'Hello'}]
    c1,tc1=post('/v1/chat/completions',{'model':'m','messages':msgs,'max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False})
    c2,tc2=post('/v1/chat/completions',{'model':'m','messages':msgs,'max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False})
    txt1=c1.get('choices',[{}])[0].get('message',{}).get('content','')
    msgs2=msgs+[{'role':'assistant','content':txt1},{'role':'user','content':'Name a color.'}]
    c3,tc3=post('/v1/chat/completions',{'model':'m','messages':msgs2,'max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False})
    print('chat1',tc1,repr(txt1),'usage',c1.get('usage'),'timings',c1.get('timings'))
    print('chat2',tc2,repr(c2.get('choices',[{}])[0].get('message',{}).get('content','')),'usage',c2.get('usage'),'timings',c2.get('timings'))
    print('chat3',tc3,repr(c3.get('choices',[{}])[0].get('message',{}).get('content','')),'usage',c3.get('usage'),'timings',c3.get('timings'))
    res.append({'k':'chat1','t':tc1,'r':c1}); res.append({'k':'chat2','t':tc2,'r':c2}); res.append({'k':'chat3','t':tc3,'r':c3})
    open(r'tools/ref/r79_serve_regression.json','w',encoding='utf-8').write(json.dumps(res,indent=1,ensure_ascii=False))
finally:
    p.terminate()
    try: p.wait(timeout=8)
    except Exception:
        p.kill(); p.wait(timeout=5)
    outf.close()
    print('server_stopped',p.returncode)
