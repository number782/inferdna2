import json, subprocess, time, urllib.request, urllib.error
exe=r'S:\work\inf\target\release\inferdna2.exe'
model=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
draft=r'S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'
p2=open(r'tools/ref/bench_p2_trim.txt',encoding='utf-8').read()
def run_server(extra, port, tag):
    outf=open(fr'tools/ref/r80_serve_{tag}.log','w',encoding='utf-8')
    p=subprocess.Popen([exe,'serve',model,'--port',str(port),'--ctx','2048','--quiet']+extra,stdout=outf,stderr=subprocess.STDOUT)
    base=f'http://127.0.0.1:{port}'
    def post(path, body, timeout=300):
        data=json.dumps(body).encode(); req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
        t=time.time()
        try:
            with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read().decode()), round(time.time()-t,2)
        except urllib.error.HTTPError as e: return {'http_error':e.code,'body':e.read().decode()[:300]}, round(time.time()-t,2)
    try:
        for _ in range(120):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(base+'/v1/models',timeout=2) as r:
                    if r.status==200: break
            except Exception: pass
        return p, post
    except Exception:
        p.kill(); raise
out={}
# 1) DFlash2 serve: p2 16-gen greedy
p,post=run_server(['--spec','draft','--draft',draft,'--spec-k','14'],8099,'dflash')
try:
    r1,t1=post('/v1/completions',{'model':'m','prompt':p2,'max_tokens':16,'temperature':0,'top_k':1,'seed':1,'stream':False})
    r2,t2=post('/v1/completions',{'model':'m','prompt':p2,'max_tokens':16,'temperature':0,'top_k':1,'seed':1,'stream':False})
    txt1=r1.get('choices',[{}])[0].get('text',''); txt2=r2.get('choices',[{}])[0].get('text','')
    print('dflash serve p2 first',t1,repr(txt1),'cached',r1.get('usage',{}).get('prompt_tokens_details'))
    print('dflash serve p2 repeat',t2,repr(txt2),'cached',r2.get('usage',{}).get('prompt_tokens_details'))
    out['dflash_p2_first']={'t':t1,'r':r1}; out['dflash_p2_repeat']={'t':t2,'r':r2}
    rs,ts=post('/v1/completions',{'model':'m','prompt':'The capital of France is','max_tokens':8,'temperature':0,'top_k':1,'seed':1,'stream':False})
    print('dflash serve short',ts,repr(rs.get('choices',[{}])[0].get('text','')),'usage',rs.get('usage'))
    out['dflash_short']={'t':ts,'r':rs}
finally:
    p.terminate()
    try: p.wait(timeout=8)
    except Exception: p.kill()
# 2) prompt-lookup serve: p2 16-gen greedy + repeat with snapshot reuse
p,post=run_server(['--spec','prompt','--spec-k','8'],8099,'promptlookup')
try:
    r1,t1=post('/v1/completions',{'model':'m','prompt':p2,'max_tokens':16,'temperature':0,'top_k':1,'seed':1,'stream':False})
    r2,t2=post('/v1/completions',{'model':'m','prompt':p2,'max_tokens':16,'temperature':0,'top_k':1,'seed':1,'stream':False})
    txt1=r1.get('choices',[{}])[0].get('text',''); txt2=r2.get('choices',[{}])[0].get('text','')
    print('lookup serve p2 first',t1,repr(txt1),'cached',r1.get('usage',{}).get('prompt_tokens_details'))
    print('lookup serve p2 repeat',t2,repr(txt2),'cached',r2.get('usage',{}).get('prompt_tokens_details'))
    out['lookup_p2_first']={'t':t1,'r':r1}; out['lookup_p2_repeat']={'t':t2,'r':r2}
finally:
    p.terminate()
    try: p.wait(timeout=8)
    except Exception: p.kill()
open(r'tools/ref/r80_serve_spec.json','w',encoding='utf-8').write(json.dumps(out,indent=1,ensure_ascii=False))
print('servers stopped')
