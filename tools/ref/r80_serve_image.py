import base64, json, time, urllib.request, urllib.error, subprocess
exe=r'S:\work\inf\target\release\inferdna2.exe'
model=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
mmproj=r'S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf'
img=base64.b64encode(open(r'tools\ref\r72_vision_test64.png','rb').read()).decode()
data_url='data:image/png;base64,'+img
port=8099; base=f'http://127.0.0.1:{port}'
outf=open(r'tools\ref\r80_serve_image.log','w',encoding='utf-8')
p=subprocess.Popen([exe,'serve',model,'--port',str(port),'--ctx','2048','--quiet','--mmproj',mmproj],stdout=outf,stderr=subprocess.STDOUT)
def post(path,body,timeout=300):
    req=urllib.request.Request(base+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t=time.time()
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read().decode()), round(time.time()-t,2)
    except urllib.error.HTTPError as e: return {'http_error':e.code,'body':e.read().decode()[:200]}, round(time.time()-t,2)
res=[]
try:
    for _ in range(120):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(base+'/v1/models',timeout=2) as r:
                if r.status==200: break
        except Exception: pass
    m1=[{'role':'user','content':[{'type':'text','text':'Describe this image in one word.'},{'type':'image_url','image_url':{'url':data_url}}]}]
    def ask(label,msgs,mt=8):
        j,t=post('/v1/chat/completions',{'model':'m','messages':msgs,'max_tokens':mt,'temperature':0,'top_k':1,'seed':1,'stream':False})
        ch=(j.get('choices') or [{}])[0]; msg=ch.get('message') or {}
        print(label,'wall',t,'usage',j.get('usage'),'content',repr(msg.get('content','')),'err',j.get('error'))
        res.append({'label':label,'t':t,'r':j}); return j
    r1=ask('first',m1)
    r2=ask('repeat',m1)
    a=(r1.get('choices') or [{}])[0].get('message',{}).get('content','') or ''
    m3=m1+[{'role':'assistant','content':a},{'role':'user','content':'What color is the background?'}]
    r3=ask('followup',m3)
    # plain text still works with mmproj enabled
    ask('plain_text',[{'role':'user','content':'Say hi.'}],2)
    out={x['label']:x for x in res}
    open(r'tools/ref/r80_serve_image.json','w',encoding='utf-8').write(json.dumps(out,indent=1,ensure_ascii=False))
finally:
    p.terminate()
    try: p.wait(timeout=8)
    except Exception: p.kill()
    outf.close(); print('server stopped')
