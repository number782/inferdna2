import json, subprocess, os, re
exe=r'S:\work\inf\target\release\inferdna2.exe'
model=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
cases=json.load(open(r'tools/ref/r78_llama_parity.json',encoding='utf-8'))
out=[]
for c in cases:
    env=dict(os.environ); env.pop('INF_MUSE_TILED',None); env.pop('INF_MUSE_PROF',None)
    p=subprocess.run([exe,'run',model,'--prompt',c['prompt'],'--raw','--max-new',str(c['max']),'--temp','0','--token-ids','--ctx','2048'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env,timeout=300)
    ids_line=[l for l in p.stdout.splitlines() if l.startswith('generated ids:')]
    ids=ids_line[-1].split(':',1)[1].strip() if ids_line else None
    # stdout text is everything before the generated ids line / timing lines
    text=p.stdout.split('generated ids:')[0]
    # strip potential leading log lines
    text='\n'.join(l for l in text.splitlines() if not l.startswith('['))
    pred=[l for l in p.stderr.splitlines() if 'prompt processed' in l or 'generated ' in l and 'tokens' in l]
    rec={'name':c['name'],'llama_text':c['text'],'ours_text':text,'match':text==c['text'],'ids':ids,'timing':pred}
    out.append(rec); print(rec['name'],'match=',rec['match'],'ours=',repr(text)); print('  llama=',repr(c['text']))
open(r'tools/ref/r78_tiled_parity.json','w',encoding='utf-8').write(json.dumps(out,indent=1,ensure_ascii=False))
