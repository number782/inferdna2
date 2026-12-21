import json, subprocess, os
exe=r'S:\work\inf\target\release\inferdna2.exe'
model=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
cases=json.load(open(r'tools/ref/r78_llama_parity.json',encoding='utf-8'))
tiled={r['name']:r for r in json.load(open(r'tools/ref/r78_tiled_parity.json',encoding='utf-8'))}
for c in cases:
    env=dict(os.environ); env['INF_MUSE_TILED']='0'; env.pop('INF_MUSE_PROF',None)
    p=subprocess.run([exe,'run',model,'--prompt',c['prompt'],'--raw','--max-new',str(c['max']),'--temp','0','--token-ids','--ctx','2048'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env,timeout=300)
    ids=[l for l in p.stdout.splitlines() if l.startswith('generated ids:')][-1].split(':',1)[1].strip()
    tids=tiled[c['name']]['ids']
    print(c['name'],'ids_tiled==ids_many:',ids==tids)
    if ids!=tids: print('  tiled:',tids); print('  many :',ids)
