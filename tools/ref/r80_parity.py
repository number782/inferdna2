import json, subprocess, os
exe=r'S:\work\inf\target\release\inferdna2.exe'
model=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
cases=json.load(open(r'tools/ref/r78_llama_parity.json',encoding='utf-8'))
prev={r['name']:r for r in json.load(open(r'tools/ref/r78_tiled_parity.json',encoding='utf-8'))}
out=[]
for c in cases:
    env=dict(os.environ); env.pop('INF_MUSE_TILED',None); env.pop('INF_MUSE_PROF',None)
    p=subprocess.run([exe,'run',model,'--prompt',c['prompt'],'--raw','--max-new',str(c['max']),'--temp','0','--token-ids','--ctx','2048'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env,timeout=300)
    ids=[l for l in p.stdout.splitlines() if l.startswith('generated ids:')][-1].split(':',1)[1].strip()
    text='\n'.join(l for l in p.stdout.split('generated ids:')[0].splitlines() if not l.startswith('['))
    rec={'name':c['name'],'llama_text':c['text'],'ours_text':text,'match_llama':text==c['text'],'ids':ids,'ids_same_as_round79':ids==prev[c['name']]['ids']}
    out.append(rec); print(rec['name'],'llama_match=',rec['match_llama'],'r79_ids=',rec['ids_same_as_round79'])
open(r'tools/ref/r80_q8k_parity.json','w',encoding='utf-8').write(json.dumps(out,indent=1,ensure_ascii=False))
