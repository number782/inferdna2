import json
j=json.load(open(r'tools/ref/r82_llama_q4_result.json',encoding='utf-8'))
c=j['choices'][0]; lp=c['logprobs']['content']
ids=[x['id'] for x in lp]; toks=[x['token'] for x in lp]; lps=[round(x['logprob'],4) for x in lp]
print('ids',ids); print('tokens',toks); print('logprobs',lps); print('text',repr(c['text']))
open(r'tools/ref/r82_llama_q4_oracle.txt','w',encoding='utf-8').write(
 'prompt: The capital of France is\nids: %s\ntokens: %s\nlogprobs: %s\ntext: %r\n'%(ids,toks,lps,c['text']))
