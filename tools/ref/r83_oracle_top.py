import json
j=json.load(open(r'tools/ref/r82_llama_q4_result.json',encoding='utf-8'))
lp=j['choices'][0]['logprobs']['content']
for i,x in enumerate(lp):
    tops=[(t['id'],t['token'],round(t['logprob'],3)) for t in x['top_logprobs']]
    print(i+1,'chosen',x['id'],repr(x['token']),round(x['logprob'],3),'top5',tops)
