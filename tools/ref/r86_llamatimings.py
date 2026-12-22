import json
for f in ['tools/ref/r82_llama_q4_result.json','tools/ref/r83_llama_q4_f32kv_result.json']:
    try:
        j=json.load(open(f,encoding='utf-8'))
    except Exception as e:
        print(f,e); continue
    t=j.get('timings',{})
    print(f)
    for k in ['prompt_n','prompt_ms','prompt_per_token_ms','prompt_per_second','predicted_n','predicted_ms','predicted_per_token_ms','predicted_per_second']:
        print(' ',k,t.get(k))
