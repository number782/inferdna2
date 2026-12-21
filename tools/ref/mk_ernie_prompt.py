tmpl=open(r'tools\ref\ernie_chat_template.j2',encoding='utf-8').read()
print('TAIL:',repr(tmpl[-120:]))
prompt = "<|im_start|>system\n<global_setting>\nthink_mode=True\n</global_setting><|im_end|>\n\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n\n<|im_start|>assistant\n"
open(r'tools\ref\ernie_chat_prompt.txt','w',encoding='utf-8',newline='').write(prompt)
print('PROMPT:',repr(prompt))
