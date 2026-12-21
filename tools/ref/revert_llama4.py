p=r'crates\inf-tokenizer\src\lib.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('} else if pre != "qwen2" && pre != "qwen3" && pre != "llama4" {','} else if pre != "qwen2" && pre != "qwen3" {')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('reverted')
