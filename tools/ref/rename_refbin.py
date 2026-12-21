p=r'crates\inferdna2-cli\src\bin\qwen35_ref.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('//! usage: qwen35_ref <model.gguf> <prompt> [--max-new N] [--ids]','//! usage: inferdna2-qwen35-ref <model.gguf> <prompt> [--max-new N] [--ids]')
t=t.replace('usage: qwen35_ref <model.gguf> <prompt> [--max-new N] [--ids]','usage: inferdna2-qwen35-ref <model.gguf> <prompt> [--max-new N] [--ids]')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('updated ref usage')
