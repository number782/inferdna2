p=r'crates\inf-tokenizer\src\lib.rs'
t=open(p,encoding='utf-8').read()
old='''        } else if pre != "qwen2" && pre != "qwen3" {
            return Err(format!(
                "unsupported tokenizer.ggml.pre '{pre}' (expected qwen2 or qwen3)"
            ));'''
new='''        } else if pre != "qwen2" && pre != "qwen3" && pre != "llama4" {
            return Err(format!(
                "unsupported tokenizer.ggml.pre '{pre}' (expected qwen2 or qwen3)"
            ));'''
assert old in t
open(p,'w',encoding='utf-8',newline='\n').write(t.replace(old,new,1))
print('temp alias added')
