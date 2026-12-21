p=r'crates\inf-tokenizer\src\spm.rs'
t=open(p,encoding='utf-8').read()
t=t.replace(r'\\u{2581}', r'\u{2581}')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('fixed; remaining double:', t.count(r'\\u{2581}'))
