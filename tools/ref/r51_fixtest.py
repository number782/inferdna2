p=r'crates\inf-gguf\src\iq_golden_tests.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('let data: Vec<u8> = [','let data: Vec<u8> = vec![')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('patched')
