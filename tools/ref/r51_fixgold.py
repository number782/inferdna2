import re
p=r'crates\inf-gguf\src\iq_golden_tests.rs'
t=open(p,encoding='utf-8').read()
t2=re.sub(r'([0-9a-f]{8})\\\n', r'\1 \\\n', t)
print('changed lines', t.count('\\\n')-t2.count('\\\n') if False else '', 'len', len(t), len(t2))
open(p,'w',encoding='utf-8',newline='\n').write(t2)
print(t2.splitlines()[27][:120])
