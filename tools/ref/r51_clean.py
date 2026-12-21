p=r'crates\inf-gguf\src\iq_tables.rs'
t=open(p,encoding='utf-8').read()
t=t.replace('\ufeff// kmask_iq2xs 8 8\n','')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('cleaned, has KMASK:', 'KMASK_IQ2XS' in t)
