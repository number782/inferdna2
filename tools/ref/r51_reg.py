p=r'crates\inf-gguf\src\lib.rs'
t=open(p,encoding='utf-8').read()
if 'mod iq_golden_tests;' not in t:
    # append test module at end
    t += '\n#[cfg(test)]\nmod iq_golden_tests;\n'
    open(p,'w',encoding='utf-8',newline='\n').write(t)
    print('module registered')
else:
    print('already registered')
