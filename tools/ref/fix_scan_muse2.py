p=r'tools\ref\scan_muse.py'
t=open(p,encoding='utf-8').read()
t=t.replace("""    if isinstance(v,str):
        if len(v)>160: print('KEY',k,'STR len',len(v),repr(v[:120]),'...'); 
        else: print('KEY',k,'=',repr(v))
    elif isinstance(v,list):
        if len(v)>20: print('KEY',k,'ARRAY len',len(v),'head',v[:8])
        else: print('KEY',k,'=',v)
    else:
        print('KEY',k,'=',v)""","""    if isinstance(v,str):
        if len(v)>160: print('KEY',k,'STR len',len(v),ascii(v[:120]),'...')
        else: print('KEY',k,'=',ascii(v))
    elif isinstance(v,list):
        if k.startswith('tokenizer.ggml.') or len(v)>20: print('KEY',k,'ARRAY len',len(v),'head',ascii(v[:8]))
        else: print('KEY',k,'=',v)
    else:
        print('KEY',k,'=',v)""")
t=t.replace("print('NESTED ARRAY len',n); return [rval(9) for _ in range(n)]","return [rval(9) for _ in range(n)]")
open(p,'w',encoding='utf-8',newline='\n').write(t)
