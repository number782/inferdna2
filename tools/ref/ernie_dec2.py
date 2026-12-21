import struct
p=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
toks=None; types=None
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t==8: rstr()
    elif t in (4,5,6,7): rd({4:4,5:4,6:4,7:1}[t])
    elif t in (0,1): rd(1)
    elif t in (2,3): rd(2)
    elif t in (10,11,12): rd(8)
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8:
            arr=[rstr() for _ in range(n)]
            if k=='tokenizer.ggml.tokens': toks=arr
        elif et in (0,1,7): rd(n)
        elif et in (2,3): rd(2*n)
        elif et in (4,5,6):
            if k=='tokenizer.ggml.token_type': types=struct.unpack('<%di'%n,rd(4*n))
            else: rd(4*n)
        elif et in (10,11,12): rd(8*n)
def dec(ids):
    out=''
    for i in ids:
        t=toks[i]; ty=types[i]
        if ty in (2,3): continue
        if ty==4: out+=t
        elif ty==6:
            out+=chr(int(t[3:5],16)) if False else ''
        else: out+=t.replace('\u2581',' ')
    return out
ids_tok=[3843, 94206, 2075, 94037, 14756, 33086, 1915, 6519, 94105, 2530, 23531, 94156, 2766, 22227, 94064, 1159]
ids_grp=[700, 2147, 5476, 93938, 376, 1238, 357, 290, 9689, 315, 10298, 3030, 1063, 357, 274, 37888]
print('tok path:',ascii(dec(ids_tok)))
print('grp path:',ascii(dec(ids_grp)))
print('tok pieces:',[ascii(toks[i]) for i in ids_tok[:8]])
