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
ids=[11855, 93937, 23, 63754, 23, 700, 2147, 93968, 93927, 2117, 18730, 274]
for i in ids:
    print(i, ascii(toks[i]), types[i])
ll=open(r'tools\ref\ernie_baseline.out','rb').read()
print('llama text:', ascii(ll.decode('utf-16')))
