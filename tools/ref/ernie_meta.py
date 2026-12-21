import struct
p=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t==8: v=rstr()
    elif t in (4,5,6,7): 
        if t==4: v=struct.unpack('<I',rd(4))[0]
        elif t==5: v=struct.unpack('<i',rd(4))[0]
        elif t==6: v=struct.unpack('<f',rd(4))[0]
        else: v=struct.unpack('<B',rd(1))[0]
    elif t in (0,1): v=rd(1)[0]
    elif t in (2,3): v=struct.unpack('<H',rd(2))[0]
    elif t in (10,11,12): v=rd(8)
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8:
            arr=[rstr() for _ in range(n)]; v=arr[:3]
        elif et in (0,1): rd(n); v=None
        elif et in (2,3): rd(2*n); v=None
        elif et in (4,5,6): rd(4*n); v=None
        elif et in (10,11,12): rd(8*n); v=None
        else: v=None
    if k.startswith('ernie') or k.startswith('tokenizer.chat') or k.startswith('tokenizer.ggml.add') or k.startswith('general.tie') or k.startswith('general.quant') or k.startswith('split') or t==8 and k.startswith('tokenizer.chat'):
        if not isinstance(v,list) or len(str(v))<200: print(k,'=',v if len(str(v))<160 else str(v)[:160]+'...')
