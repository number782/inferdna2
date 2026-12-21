import struct
p=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t==8: v=rstr(); 
    elif t in (4,5,6,7):
        rd({4:4,5:4,6:4,7:1}[t]); v=None
    elif t in (0,1): rd(1); v=None
    elif t in (2,3): rd(2); v=None
    elif t in (10,11,12): rd(8); v=None
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8:
            arr=[rstr() for _ in range(n)]; v=arr[:4] if len(arr)>4 else arr
            if len(v)>0 and isinstance(v[0],str) and len(v[0])>40: v=[x[:20] for x in v]
        elif et in (0,1,7): rd(n); v=None
        elif et in (2,3): rd(2*n); v=None
        elif et in (4,5,6): rd(4*n); v=None
        elif et in (10,11,12): rd(8*n); v=None
        else: v=None
    if k.startswith('tokenizer') or k.startswith('general.arch') or k.startswith('general.name') or k.startswith('ernie') or k.startswith('general.file'):
        if t==8 or isinstance(v,list): print(k,'=',str(v)[:140])
