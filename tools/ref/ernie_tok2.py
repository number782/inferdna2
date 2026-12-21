import struct
p=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    tname={0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'str',9:'arr',10:'u64',11:'i64',12:'f64'}[t]
    if t==8: v=rstr()
    elif t in (4,5,6,7):
        rd({4:4,5:4,6:4,7:1}[t]); v='?'
    elif t in (0,1): v=rd(1)[0]
    elif t in (2,3): v=struct.unpack('<H',rd(2))[0]
    elif t in (10,11,12): v=rd(8)
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        etn={0:'u8',1:'i8',2:'u16',3:'i16',4:'u32',5:'i32',6:'f32',7:'bool',8:'str',9:'arr',10:'u64',11:'i64',12:'f64'}[et]
        if et==8:
            arr=[rstr() for _ in range(n)]
            v='[%d str] %s'%(n,str(arr[:3])[:100] if n else '[]')
        elif et in (0,1,7): rd(n); v='[%d %s]'%(n,etn)
        elif et in (2,3): rd(2*n); v='[%d %s]'%(n,etn)
        elif et in (4,5,6): rd(4*n); v='[%d %s]'%(n,etn)
        elif et in (10,11,12): rd(8*n); v='[%d %s]'%(n,etn)
        else: v='?'
    if k.startswith('tokenizer'): print(k, tname, str(v)[:110])
