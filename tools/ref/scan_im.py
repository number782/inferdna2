import struct,sys,collections
def parse(path, limit=None):
    f=open(path,'rb'); rd=f.read
    magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
    def rstr():
        n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
    kvs={}
    for _ in range(nkv):
        k=rstr(); t,=struct.unpack('<I',rd(4))
        if t==8: v=rstr()
        elif t in (4,5,6): v=struct.unpack('<I' if t==4 else '<i',rd(4))[0]
        elif t in (0,1,7): v=rd(1)[0]
        elif t in (2,3): v=struct.unpack('<H',rd(2))[0]
        elif t in (10,11,12): v=rd(8)
        elif t==9:
            et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
            if et==8: v=[rstr() for _ in range(min(n,3))]
            elif et in (0,1,7): rd(n)
            elif et in (2,3): rd(2*n)
            elif et in (4,5,6): rd(4*n)
            elif et in (10,11,12): rd(8*n)
            else: v='arr'; break
        kvs[k]=v
    names=[]
    for _ in range(nt):
        name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8)); names.append((name,dims,ty))
    return kvs,names
kv,names=parse(r'tools\ref\im06.gguf')
print('im06 keys:', {k:(v if not isinstance(v,list) else ('list',len(v))) for k,v in kv.items()})
print('im06 tensors:', len(names), names[:4], names[-4:])
