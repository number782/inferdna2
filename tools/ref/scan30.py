import struct,collections
p=r'models\Qwen3-30B-A3B-Q4_K_M.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t in (0,1,7): rd(1)
    elif t in (2,3): rd(2)
    elif t in (4,5,6): rd(4)
    elif t==8: rstr()
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8:
            for _ in range(n): rstr()
        elif et in (0,1,7): rd(n)
        elif et in (2,3): rd(2*n)
        elif et in (4,5,6): rd(4*n)
        elif et in (10,11,12): rd(8*n)
    elif t in (10,11,12): rd(8)
names=collections.Counter(); sample={}
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8))
    n=name.replace('blk.0.','blk.N.').replace('blk.1.','blk.N.').replace('blk.2.','blk.N.')
    import re; n=re.sub(r'blk\.\d+\.','blk.N.',name)
    sample.setdefault((n,ty),dims)
for (n,ty),dims in sorted(sample.items()): print(n, ty, dims)
