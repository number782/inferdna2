import struct,collections,re,os
p=r'S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
print('mmproj',magic,ver,'tensors',nt,'kv',nkv)
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
def rval(t):
    if t==8: return rstr()
    if t in (0,1,7): return rd(1)[0]
    if t in (2,3): return struct.unpack('<H',rd(2))[0]
    if t in (4,5): return struct.unpack('<I',rd(4))[0]
    if t==6: return struct.unpack('<f',rd(4))[0]
    if t in (10,11,12): return struct.unpack('<Q',rd(8))[0]
    if t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8: return [rstr() for _ in range(n)]
        if et in (0,1,7): return list(rd(n))
        if et in (2,3): return list(struct.unpack('<%dH'%n,rd(2*n)))
        if et in (4,5): return list(struct.unpack('<%dI'%n,rd(4*n)))
        if et in (10,11,12): return list(struct.unpack('<%dQ'%n,rd(8*n)))
        if et==6: return list(struct.unpack('<%df'%n,rd(4*n)))
    raise Exception('t %d'%t)
meta={}
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4)); meta[k]=rval(t)
for k,v in meta.items():
    if isinstance(v,str): print('KEY',k,'=',ascii(v[:140]),'len',len(v))
    elif isinstance(v,list): print('KEY',k,'list',len(v),ascii(v[:6]))
    else: print('KEY',k,'=',v)
roles=collections.Counter(); types=collections.Counter(); ex={}
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8))
    roles[re.sub(r'\.\d+\.','.N.',name)]+=1; types[ty]+=1; ex[name]=(dims,ty)
print('tensor types',dict(types),'count',sum(types.values()))
for r,c in roles.items(): print(r,c)
for n,(d,t) in list(ex.items())[:25]: print(n,d,t)
